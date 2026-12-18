"""Member 3: nested P1/F PCA + SMOTE and ratio-matched ROS MLP study.

Reuses frozen data, PCA and SMOTE artifacts; no embedding regeneration.
Run from root: python -m src.member3_pca_smote --final-dev
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform
from time import perf_counter

import imblearn
import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from src.evaluation import evaluate
from src.load_semantic_features import load_grouped_semantic_pool, load_semantic_split
from src.member3_followup import fit_followup
from src.member3_handoff import file_hash
from src.phase2_mlp import ModelSpec, group_inner_indices, save_csv, save_json, save_joblib, stable_hash
from src.prepare_data import KEY, ROOT, TSV_COLUMNS
from src.semantic_augmentation import augment_training_features
from src.semantic_pca import PCA_DIMENSIONS, SemanticPCA

DIMENSIONS = {"F0": 3843, **PCA_DIMENSIONS}

@dataclass(frozen=True)
class Condition:
    feature: str
    augmentation: str = "none"
    variant: str = "P1"

    @property
    def name(self):
        base = self.feature if self.variant == "P1" else "P0-REF"
        return base if self.augmentation == "none" else f"{base}-{self.augmentation.upper()}"

    @property
    def dimensions(self):
        return DIMENSIONS[self.feature]


def conditions():
    # Reference first; exact tie prefers the earlier predeclared condition/spec.
    return [Condition("F0"), Condition("F0", "ros"),
            *[Condition(feature, aug) for feature in PCA_DIMENSIONS
              for aug in ("none", "smote", "ros")],
            Condition("F0", variant="P0")]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def matched_ros(x, y, seed=7):
    """Duplicate only minority rows to exactly the SMOTE target count."""
    y = np.asarray(y, dtype=np.int64)
    require(set(y) == {0, 1} and (y == 0).sum() <= (y == 1).sum(),
            "Expected both classes, minority label 0")
    extra = max(0, int(np.ceil(0.5 * (y == 1).sum())) - int((y == 0).sum()))
    indices = np.random.default_rng(seed).choice(np.flatnonzero(y == 0), extra, replace=True)
    return np.concatenate([x, x[indices]]), np.concatenate([y, y[indices]]), extra


def matrix(path, rows, cols):
    data = np.load(path, allow_pickle=False)
    require(data.shape == (rows, cols) and data.dtype == np.float32 and np.isfinite(data).all(),
            f"Invalid matrix: {path}")
    return data


class Study:
    def __init__(self, root=ROOT, config_path=None):
        self.root = Path(root).resolve()
        self.config_path = Path(config_path or self.root / "configs/member3_pca_smote.json")
        self.cfg = json.loads(self.config_path.read_text())
        self.out = self.root / self.cfg["results_directory"]
        self.art = self.root / self.cfg["artifact_directory"]
        self.pca = self.root / self.cfg["pca_root"]
        self.aug = self.root / self.cfg["augmentation_root"]
        self.features = self.root / self.cfg["feature_root"]
        self.folds = self.root / self.cfg["folds_path"]
        self.parent = self.root / self.cfg["parent_decisions_path"]
        self.parent_decisions = json.loads(self.parent.read_text())
        self.x, self.meta = load_grouped_semantic_pool("P1", "F", self.features, self.folds)
        self.x0, p0meta = load_grouped_semantic_pool("P0", "F", self.features, self.folds)
        pd.testing.assert_frame_equal(self.meta[KEY + ["label", "validation_fold"]], p0meta[KEY + ["label", "validation_fold"]])
        require(self.x.shape == (4957, 3843) and self.x0.shape == self.x.shape
                and self.meta.question_id.nunique() == 387, "Unexpected pool")
        self.parameters = json.loads((self.root / "results/mlp_frozen_config.json").read_text())["model_parameters"]
        self.parameters["hidden_layer_sizes"] = tuple(self.parameters["hidden_layer_sizes"])
        self.specs = [ModelSpec(**params, group_stop=True, oversample=False)
                      for params in self.cfg["candidate_hyperparameters"]]
        self.conditions = conditions()

    def indices(self, fold, scope):
        d = next(item for item in self.parent_decisions if item["fold"] == fold)
        outer_train = np.flatnonzero(self.meta.validation_fold.ne(fold))
        outer_val = np.flatnonzero(self.meta.validation_fold.eq(fold))
        inner_train, inner_val = group_inner_indices(self.meta, outer_train,
            self.cfg["seed"] + fold, self.cfg["inner_validation_fraction"])
        for actual, key in [(outer_train, "outer_training_indices"),
                            (outer_val, "outer_validation_indices"),
                            (inner_train, "inner_fit_indices"),
                            (inner_val, "inner_validation_indices")]:
            require(np.array_equal(actual, d[key]), f"Frozen indices differ: {fold}/{key}")
        require(not(set(self.meta.iloc[inner_train].question_id) & set(self.meta.iloc[inner_val].question_id)),
                "Inner question overlap")
        require(not(set(self.meta.iloc[outer_train].question_id) & set(self.meta.iloc[outer_val].question_id)),
                "Outer question overlap")
        return (inner_train, inner_val) if scope == "inner" else (outer_train, outer_val)

    def check_meta(self, path, indices):
        ids = pd.read_csv(path, dtype={k: str for k in KEY})
        require(np.array_equal(ids.pool_index, indices), f"Pool index/order mismatch: {path}")
        expected = self.meta.iloc[indices][KEY + ["label", "validation_fold"]].reset_index(drop=True)
        pd.testing.assert_frame_equal(ids[KEY + ["label", "validation_fold"]].astype(str), expected.astype(str))
        return ids

    def verify(self):
        pm = json.loads((self.pca / "manifest.json").read_text())
        am = json.loads((self.aug / "manifest.json").read_text())
        require(pm["variant"] == "P1" and pm["feature_set"] == "F" and pm["pool_shape"] == [4957, 3843]
                and pm["dimensions"] == PCA_DIMENSIONS and pm["seed"] == self.cfg["seed"]
                and pm["solver"] == "randomized" and not pm["whiten"] and not pm["standardized"]
                and not pm["development_loaded"], "Unexpected PCA manifest")
        require(am["method"] == "SMOTE" and am["target_ratio"] == 0.5 and am["k_neighbors"] == 5
                and am["seed"] == self.cfg["seed"] and am["dimensions"] == PCA_DIMENSIONS
                and am["experiments"] == 24 and not am["validation_augmented"]
                and not am["development_loaded"], "Unexpected SMOTE manifest")
        require(pm["fold_manifest_sha256"] == am["fold_manifest_sha256"] == file_hash(self.folds)
                and am["nested_decisions_sha256"] == file_hash(self.parent)
                and am["pca_manifest_sha256"] == file_hash(self.pca / "manifest.json"), "Manifest integrity failure")
        for split in ("train", "val"):
            require(pm["source_hashes"][split] == file_hash(self.features / "P1" / split / "F.npy"),
                    "Original F0 features do not match PCA source")
        checks = []
        for fold in self.cfg["outer_folds"]:
            for scope in ("inner", "outer"):
                train, val = self.indices(fold, scope)
                p = self.pca / f"fold{fold}" / scope
                tmeta, vmeta = p / "train/row_ids.csv", p / "val/row_ids.csv"
                self.check_meta(tmeta, train)
                self.check_meta(vmeta, val)
                y = self.meta.iloc[train].label.to_numpy(dtype=int)
                with np.load(p / "pca_parameters.npz", allow_pickle=False) as pars:
                    components, mean = pars["components"], pars["mean"]
                    require(components.shape == (512, 3843) and mean.shape == (3843,)
                            and np.isfinite(components).all() and np.isfinite(mean).all(), "Invalid PCA parameters")
                    # Independently check the saved training mean and projections against source F0.
                    np.testing.assert_allclose(mean, self.x[train].mean(axis=0), atol=2e-6, rtol=1e-5)
                    with threadpool_limits(limits=self.cfg["threads"]):
                        tx = (self.x[train] - mean) @ components.T
                        vx = (self.x[val] - mean) @ components.T
                for feature, dims in PCA_DIMENSIONS.items():
                    tpath, vpath = p / f"train/{feature}.npy", p / f"val/{feature}.npy"
                    xt, xv = matrix(tpath, len(train), dims), matrix(vpath, len(val), dims)
                    np.testing.assert_allclose(xt, tx[:, :dims], atol=3e-5, rtol=1e-4)
                    np.testing.assert_allclose(xv, vx[:, :dims], atol=3e-5, rtol=1e-4)
                    a = self.aug / f"fold{fold}" / scope / feature
                    audit = json.loads((a / "audit.json").read_text())
                    for key, path in {"source_train_sha256": tpath, "source_validation_sha256": vpath,
                        "source_train_metadata_sha256": tmeta, "source_validation_metadata_sha256": vmeta,
                        "augmented_features_sha256": a / "train_augmented.npy",
                        "augmented_labels_sha256": a / "train_labels.npy",
                        "synthetic_mask_sha256": a / "synthetic_mask.npy"}.items():
                        require(audit[key] == file_hash(path), f"Bad artifact hash: {path}")
                    xa = matrix(a / "train_augmented.npy", audit["augmented_rows"], dims)
                    ya = np.load(a / "train_labels.npy", allow_pickle=False)
                    mask = np.load(a / "synthetic_mask.npy", allow_pickle=False)
                    extra = int(np.ceil((y == 1).sum() / 2)) - int((y == 0).sum())
                    require(audit["fold"] == fold and audit["scope"] == scope and audit["experiment"] == feature
                            and not audit["validation_augmented"] and not audit["development_loaded"]
                            and len(xa) == len(y) + extra and ya.shape == (len(xa),)
                            and ya.dtype == np.int64 and mask.dtype == bool and mask.shape == (len(xa),)
                            and not mask[:len(y)].any() and mask[len(y):].all()
                            and mask.sum() == extra and audit["synthetic_rows"] == extra
                            and np.array_equal(xa[~mask], xt) and np.array_equal(ya[~mask], y)
                            and (ya[mask] == 0).all(), f"SMOTE changed original rows: {a}")
                    checks.append({"fold": fold, "scope": scope, "feature": feature,
                        "dimensions": dims, "original_train_rows": len(train), "validation_rows": len(val),
                        "synthetic_rows": extra, "verified": True})
        save_csv(self.out / "artifact_validation.csv", pd.DataFrame(checks))
        return checks

    def bundle(self, fold, scope, condition):
        train, val = self.indices(fold, scope)
        y = self.meta.iloc[train].label.to_numpy(dtype=int)
        v = self.meta.iloc[val].label.to_numpy(dtype=int)
        if condition.feature == "F0":
            original = self.x if condition.variant == "P1" else self.x0
            xt, xv = original[train], original[val]
        else:
            p = self.pca / f"fold{fold}" / scope
            xt = matrix(p / f"train/{condition.feature}.npy", len(train), condition.dimensions)
            xv = matrix(p / f"val/{condition.feature}.npy", len(val), condition.dimensions)
        xa, ya, extra = xt, y, 0
        if condition.augmentation == "smote":
            a = self.aug / f"fold{fold}" / scope / condition.feature
            xa = np.load(a / "train_augmented.npy", allow_pickle=False)
            ya = np.load(a / "train_labels.npy", allow_pickle=False)
            extra = len(ya) - len(y)
        elif condition.augmentation == "ros":
            xa, ya, extra = matched_ros(xt, y, self.cfg["seed"])
        return train, val, xt, xv, xa, ya, v, extra

    def score(self, rows, predictions, folder, tag):
        folder.mkdir(parents=True, exist_ok=True)
        reference = folder / f"{tag}_reference.tsv"
        rows[TSV_COLUMNS].to_csv(reference, sep="\t", index=False, encoding="utf-8")
        return evaluate(rows.reset_index(drop=True), predictions, reference, tag,
                        output_dir=folder, quiet=True, scorer_path=self.root / "data/raw/task4_scoring.py")

    def run(self, fold, scope, condition, spec, exact_epochs=None):
        train, val, xt, xv, xa, ya, yv, extra = self.bundle(fold, scope, condition)
        require(not spec.oversample, "No legacy oversampling is permitted")
        tag = f"fold{fold}/{scope}/{condition.name}/{spec.name}"
        folder = self.art / "runs" / tag
        with threadpool_limits(limits=self.cfg["threads"]):
            model, info = fit_followup(xa, ya, self.parameters, spec, self.cfg,
                stop=(xv, yv) if scope == "inner" else None, exact_epochs=exact_epochs)
            pt, pv = model.predict(xt), model.predict(xv)
        mt = self.score(self.meta.iloc[train], pt, folder, "train")
        mv = self.score(self.meta.iloc[val], pv, folder, "validation")
        save_json(folder / "history.json", info["history"])
        rows = {"fold": fold, "scope": scope, "condition": condition.name,
            "variant": condition.variant, "feature": condition.feature, "augmentation": condition.augmentation,
            "dimensions": condition.dimensions, **asdict(spec),
            "spec": spec.name, "original_training_rows": len(train), "validation_rows": len(val),
            "synthetic_rows": extra if condition.augmentation == "smote" else 0,
            "duplicated_rows": extra if condition.augmentation == "ros" else 0,
            **{k: info[k] for k in ("selected_epoch", "epochs_executed", "fit_seconds",
                                    "training_rows_used", "trainable_parameters")},
            **{f"train_{k}": v for k,v in mt.items()},
            **{f"validation_{k}": v for k,v in mv.items()},
            "macro_f1_gap": mt["macro_f1"] - mv["macro_f1"]}
        print(f"DONE {tag} train={mt['macro_f1']:.4f} val={mv['macro_f1']:.4f} epoch={info['selected_epoch']}", flush=True)
        if scope == "outer":
            pred = self.meta.iloc[val][KEY + ["label"]].copy()
            pred["prediction"] = pv
            pred["fold"] = fold
            pred["condition"] = condition.name
            save_csv(self.out / "outer_predictions" / f"fold{fold}_{condition.name}.csv", pred)
        return rows

    def inner(self, fold):
        rows = []
        for condition in self.conditions:
            for spec in self.specs:
                rows.append(self.run(fold, "inner", condition, spec))
                save_csv(self.out / f"fold{fold}_inner_metrics.csv", pd.DataFrame(rows))
        return rows

    def outer(self, fold, selected):
        rows = []
        for entry in selected:
            condition = next(c for c in self.conditions if c.name == entry["condition"])
            spec = next(s for s in self.specs if s.name == entry["spec"])
            row = self.run(fold, "outer", condition, spec, exact_epochs=int(entry["selected_epoch"]))
            row["nested_winner"] = entry["nested_winner"]
            rows.append(row)
            save_csv(self.out / f"fold{fold}_outer_metrics.csv", pd.DataFrame(rows))
        return rows

    def final_fit(self, frozen):
        condition = next(c for c in self.conditions if c.name == frozen["condition"])
        spec = next(s for s in self.specs if s.name == frozen["spec"])
        original = self.x if condition.variant == "P1" else self.x0
        y = self.meta.label.to_numpy(dtype=int)
        pca = None
        reduction_seconds = 0.0
        if condition.feature != "F0":
            started = perf_counter()
            pca = SemanticPCA(max_components=512, seed=self.cfg["seed"], threads=self.cfg["threads"]).fit(original)
            original = pca.transform(original, condition.dimensions)
            reduction_seconds = perf_counter() - started
        xfit, yfit, extra = original, y, 0
        if condition.augmentation == "smote":
            xfit, yfit, mask, audit = augment_training_features(original, y, seed=self.cfg["seed"])
            extra = int(mask.sum())
            save_json(self.out / "final_augmentation_audit.json", audit)
        elif condition.augmentation == "ros":
            xfit, yfit, extra = matched_ros(original, y, self.cfg["seed"])
        with threadpool_limits(limits=self.cfg["threads"]):
            model, info = fit_followup(xfit, yfit, self.parameters, spec, self.cfg,
                                       exact_epochs=frozen["epoch_budget"])
            predictions = model.predict(original)
        metrics = self.score(self.meta, predictions, self.art / "final", "training")
        checkpoint = self.art / "selected_model.joblib"
        save_joblib(checkpoint, {"model": model, "pca": pca, "frozen_config": frozen,
            "training_keys": self.meta[KEY].astype(str).to_dict("list"),
            "fit_info": info})
        save_json(self.out / "final_model_receipt.json", {"checkpoint_sha256": file_hash(checkpoint),
            "frozen_sha256": stable_hash(frozen), "original_training_rows": len(y),
            "training_rows_used": len(yfit), "synthetic_rows": extra if condition.augmentation == "smote" else 0,
            "duplicated_rows": extra if condition.augmentation == "ros" else 0,
            "dimensions": condition.dimensions, "pca_fit_transform_seconds": reduction_seconds,
            "fit_seconds": info["fit_seconds"], "trainable_parameters": info["trainable_parameters"],
            "explained_variance": pca.explained_variance(condition.dimensions) if pca else None,
            "training_metrics": metrics})
        return model, pca

    def final_dev(self, frozen, model, pca):
        require(not frozen["development_used_for_selection"], "Invalid frozen selection")
        receipt = json.loads((self.out / "final_model_receipt.json").read_text())
        require(receipt["frozen_sha256"] == stable_hash(frozen)
                and receipt["checkpoint_sha256"] == file_hash(self.art / "selected_model.joblib"),
                "Final checkpoint/frozen config mismatch")
        condition = next(c for c in self.conditions if c.name == frozen["condition"])
        x, rows = load_semantic_split("dev", condition.variant, "F", self.features)
        require(len(rows) == 282 and not(set(rows.question_id) & set(self.meta.question_id)),
                "Development must be separate")
        if pca is not None:
            x = pca.transform(x, condition.dimensions)
        with threadpool_limits(limits=self.cfg["threads"]):
            pred = model.predict(x)
        metrics = self.score(rows, pred, self.art / "final", "development")
        save_csv(self.out / "development_metrics.csv", pd.DataFrame([{"condition": condition.name,
            "partition": "previously examined development", "rows": len(rows), **metrics}]))
        ids = rows[KEY + ["label"]].copy()
        ids["prediction"] = pred
        save_csv(self.out / "development_predictions_ids.csv", ids)
        save_json(self.out / "development_receipt.json", {"frozen_sha256": stable_hash(frozen),
            "checkpoint_sha256": receipt["checkpoint_sha256"], "no_development_tuning": True})
        print("Final development:", metrics, flush=True)


def choose(inner):
    """All selections use only inner data. Condition/spec order breaks exact ties."""
    require(inner.scope.eq("inner").all(), "Selection accepts inner validation only")
    require(not inner.duplicated(["fold", "condition", "spec"]).any(),
            "Duplicate candidate in inner fold")
    require(set(inner.fold) == {1, 2, 3}, "Every final candidate must have all three inner folds")
    require(np.isfinite(inner.validation_macro_f1).all()
            and inner.validation_macro_f1.between(0, 1).all()
            and inner.selected_epoch.ge(1).all(), "Invalid inner metrics or budgets")
    all_selected, winners = [], []
    for fold, group in inner.groupby("fold", sort=True):
        selected = group.loc[group.groupby("condition", sort=False).validation_macro_f1.idxmax()].copy()
        winner_idx = selected.validation_macro_f1.idxmax()
        selected["nested_winner"] = selected.index == winner_idx
        all_selected.extend(selected.to_dict("records"))
        winners.append(selected.loc[winner_idx].to_dict())
    ranks = inner.groupby(["condition", "spec"], sort=False).agg(
        folds=("fold", "nunique"), inner_macro_f1_mean=("validation_macro_f1", "mean"),
        inner_macro_f1_std=("validation_macro_f1", "std"),
        epoch_budget=("selected_epoch", "median")).reset_index()
    require(ranks.folds.eq(3).all(), "Every final candidate must have all three inner folds")
    ranks = ranks.sort_values("inner_macro_f1_mean", ascending=False, kind="stable").reset_index(drop=True)
    best = ranks.iloc[0]
    frozen = {"condition": best.condition, "spec": best.spec,
        "epoch_budget": int(best.epoch_budget), "inner_macro_f1_mean": float(best.inner_macro_f1_mean),
        "selection_metric": "Mean Macro-F1 of the same condition/spec across three frozen inner validation splits",
        "epoch_selection": "Median best epoch across the three inner splits",
        "development_used_for_selection": False, "outer_used_for_selection": False,
        "study_limit": "Follow-up after prior CV/development inspection; not an untouched test estimate"}
    return all_selected, winners, ranks, frozen


def worker(root, config_path, fold, stage, selected=None):
    study = Study(root, config_path)
    return study.inner(fold) if stage == "inner" else study.outer(fold, selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--final-dev", action="store_true")
    args = parser.parse_args()
    require(1 <= args.workers <= 3, "Use 1–3 workers")
    study = Study(config_path=args.config)
    # Refuse overwriting completed results, including an earlier dev evaluation.
    require(not (study.out / "frozen_config.json").exists(), "Use fresh output paths for a new study")
    study.verify()
    print("All 24 PCA/SMOTE configurations verified against frozen pool, folds, parameters and hashes.", flush=True)
    if args.verify_only:
        return
    save_json(study.out / "environment.json", {"python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        "imbalanced_learn": imblearn.__version__, "threads": study.cfg["threads"], "workers": args.workers,
        "base_commit": "14c726f", "folds_sha256": file_hash(study.folds),
        "parent_decisions_sha256": file_hash(study.parent),
        "pca_manifest_sha256": file_hash(study.pca / "manifest.json"),
        "smote_manifest_sha256": file_hash(study.aug / "manifest.json"),
        "scorer_sha256": file_hash(study.root / "data/raw/task4_scoring.py"),
        "config": study.cfg, "conditions": [asdict(c) for c in study.conditions],
        "development_not_used_for_selection": True})
    folds = study.cfg["outer_folds"]
    def run_stage(stage, selections=None):
        jobs = [(study.root, study.config_path, f, stage,
                 None if selections is None else [s for s in selections if s["fold"] == f]) for f in folds]
        if args.workers == 1:
            return [r for job in jobs for r in worker(*job)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(worker, *job) for job in jobs]
            return [r for future in futures for r in future.result()]
    inner = pd.DataFrame(run_stage("inner"))
    save_csv(study.out / "inner_metrics.csv", inner)
    selected, winners, ranks, frozen = choose(inner)
    save_csv(study.out / "inner_ranking.csv", ranks)
    save_json(study.out / "nested_decisions.json", winners)
    save_csv(study.out / "outer_refit_plan.csv", pd.DataFrame(selected))
    # Freeze the final model choice BEFORE outer validation or development metrics are computed.
    save_json(study.out / "frozen_config.json", frozen)
    print("FROZEN", frozen, flush=True)
    outer = pd.DataFrame(run_stage("outer", selected))
    save_csv(study.out / "outer_metrics.csv", outer)
    def summarize(frame, column):
        metrics = ["train_macro_f1", "validation_macro_f1", "macro_f1_gap", "validation_official_question_f1",
                   "validation_accuracy", "validation_balanced_accuracy", "validation_precision_0",
                   "validation_recall_0", "validation_f1-score_0", "validation_precision_1",
                   "validation_recall_1", "validation_f1-score_1", "fit_seconds", "trainable_parameters"]
        summary = frame.groupby(column, sort=False)[metrics].agg(["mean", "std"])
        summary.columns = ["_".join(c) for c in summary.columns]
        return summary.reset_index()
    save_csv(study.out / "condition_cv_summary.csv", summarize(outer, "condition"))
    nested = outer[outer.nested_winner].copy()
    nested["strategy"] = "nested-inner-selected"
    save_csv(study.out / "nested_outer_metrics.csv", nested)
    save_csv(study.out / "nested_cv_summary.csv", summarize(nested, "strategy"))
    model, pca = study.final_fit(frozen)
    if args.final_dev:
        study.final_dev(frozen, model, pca)


if __name__ == "__main__":
    main()
