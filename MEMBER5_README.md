# Member 5 — local VS Code workflow

Run from repository root in PowerShell. Use Python 3.11 or 3.12 and a CUDA-enabled PyTorch build appropriate for your NVIDIA driver (https://pytorch.org/get-started/locally/). Install that build before `python -m pip install -r requirements-member5.txt`. Verify CUDA with `python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"`.

Run `python -m pytest -q`, then `python src/download_data.py` and `python src/prepare_data.py` if data is not already prepared. Never rewrite frozen splits.

Run `python -m src.member5_run pilot`, then `python -m src.member5_run select`. Selection runs six training runs (18 epochs): two baseline learning rates and four regularization variants. All use the same local precision, seed, splits and batch settings. Original Kaggle results are not in the supplied repository; preserve them separately if available. Do not mix hardware/precision runs as a controlled ablation. Selection writes epoch history and frozen configuration to results/phase2/arabert. Review them before `python -m src.member5_run final`. Final uses the selected dropout and weight decay, saves the checkpoint, verifies reload and evaluates development once. Do not run final if development has already been evaluated for this study without documenting that exposure.

If pilot runs out of memory, set batch_size=1, accumulation=16, eval_batch_size=1 in configs/phase2_arabert.json before selection. FP16 and gradient checkpointing reduce memory but do not guarantee fit. Evaluation uses FP32. Do not change settings midway through selection. Interrupted selection is not resumable: archive partial results before restarting; never remove development guards to retune. Keep all results. Do not commit artifacts, raw data or virtual environments. After Member 4 merges, run `python -m src.member5_comparison`.

The local run is a new experiment protocol; compare against its own baseline. GPU results are not guaranteed deterministic. Existing notebooks are historical; use terminal commands for this workflow.

## Completed run and handoff
Training and development scoring are complete. Do not rerun pilot/select/final for submission. Use `python -m pytest -q` and `python -m src.member5_comparison` only if verifying the existing comparison. Local audit: 347 tests passed, all six model exports aligned on 282 IDs each. See [methods](docs/phase2/member5_arabert_methods.md), [final comparative study](docs/phase2/final_comparative_study.md), and [qualitative analysis](docs/phase2/qualitative_error_analysis.md). Keep checkpoint and raw-text samples private under artifacts; do not commit backup ZIPs. Member 4 checkpoint reload and team-level report/presentation assembly remain owner/team tasks.
