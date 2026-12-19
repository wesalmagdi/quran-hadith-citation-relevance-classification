# Member 5 implementation — installation and run guide

Copy the ZIP contents into the root of your existing repository on feat/member5-arabert. No existing files are replaced. Members 1–3 must already be present. Member 4 outputs are needed only for final comparison.

## Local setup (PowerShell)

```powershell
git switch main
git pull origin main
git switch -c feat/member5-arabert
# Extract the delivered ZIP into this repository root now.
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-member5.txt
python -m pytest -q
python src/download_data.py
python src/prepare_data.py
```

Do not rewrite the frozen splits. Commit only new source/config/docs/notebooks/tests, then push your branch. For Kaggle, enable GPU and internet; clone your feature branch into `/kaggle/working/repo` (use your own authenticated setup if private; never embed credentials). Open `notebooks/phase2_arabert.ipynb` and run cells in order. Alternatively use terminal commands from repo root:

```bash
python -m src.member5_run pilot
python -m src.member5_run select
python -m src.member5_run final
```

Pilot trains 300 rows and checks 100 validation rows. Inspect actual text changes and token audits. Full selection trains two learning rates for three epochs each, with train and validation inference every epoch. GPU runtime is unknown. If out of memory before final evaluation, lower batch size and increase accumulation in config to retain effective batch size 16; document the change. Do not change settings after looking at development. Selection freezes config and revision. Final refit saves model/tokenizer under artifacts/phase2/arabert/final and checks reload before opening development. A development-start marker blocks accidental reruns; if interrupted, investigate and document recovery using the same frozen checkpoint, not new tuning.

Save Kaggle output version and copy `results/phase2/arabert/` back into your repository. Keep checkpoint outside Git and provide a team-accessible storage link. Do not commit raw data, scorer submissions containing source text, or notebook outputs containing raw examples. After Member 4 merges, integrate latest main and run `python -m src.member5_comparison` or comparison notebook. It requires complete E9 results and Member 3/4 saved outputs. It independently re-scores aligned development predictions and generates common validation, separate MLP CV, paired predictions, error counts and a chart. Review generated results and write qualitative discussion; the methods document is not a completed empirical report.

## Verification status
330 tests passed, 5 skipped against the uploaded branch snapshot (including six new test cases). GPU training, real tokenizer/preprocessor, official scorer on actual data and checkpoint reload have not been executed here because model dependencies and raw data are absent. Live main not inspected. No performance numbers fabricated.
