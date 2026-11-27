# Data

- `raw/`: original upstream files from [Watheq9/IslamicEval2026](https://github.com/Watheq9/IslamicEval2026) at the commit pinned in `configs/experiment.json` (hashes in `raw/manifest.json`). Not committed (CC BY-NC 4.0). Get them with `python src/download_data.py`.
- `processed/`: prepared one-row-per-citation tables, generated locally. Not committed.
- `splits/`: fixed question-ID lists for train / validation / dev (seed 7, grouped 80/20). Committed so every member uses identical splits.

Task 4 files used (saved in `raw/` under their file names):

| Upstream path | Use |
|---|---|
| `train_set/train.jsonl` | Questions, generated answers, annotation offsets |
| `train_set/train_task_4.tsv` | Training citation rows and relevance labels |
| `dev_set/dev.jsonl` | Reserved evaluation questions and answers |
| `dev_set/dev_task_4.tsv` | Reserved evaluation citation rows and labels |
| `Scoring_scripts/task4_scoring.py` | Official scorer (use unchanged) |

Note: Task 1 files (`*_task_1.tsv`) are for quotation extraction and are **not** used in this project.
