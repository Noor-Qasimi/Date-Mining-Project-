# Fraud Detection in Purchase Streams — Data Mining

**Student :** Noria Qasimi  
**Submission archive:** `40231435_DM_Project.zip`

Both phases and steps 1–5 of the assignment are implemented, including the optional RBF network. The 2,000 training examples, 200 historical-test examples, all five sets of 2,700 stream predictions, fitted static pipelines and numerical results are preserved from the supplied submission. All six instructor simulators remain unchanged.

## Start here

- `project.pdf` — original assignment.
- `report.pdf` — final report; answers all five steps with 30 numbered, titled and interpreted figures.
- `report.docx` — editable Word version containing the same analysis, figures and tables.
- `requirements.txt` — pinned dependencies (Python 3.12 recommended; CPU only).
- `run_all.py` — complete reproducible workflow.

## Run on Windows (PowerShell / VS Code)

Extract the entire ZIP into one directory. Open that directory in VS Code and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_all.py
```

This avoids PowerShell's script-activation restriction. On Linux/macOS use `python3 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt` and `.venv/bin/python run_all.py`. Training and simulations can take several minutes.

**Do not delete `data/`.** `phase1.py` verifies and reuses the existing simulator-generated dataset. If it is intentionally regenerated, all models, predictions, diagnostics and report must be recreated; the report's dataset-specific interpretations must be reviewed.

The instructor requires data and outputs from your own execution. Run the project yourself on Windows, inspect the successful outputs, and submit the report/code/data/results from that run. Exclude `.venv/`, `__pycache__/` and IDE caches from the final ZIP.

## Execute phases separately

The following commands assume the project root is the working directory and the environment is active (or use `.\.venv\Scripts\python.exe` instead of `python`).

**Phase 1 — steps 1 and 2**

```powershell
python phase1.py
python phase1_analysis.py
python train_models.py
python step3/model_1/phase2.py --test
python step3/model_2/phase2.py --test
python step3/model_3/phase2.py --test
python step3/model_4/phase2.py --test
```

Check `data/`, `phase1_outputs/`, `results/training_summary.json`, the CV CSV files, fitted `trained.joblib` files and test JSONs. The EDA covers exactly 2,000 training records; the common held-out test has 200. No test set is used for tuning.

**Phase 2 — steps 3 and 4**

```powershell
python step3/model_1/phase2.py
python step3/model_2/phase2.py
python step3/model_3/phase2.py
python step3/model_4/phase2.py
python step4/model_dynamic/phase2.py --test
python step4/model_dynamic/phase2.py
```

Each model directory must contain `outputs.json` and `labels.json` for 2,700 Esfand events and a `test/` directory with 200 predictions and labels. The original simulators deliver records sequentially and write the labels at the end.

**Step 5 — final evaluation, diagnostics and both reports**

```powershell
python evaluate_models.py
python verify_project.py
python stage2_analysis.py
python stage34_analysis.py
python stage5_analysis.py
python make_report.py
```

Expected: evaluation validates all 10 model/split pairs; verification checks saved models, causal dynamic predictions, manifest and context sensitivity; the final analyses create 30 figures across the output directories. The report is regenerated in both PDF and DOCX formats. To refresh presentation/diagnostics *without retraining or rerunning simulators*, execute `phase1_analysis.py` and the six commands in the last block.

## Project structure

```text
40231435_DM_Project/
  project.pdf, report.pdf, report.docx
  README.md, requirements.txt
  run_all.py, common.py
  phase1.py, phase1_analysis.py, train_models.py
  evaluate_models.py, verify_project.py
  stage2_analysis.py, stage34_analysis.py, stage5_analysis.py
  make_report.py
  data/                   Original simulator-generated CSVs and manifest
  step3/
    model_1/              Logistic Regression
    model_2/              Decision Tree
    model_3/              Random Forest
    model_4/              RBF Network (bonus)
  step4/
    model_dynamic/        Rolling causal anomaly detector
  phase1_outputs/         EDA: 11 figures + tables
  stage2_outputs/         Test/CV diagnostics: 5 figures + tables
  stage34_outputs/        Stream/dynamic diagnostics: 7 figures + tables
  stage5_outputs/         Block and cost analyses: 4 figures + tables
  results/                CV, predictions, metrics and 3 figures
  docs/                   Source-provenance audit
```

The model folders retain the exact paths required in the assignment. Figures remain beside the CSV data that generated them. The report is generated from one Python source; the obsolete LaTeX report source and duplicate instructional README were removed.

## Expected headline results (preserved dataset)

| Model | Historical F1 | Esfand F1 |
| --- | ---: | ---: |
| Logistic Regression | 0.620690 | 0.383721 |
| Decision Tree | 0.878049 | 0.489707 |
| Random Forest | 0.883721 | 0.418231 |
| RBF Network | 0.926829 | 0.439962 |
| Dynamic | 0.789474 | 0.904483 |

Refer to `results/metrics.csv` for all four measures and confusion-matrix counts; `results/block_metrics.csv` contains 3 chronological 900-event intervals for every method.

## Method and limitations

- Static models use exactly ten purchase features; IDs and timestamps are retained only for joins/sorting. Median imputation, scaling where appropriate, and RBF K-means centers are fitted inside training-only cross-validation.
- The dynamic model uses a 400-event rolling window of previous unlabeled observations, training features for initialization, log transformation, robust scaling and regularized covariance. Training labels are used only to estimate the fraud prevalence. No stream/test labels or future records are available to its decision function.
- Alternative windows, score traces, cost ratios, block metrics and class-conditioned statistics are **retrospective diagnostics**, not post-test parameter tuning. The original official detector is unchanged.
- Performance is specific to the simulated dataset, and does not establish deployment readiness for actual bank transactions.



