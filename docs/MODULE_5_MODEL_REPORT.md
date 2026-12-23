# Module 5 — Fraud modelling and cost evaluation

**Decision.** Select XGBoost by validation average precision (AP), calibrate with Platt scaling, and use two thresholds. Approve below `0.01001`, review from `0.01001` to below `0.34`, and block at or above `0.34`. The binary comparator blocks at `0.30`. The frozen three-tier policy exceeded the false-block limit on test. Do not treat it as meeting that limit on future traffic.

## Check the saved results without retraining

From the repository root, use Python 3.13 and [uv](https://docs.astral.sh/uv/). No cloud credentials or raw transaction download are needed for replay. Only load trusted joblib files.

```bash
uv venv --python 3.13
uv pip install -r module5/requirements.txt
uv run --no-project --python .venv/bin/python python module5/verify_bundle.py
```

Alternatively, without creating a project environment, run `uv run --no-project --python 3.13 --with-requirements module5/requirements.txt python module5/verify_bundle.py`. On Windows the venv interpreter is `.venv\Scripts\python.exe`.

Open `module/Module_5_Model_Development.ipynb` (at repository root on the modelling branch) using the venv kernel. Run all cells from either the notebook directory or the repository root. The notebook reads the saved runs; the scripts below perform training. For a headless replay, from the root:

```bash
uv run --no-project --python 3.13 --with-requirements module5/requirements.txt python - <<'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient
path = next(Path('.').rglob('Module_5_Model_Development.ipynb'))
nb = nbformat.read(path, as_version=4)
NotebookClient(nb, kernel_name='python3', timeout=180).execute(cwd=str(path.resolve().parent))
print('All notebook cells passed')
PY
```

`verify_bundle.py` uses `data_ready/test.parquet` with `artifacts/module5/test_predictions.parquet`, or the matching `deploy/data/test_sample.parquet` and `test_predictions_sample.parquet` on `main`. Despite those names, this revision contains **all 89,688 test transactions**. A partial sample is not sufficient. Replay checks row alignment, raw and calibrated scores, every tier, AP, ROC-AUC, cost, effective VDR and false blocks by value. The saved model reproduced every test action (maximum calibrated difference below `3e-8`).

## Reproduce training and figures

Use a separate working copy: training writes new results into `artifacts/`. The full sweep alone runs **24 fits** on 6,064,036 rows. For POSIX shells, after creating the venv above:

```bash
source .venv/bin/activate
# Use the team's 23-column synthetic PaySim CSV or CSV.gz, not the old FE_OUTPUT.zip.
prep=module5/prepare_modelling_data.py
[ -f "$prep" ] || prep=prepare_modelling_data.py
python "$prep" --input /path/to/data_synthetic.csv.gz --output data_ready
python module5/01_benchmark_matrix.py
OPENBLAS_NUM_THREADS=4 python module5/01_benchmark_matrix.py --weight-sweep
python module5/02_tune_calibrate_cost_test.py
python module5/verify_bundle.py
python module5/03_generate_charts.py
python module5/report_figures.py --out docs/figs
```

- **Inputs:** `data_ready/metadata.json` defines the 15 predictors and nine-column PaySim subset. The preparation step regenerates the large training split; the raw team file is external. The last two plotting commands do not fit classifiers. `03_generate_charts.py` uses `shap_sample.npz` from stage 2. `report_figures.py` can also run directly on a clean checkout with saved results to recreate the weight and cost figures for Section 6.
- **Selection:** steps 1–504 train, 505–624 select models, calibrators and thresholds, and 625–743 evaluate frozen decisions. Validation and test keep their original class mix. AP is `average_precision_score`, not trapezoidal integration. A higher test AP did not replace the validation winner.
- **Benchmark:** `artifacts/module5/benchmark_results.csv` holds the original 23 comparisons. `weight_sweep.csv` holds six positive weights per family (50, 100, 200, 400, 800, 1000). The sweep uses seed 42, the same 15 features and fixed within-family settings, including LightGBM `max_delta_step=1` and a 15% bootstrap sample per RF tree. Logistic regression scaling is fitted on training data only. Fit times depend on hardware. These supplementary runs use no test data and do not select a new deployment model.
- **Calibration:** raw, prior-odds, Platt and isotonic validation AP were 0.63422, 0.63422, 0.63424 and 0.62269. Isotonic had the lowest Brier score (0.003306); Platt reduced it from 0.009724 to 0.003452 and gives a smooth, portable mapping. A single increasing fit preserves rank; pooled predictions from five separate fits may reorder cases. Threshold selection uses out-of-fold validation scores. The final coefficients are fitted on all validation rows.
- **Handoff:** `artifacts/model/model_config.json` holds the ordered features, transformations, calibration parameters, prices and cutoffs. Supply `hour_of_day = (step - 1) % 24` and the count of transactions to the destination in **strictly earlier steps**. Prediction tables include `step`, `amount`, `type`, `isFraud`, raw score, calibrated score and action. `module5_summary.json` records the comparisons and cost assumptions for each policy.

## Results

| Frozen model | Validation AP | Test AP | Test ROC-AUC |
|---|---:|---:|---:|
| XGBoost, 10:1 (selected) | 0.6342 | 0.7215 | 0.9776 |
| XGBoost, same settings, BASE-9 | 0.5888 | 0.6911 | 0.9693 |
| LightGBM, 10:1 | 0.6285 | 0.7276 | 0.9779 |
| XGBoost, full | 0.6118 | 0.7316 | 0.9797 |
| LightGBM, full | 0.6033 | 0.7344 | 0.9800 |
| Random forest | 0.6016 | 0.7071 | 0.9750 |
| Logistic regression | 0.3616 | 0.4337 | 0.9416 |

Removing the five label-conditioned attributes and their combined risk count reduced test AP by 0.0304. This is a score difference, not a percentage attribution or evidence of real-world performance. The SHAP ranking describes a fraud-enriched sample (all 1,328 test frauds and 4,000 sampled legitimate transactions, seed 42).

![Benchmark and ablation](figs/m5_01_benchmark_and_ablation.png)
![Precision-recall and calibration](figs/m5_02_pr_roc_and_calibration.png)

| Test action counted as positive | Alerts | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Default, 0.50 | 564 | 95.39% | 40.51% | 0.5687 |
| Binary, 0.30 | 1,020 | 75.20% | 57.76% | 0.6533 |
| Three-tier: block only | 901 | 79.69% | 54.07% | 0.6442 |
| Three-tier: review or block | 3,996 | 28.25% | 85.02% | 0.4241 |

**Cost model.** All figures use PaySim currency units (CU). Missed fraud costs the full amount; a false block costs 5% of legitimate value (sensitivity: 2% and 10%). Each review costs 500 CU plus 0.5% of legitimate value for delay. Analysts are assumed to stop 90% of referred fraud value, not every fraud referred.

| Policy | Test VDR | Legitimate value blocked | Test loss (million CU) |
|---|---:|---:|---:|
| Approve all | 0% | 0% | 2,262.5 |
| Transfer above 200,000 CU | 50.09% | 37.30% | 1,395.9 |
| Transfer or cash-out ≥ 7,821,998.44 CU | 46.57% | 3.67% | 1,235.0 |
| Default | 81.57% | 0.52% | 420.8 |
| Binary | 91.66% | 2.73% | 208.2 |
| Three-tier, including expected review outcome | 97.69% | 2.52% | 77.3 |

**Operational limits.** Review reduced estimated validation loss from 240.6M to 84.6M CU. The exported policy averaged 49.53 validation reviews/hour and blocked 1.21% of legitimate value. On test it blocked **2.52%**, above the project limit of 1.51%. Reassess the block threshold on fresh labelled windows. The 50 reviews/hour constraint is an average, not a queue cap: test averaged 26.01, exceeded 50 in 20 of 119 hours and peaked at 575. The loss calculation assumes all referrals are processed.

![Validation thresholds and test tiers](figs/m5_03_cost_curve_and_sensitivity.png)
![Costs and test action matrix](figs/m5_04_policy_comparison_and_cm.png)
![TreeSHAP on the test sample](figs/m5_05_shap_explainability.png)
