# PaySim fraud detection and analyst review

[Live dashboard](https://tonyshelby-paysim-fraud-review.hf.space/) · [FastAPI docs](https://tonyshelby-paysim-fraud-review.hf.space/docs) · [Hugging Face Space](https://huggingface.co/spaces/tonyshelby/paysim-fraud-review) · [Data dictionary](docs/Data_Dictionary.md)

This classroom project uses 6,362,620 simulated PaySim payments to decide which transactions to approve, send to an analyst or block. Use fictional inputs only. The five added risk fields were sampled using the fraud label and a post-payment balance check. The results describe this simulation, not expected performance on real customers.

## Try the demo

The public Docker Space runs on free CPU and can sleep. Allow time for startup, then check [health](https://tonyshelby-paysim-fraud-review.hf.space/health). No account or local installation is required to use the demo.

1. Choose **Human review → Start review session**. Inspect a case and its three largest model contributions, then choose **Approve** or **Confirm fraud**. The queue advances and scores your decision against the simulated outcome.
2. Open **Business cost** to see the effect of decisions and the per-hour queue cap. Use **+1 step** or **Run to end** to advance the simulation.
3. For the saved evaluation, choose **Config → Real PaySim test split**, then **Monitoring**. Leave drift injection off, window size at 24 and label delay at 1. Select **Generate Evidently report** for a downloadable HTML comparison. This replays saved predictions; it does not monitor site visitors.
4. To try the API directly, use the [sample request](deploy/README.md#api) or the interactive docs. A calibrated score below `0.01001` means approve, `[0.01001, 0.34)` means manual review, and `0.34` or higher means auto-block. Send `dest_prior_tx_count` for deterministic, stateless replay. Otherwise the demo's in-memory history is shared and temporary.

## What the frozen model achieved

The 15-feature XGBoost model was selected on validation average precision (0.63422). We fitted Platt calibration and selected the two cutoffs using validation data, then kept them fixed for the 89,688 test payments. Test AP was **0.72151** and ROC-AUC **0.97764**. The policy approved 85,692 payments, sent 3,095 to review and blocked 901.

**The policy missed an operating target.** It auto-blocked 2.52% of legitimate value on test, above the 1.51% validation guardrail. Review demand averaged 26.01 per hour but peaked at 575 and exceeded 50 in 20 of 119 hours. The offline estimate of 97.69% fraud value stopped assumes analysts review every referral and catch 90% of referred fraud. The demo's hard hourly cap can give a different result. See the [cost assumptions, ablation and limitations](docs/MODULE_5_MODEL_REPORT.md).

## Reproduce on CPU

Install Git and [uv](https://docs.astral.sh/uv/). The commands below run on a regular CPU without a GPU, Docker or a cloud account. `uv` installs Python 3.13 and the pinned [analysis](module5/requirements.txt) and [demo](deploy/requirements.txt) packages in separate environments. On Debian or Ubuntu, install `libgomp1` if the OpenMP runtime is missing. Only load model files you trust.

### Check the submission without downloading PaySim

```bash
git clone https://github.com/KietLe2504/Intro_to_BA.git
cd Intro_to_BA
uv run --no-project --python 3.13 --with-requirements module5/requirements.txt python reproduce.py
```

This compares the deployment files with the saved model and predictions, replays test scores and costs, runs the Module 5 notebook and plots, and refits the selected configuration on the included 10:1 training split. It checks calibration, both cutoffs and all 298,584 validation and test decisions, then runs the API and monitoring tests and the PaySim replay. Look for `All requested checks passed.` Outputs go to `working/notebooks/`, `working/figures/` and `deploy/reports/`. Each replay replaces the monitoring files there.

### Rebuild from the original transactions

**On an 8 GB machine, use the check above.** The full notebooks can exhaust that much memory. For the raw workflow, use a machine with ample free memory and several GB of disk space. Our test environment had 4 CPU cores and 24 GiB of RAM.

Download and unzip the original 11-column [Kaggle PaySim CSV](https://www.kaggle.com/datasets/rupakroy/online-payments-fraud-detection-dataset). Replace the example path below with the path to your CSV. Keep the original row order. Our uncompressed `PS_20174392719_1491204439457_log.csv` has SHA-256 `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b`. Do not use the cleaned release CSV or `FE_OUTPUT.zip`.

```bash
uv run --no-project --python 3.13 --with-requirements module5/requirements.txt python reproduce.py --rebuild "/path/to/PS_20174392719_1491204439457_log.csv"
```

This includes the submission check, generates the synthetic fields, executes Modules 2–4, compares the rebuilt splits with the committed rows and refits the model on the rebuilt data. If you have the team's original synthetic archive, append `--reference "/path/to/data_synthetic.csv.gz"` to compare all 23 columns. The archive is optional.

### Repeat model selection and training

For the full search, run the following **instead of** the preceding rebuild. This adds 23 benchmarks, a 24-fit weight sweep, Optuna searches, calibration, policy selection, held-out evaluation, SHAP and charts. It compares the selected model, policy, scores and decisions with the deployment. This takes substantially longer than a refit.

```bash
uv run --no-project --python 3.13 --with-requirements module5/requirements.txt python reproduce.py --rebuild "/path/to/PS_20174392719_1491204439457_log.csv" --train
```

Each rebuild prints its own `working/rebuild-*/` directory. It contains `data_ready/`, `artifacts/` and `working/` for that run. No command above replaces the committed results or publishes a model. Delete old rebuild directories when you no longer need them.

### Run the app or check the public demo

See [deploy/RUN_LOCAL.md](deploy/RUN_LOCAL.md) to start FastAPI and Streamlit on your computer or run the tests and monitoring separately. To check the live site automatically, wake the Space first, then run these optional commands from the repository root. On Linux, Chromium may also need [system libraries](https://playwright.dev/python/docs/browsers#install-system-dependencies).

```bash
uv run --no-project --python 3.13 --with playwright==1.55.0 python -m playwright install chromium --only-shell
uv run --no-project --python 3.13 --with playwright==1.55.0 python deploy/smoke_space.py
```

The browser checks single and batch scoring, a review decision, business cost, PaySim monitoring and the downloaded Evidently HTML. Only publishing your own copy requires Hugging Face credentials: authenticate `hf` and run `bash deploy/publish.sh owner/space` for an existing Docker Space you control.

## Pipeline and evidence

| Phase | Entry points and outputs |
|---|---|
| 1. Business and context | [Problem and KPIs](module/Module_1_EDA_Business_Understanding.pdf) · [Generator](module5/generate_synthetic.py) → `working/data_synthetic.csv.gz` and generation metadata. Default seed 42. |
| 2. Exploration | [EDA](module/Module_2_EDA-E-commerce_Fraud_Detection.ipynb) reads the original PaySim CSV. |
| 3. Cleaning | [Cleaning](module/Module_3_Data_Cleaning.ipynb) reads the extended CSV and writes `working/cleaning/data_cleaned_v2_pre_fe.parquet`. |
| 4. Features | [Exploratory comparisons](module/Module_4_Feature_Engineering.ipynb) use the extended CSV. [Final preparation](module5/prepare_modelling_data.py) reads the cleaned Parquet, drops balance and duplicate features and writes [the contract](data_ready/metadata.json). Only training is resampled. |
| 5. Models | [Notebook](module/Module_5_Model_Development.ipynb) · [Training scripts](module5/) · [Results](artifacts/module5/) · [Frozen model](artifacts/model/). Steps 1–504 train, 505–624 validate, 625–743 test. |
| 6. Serving | [API](deploy/app/) · [Streamlit](deploy/ui/) · [Container](deploy/Dockerfile) · [Tests](deploy/tests/). PaySim hour is `(step - 1) % 24`. Recipient counts exclude all events at the current step. |
| 7. Monitoring | [Rules](deploy/monitoring/triggers.json) · [Window metrics](docs/monitoring/monitoring_windows.csv) · [Summary](docs/monitoring/monitoring_summary.json) · [Evidently HTML](docs/monitoring/drift_report.html) (download and open in a browser). |

The monitoring snapshot uses all 208,896 validation rows as the pre-deployment reference, not the artificially balanced training sample. The 89,688 test rows form five windows. Two consecutive false-block breaches trigger a threshold review at steps 673–696. The last 272 rows (721–743) trigger a drift alert **without labels**; the alert is a prompt to investigate, not proof of lower detection or an automatic retrain. Over the full period, Evidently flagged 1 of 16 columns (6.25%), below the 50% threshold for dataset drift. That comparison covers the whole test split, while the per-window PSI rules can flag a short-lived change.

The [original feature handoff](docs/FE_FIXES_DECISION.md) explains why the 18-column archive and early experiments are not model inputs. Use `data_ready/`, not `FE_OUTPUT.zip`. The final written report and presentation are separate deliverables.
