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

## Reproduce on Modal CPU

Clone this repository and run from its root. Use the [Modal CLI](https://modal.com/docs/guide) with an authenticated account (`uv tool install 'modal==1.7.1'` if needed). The CLI uploads the listed project inputs and runs the notebooks, models and tests remotely. Modal usage may incur charges; it is **not** needed for the public demo. Use only trusted model files.

```bash
git clone https://github.com/KietLe2504/Intro_to_BA.git
cd Intro_to_BA
modal run modal_cpu.py::validate
```

**No raw download needed for this check.** It compares the deployment bundle with the saved files, replays test scores and costs, runs the Module 5 notebook and plots, tests the API and monitoring, and refits the selected model from the committed 10:1 training split. It verifies out-of-fold validation calibration, both cutoffs and all validation/test decisions. This is a refit of the chosen configuration, not another model search.

To check the **public deployment** separately, run `modal run deploy/smoke_space.py::check`. Chromium opens the public site without signing in, scores single and batch requests, confirms a simulated review, opens the cost and monitoring screens, and downloads and renders the Evidently HTML. Wake the Space first if it has been idle.

For a **raw rebuild**, download the original 11-column [Kaggle PaySim CSV](https://www.kaggle.com/datasets/rupakroy/online-payments-fraud-detection-dataset). Our uncompressed `PS_20174392719_1491204439457_log.csv` has SHA-256 `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b`. Preserve the row order. Do not substitute the cleaned release CSV or `FE_OUTPUT.zip`.

```bash
export PAYSIM_RAW=/absolute/path/to/PS_20174392719_1491204439457_log.csv
# Optional: also compare every generated column with the team's original archive.
# export PAYSIM_REFERENCE=/absolute/path/to/data_synthetic.csv.gz
modal run modal_cpu.py::validate --rebuild
```

For the **full training run**, use the following **instead of** `--rebuild`. It includes the raw rebuild, 23 benchmarks, a 24-fit weight sweep, Optuna searches, calibration, cost policy selection, held-out evaluation, SHAP and plots. It checks the selected policy, scores and tiers against deployment. This takes substantially longer than refitting.

```bash
modal run --detach modal_cpu.py::validate --train
```

The runner uses separate Python 3.13 environments for [analysis](module5/requirements.txt) and the [demo](deploy/requirements.txt), 4 CPUs and 24 GiB RAM. Outputs stay in the temporary worker; the checks print to the run log and do not overwrite the checkout or redeploy the Space. The raw workflow can exhaust an 8 GB machine. For a standalone app, tests and persistent monitoring files, see [deploy/RUN_LOCAL.md](deploy/RUN_LOCAL.md). To publish to an existing Docker Space you control, authenticate `hf` and use `bash deploy/publish.sh owner/space`.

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
