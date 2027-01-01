# Which data and features should I use?

Use the **five categorical context fields** described in the [data dictionary](Data_Dictionary.md). The earlier six-continuous-field design, `FE_OUTPUT.zip` and the old branch comparison figure are historical material. They are not inputs to the submitted model.

- **Generation:** [generate_synthetic.py](../module5/generate_synthetic.py) reconstructs the team's extension from the original 11-column PaySim CSV. With seed 42, the generated values matched the supplied archive in all 23 columns over 6,362,620 rows. The comparison checks parsed values, not the compressed file bytes. Append `--reference "/path/to/data_synthetic.csv.gz"` to the rebuild command to repeat this check.
- **Cleaning and exploration:** Module 3 keeps 17 columns for diagnosis. Module 4 compares alternatives. [prepare_modelling_data.py](../module5/prepare_modelling_data.py) takes the Module 3 Parquet and applies the [final feature decisions](FE_FIXES_DECISION.md). The [model contract](../data_ready/metadata.json) lists 15 predictors, including six derived from the simulated context, and a nine-predictor baseline with no added context.
- **Scope:** The generator uses `isFraud` and a balance check that requires a post-payment value (`inc_scale=0.25`). Neither is passed directly to the classifier, but the generated categories still carry information from both. The experiment measures a simulation. Setting `inc_scale` to zero would change the dataset and would **not** remove the dependence on the label.

Follow the [CPU instructions](../README.md#reproduce-on-cpu) to reproduce the splits, refit the selected model or repeat the full search. No manual transfer from another branch is required.
