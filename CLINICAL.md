# Compact model, hospital evaluation and local calculator

The hospital analyses and calculator share one 13-predictor model. The 24-predictor comparator is evaluated in the database analyses only. The numeric suffixes in the source filenames preserve the original script names.

## Prerequisites

Run from the repository root in the study environment with Python assertions enabled. These scripts use NumPy, pandas, SciPy, scikit-learn, joblib and openpyxl. Keep the two institutional workbooks outside the repository. Never publish the local output directory.

These workflows require authorized local access to the original model at `outputs/frozen/compact/locked_model.pkl`. Neither weights nor hospital records accompany the code. The loader checks SHA-256 before deserializing the same bytes and then checks feature order, components and threshold. A newly trained artifact in `outputs/study_13_24/development` has a separate role. Do not substitute it or change the digest.

```text
37cc11d6f73422853fa796b77da7318a22b4e4e77874427c661a5381bc723b73
```

`scripts/compact_contract.py` defines the units, bounds and order. The ensemble averages the positive-class probabilities from gradient boosting, random forest and ridge logistic regression. The classification threshold is 0.2846990685560657. Both hospital analyses and the calculator take all 13 measurements, including creatinine and heart rate. Age and elapsed time establish eligibility. The study endpoint is in-hospital death.

To check the public reference parameters without any model or clinical data, run

```sh
python -c "import sys; sys.path.insert(0,'scripts'); import compact_contract as c; c.check_ranges(); print(c.FEATURES)"
```

## Hospital evaluation

Set `XIANGYA_WORKBOOK` and `NANHUA_WORKBOOK` in the local environment to the two authorized workbook paths. Use the original layouts with headers on the first row. The schema in `SITES` uses zero-based worksheet indices and one-based column numbers in model input order. The Third Xiangya Hospital uses the first worksheet. The First Affiliated Hospital of University of South China uses the second. An encounter key is used in memory to exclude missing and duplicate keys. Binary outcomes use 1 for death and 0 for survival.

```sh
python scripts/audit_hospital_intake_20261125.py
python scripts/evaluate_legacy_two_hospital_20261125.py
python scripts/derive_figure8_curves.py
```

1. The input audit checks the headers and parsability of all 13 predictors plus age and time to the qualifying measurement. The local audit receipt binds each workbook to its SHA-256. These checks do not use the outcome.
2. The evaluator checks the same workbook digests. It retains adults with a qualifying measurement in the first 24 ICU hours, fibrinogen strictly between 20 and 200 mg/dL, valid complete inputs and a binary outcome. At the second hospital, fibrinogen is multiplied by 100, bilirubin divided by 17.1, blood urea nitrogen multiplied by 2.801 and creatinine divided by 88.4. The albumin column label gives no eligible complete cases there. The separate sensitivity analysis assumes g/L and divides by 10 to obtain g/dL. The manuscript reports this conditional estimate for the second hospital.
3. The site summaries use continuous probabilities. They include AUROC, average precision, Brier score, calibration in the large, calibration slope and observed-to-expected ratio. The code uses 2,000 within-site encounter resamples with seed 42 for percentile intervals. Each hospital is evaluated separately without refitting or recalibration.
4. The last script produces **Figure 3** coordinates for the current manuscript. It checks aggregate performance against the preceding output and joins grouped score thresholds for ROC and precision–recall displays. Calibration uses two score groups where event counts permit and a site-level point otherwise. The table estimates use the ungrouped scores.

Local receipts and summaries are written under `outputs/hospital_intake` and `outputs/two_hospitals`. The figure step expects a new `outputs/two_hospitals/figure3` directory and stops if one already exists. Keep all generated files in the authorized environment.

## Local calculator

The calculator uses the original model alone. It never opens the hospital workbooks. Launch it with

```sh
python scripts/serve_legacy.py
```

Open `http://127.0.0.1:8797/` in a local browser. Use the built-in synthetic example. The local application checks the model version and ordered inputs and serves its own JavaScript and stylesheet. The service binds only to loopback. Stop it with Ctrl+C.

The publicly displayed reference percentiles, units and bounds are encoded directly in `PUBLIC_RANGES`. A digest covers those parameters. `RANGE_SHA` records the original range-file digest for provenance. For each explanation, the calculator starts at the fitting-partition medians and averages the changes in predicted probability over eight fixed permutations and their reverses. The sum of the 13 contributions plus the reference probability must agree with the reported probability within 1e-8. These local explanations serve a different purpose from the study's aggregate feature-importance analysis.

## Compare the public calculator with the frozen source

The deployed application contains only the three selected calibrated estimators. Its `model_sha256` identifies this smaller inference file. Its `source_model_sha256` identifies the original compact file evaluated at both hospitals. The two hashes refer to different serializations of the selected scoring function. Neither binary is distributed. The local calculator reads the original file and selects those three estimators directly. It embeds the public input ranges and uses local-only privacy text.

To compare the public metadata without sending any inputs or opening a fitted model, save the response from the public metadata endpoint and check it in the pinned environment.

```sh
curl -fsS https://122.152.250.236/hypofibrinogenemia/api/meta -o web-meta.json
python -B tests/preflight.py --web-meta web-meta.json
```

This checks the deployed and source identities, all input fields, their order, units, bounds, timing and aggregation, the three components, threshold and policy fingerprints. The comparison does not call the prediction endpoint.

The optional `scripts/check_inference_identity.py` reconstructs the deployment dictionary in memory from the verified original file. It checks the three-component serialization against the deployed SHA-256 without exporting an estimator or making a prediction. Run it only in the authorized environment with the historical software versions. Serialization differences can alter the file digest.

