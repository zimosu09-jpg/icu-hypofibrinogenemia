# Mortality prediction at the first low fibrinogen measurement in intensive care

Source code for *Multicenter evaluation of a 13-predictor ensemble for in-hospital mortality at the first low fibrinogen measurement in intensive care*.

[Download the reviewed ZIP](https://github.com/zimosu09-jpg/icu-hypofibrinogenemia/releases/download/model-13-24-v2/Analysis_Code_13_24.zip) · [Study release](https://github.com/zimosu09-jpg/icu-hypofibrinogenemia/releases/tag/model-13-24-v2) · [Hospital and calculator instructions](CLINICAL.md)

## Which model is used where?

| Predictor set | Components after selection | Fixed F1 threshold | Evaluation |
| --- | --- | --- | --- |
| 13, primary | Gradient boosting, random forest, ridge logistic regression | 0.2846990685560657 | MIMIC-IV test, MIMIC-III, eICU, two Chinese hospitals and research calculator |
| 24, comparator | Gradient boosting, linear discriminant analysis, radial basis support vector classifier | 0.33131768930658356 | MIMIC-IV test, MIMIC-III and eICU |

Both predictor sets came from the same MIMIC-IV fitting sample. Their component configurations were selected separately. The compact model includes creatinine and heart rate. Respiratory rate appears only in the 24-predictor comparator. Age and elapsed time determine hospital eligibility independently of the 13 scoring fields. [The model specification](config/reference.json) lists the ordered inputs, components, thresholds and reference fingerprints. Fibrinogen-only logistic regression provides a separate clinical comparison.

## Check the archive without access to clinical data

Extract the ZIP, open its root directory and run the following command using Python 3.9 or later. No third-party packages are needed for this step.

```sh
python -B tests/preflight.py
python -B tests/test_model_identity.py
```

The first check verifies file hashes, Python syntax, read-only SQL declarations, candidate grids, selected components, site mappings and calculator inputs. It does not open a database, instantiate an estimator, load a serialized object or score a patient. Source files use LF endings. If working from Git, preserve those endings for checksum verification.

The second check uses only synthetic metadata. It tests that the code rejects substitutions of the same predictor count, differences in predictor order, components or thresholds, and inconsistent model labels.

## Prepare an authorized research environment

The source archive excludes patient records, hospital workbooks, trained estimators, individual predictions and credentials. Access to the underlying databases and hospital data is governed separately. Keep derived files, model objects and local configuration in the approved environment. Only load trusted, locally generated or verified artifacts.

The recorded environment is Python 3.9.13. Use an isolated environment with the direct dependencies pinned in [requirements.txt](requirements.txt). For the database steps, install the PostgreSQL client with support for `psql --csv`. Supply connection settings through local libpq configuration or `PGHOST`, `PGPORT` and `PGUSER`. The scripts use `-w` for non-interactive access and accept `HYP_PSQL` as an optional executable path. Use a read-only role. Do not insert credentials in the scripts.

```sh
python -m pip install -r requirements.txt
```

| Database name used by the scripts | Source | Required schemas |
| --- | --- | --- |
| `mimiciv` | MIMIC-IV v3.1 | `mimiciv_hosp`, `mimiciv_icu`, `mimiciv_derived` |
| `mimiciii` | MIMIC-III v1.4 | `mimiciii`, `mimiciii_derived` |
| `eicu` | eICU-CRD v2.0 | `public` |

The SQL files specify the required source and derived relations, item mappings, units, ordering and time windows. They assume the derived concepts already exist. Check local schema compatibility before execution. Preserve row ordering and the definition of the first qualifying fibrinogen value (>20 and <200 mg/dL in ICU hours 0–24). Changes in database releases, concepts or ordering can change splits and results.

## Reproduce model development and evaluation

Run commands from the archive root in a fresh, controlled working directory. Commands below require the indicated approvals and resources. Filenames containing `acidemia` or `f2` retain historical script names. The SQL and fitted models concern hypofibrinogenemia.

### Keep replication outputs separate

All database commands below use the dedicated directory `outputs/study_13_24`. Run them in order from a fresh extraction. The development command stops if completed fitted files are already present. Before evaluating the models, the scripts check ordered inputs, components, thresholds and model labels against `config/reference.json`. A mismatch stops the workflow without replacing the selected model. Preserve the two metadata files and the local `locked_model.sha256` receipt beside each newly fitted model. The receipt detects changes to local files. It does not establish that the fitted parameters match the historical artifact. Use only trusted files. Clinical evaluation and the calculator still require the original, hash-verified compact model, kept separately under `outputs/frozen/compact`.

### 1. Develop both ensembles and evaluate the MIMIC-IV test and eICU cohorts

```sh
python scripts/run_hypofibrinogenemia_acidemia_template.py --output-dir outputs/study_13_24/development
python -B tests/preflight.py --development outputs/study_13_24/development
```

The first command requires both databases for a complete run. The script stratifies the MIMIC-IV patient split by outcome with seed 42. The fitting, calibration and internal test proportions are 60%, 15% and 25%. In the fitting sample it screens 26 candidates, then selects the L1 penalty using tenfold cross-validation over 100 values. The absolute standardized coefficient cutoff is 0.0001. The 24 retained variables form the full set. The 13 largest absolute coefficients form the compact set.

For each set, fivefold out-of-fold average precision ranks 211 configurations in 14 registry groups. The code evaluates all 469 combinations of one, two or three group winners. Components are refitted in the fitting sample, sigmoid-calibrated in the calibration sample and averaged with equal weights. The calibration sample fixes the F1 threshold. The development specifications are saved before eICU evaluation. The single-variable comparator uses index fibrinogen.

The two output subdirectories are `compact` and `full`. The second command compares their aggregate ranking files, component labels, ordered predictors and thresholds against the recorded specifications. It does not read model binaries. A difference requires investigation. Rebuilding an ensemble in another environment does not guarantee byte-identical serialization. The historic fingerprints identify the original files. Exact historical replay requires the corresponding authorized data and original fitted artifacts.

### 2. Evaluate the historical MIMIC-III cohort and prepare descriptive summaries

```sh
python scripts/evaluate_locked_models_mimiciii.py --output-dir outputs/study_13_24/mimiciii
python scripts/export_hypofibrinogenemia_baseline_aggregates.py --output-dir outputs/study_13_24/baseline
python scripts/refresh_locked_subgroup_aggregates.py
```

The MIMIC-III adapter restores both ensembles and uses MIMIC-IV partitions to reconstruct the single-variable comparator. The MIMIC databases can overlap. MIMIC-III is a historical comparison. The subgroup extension adds the exploratory leukopenia strata after model development.

### 3. Compute paired comparisons and uncertainty

```sh
python scripts/run_hypofibrinogenemia_additional_analyses.py
python scripts/run_hypofibrinogenemia_remaining_sensitivities.py --database mimiciv
python scripts/run_hypofibrinogenemia_remaining_sensitivities.py --database mimiciii
python scripts/run_hypofibrinogenemia_remaining_sensitivities.py --database eicu
python scripts/aggregate_hypofibrinogenemia_remaining_sensitivities.py
```

The additional analysis uses queries under `sql/comparators` for the available-at-index SOFA comparison and eICU cohort definitions. The eICU sensitivity query in `sql/sensitivity` supplies additional stratification variables. Leave the primary model queries in their original locations. The optional `run_hypofibrinogenemia_eicu_resume.py` continues an interrupted additional analysis only after a verified MIMIC-IV checkpoint.

The `treatment_mapping_status.csv` file written by the additional analysis or its eICU resume script records an interim restriction on access to MIMIC-IV `d_items`. The subsequent MIMIC-IV sensitivity step uses `sql/mimiciv_hypofibrinogenemia_treatment_metadata.sql` for the completed plasma and cryoprecipitate analysis in Table S10. Both MIMIC-IV and eICU include recorded treatment from ICU admission through the index time.

Use the `overall` rows of `outputs/study_13_24/sensitivities/remaining_sensitivity_metrics.csv` for the ensemble results in Tables 2 and 4. Confidence intervals use 1,000 resamples of patients in MIMIC and hospitals in eICU. The preliminary bootstrap output from the development runner does not supply the hospital-clustered intervals. Read the fibrinogen-only point estimates from `compact/locked_validation_metrics.csv` in the development and MIMIC-III output directories.

### 4. Prepare supplementary analyses and evaluate the compact model at both hospitals

```sh
python scripts/prepare_hypofibrinogenemia_figure_aggregates.py
python scripts/run_f2_acidemia_exact_analysis.py
```

See [CLINICAL.md](CLINICAL.md) for the two-site complete-case evaluation, unit conversions, grouped curve coordinates and local calculator. Both sites used the original compact artifact. The second site's evaluation depends on the specified albumin conversion. The 24-predictor comparator was never substituted at either site.

## From outputs to the manuscript

| Manuscript item | Source |
| --- | --- |
| Table 1 and Figure 1 | Cohort flow in the SQL adapters, split summaries, database evaluation manifests and site intake |
| Tables 2 and 4, Figure 2 | Overall ensemble results described above, fibrinogen-only point estimates and compact curve files |
| Table 3 and Figure 3 | Site-specific aggregate outputs and grouped coordinates described in CLINICAL.md |
| Figure 4 and Table S12 | Compact calculator, input definitions and public metadata |
| Tables S1–S3, Figures S1, S2, S9 and S10 | Baseline summaries, missingness, development rankings, fitting-sample coefficient paths, correlations and model curves |
| Table S4, Figure S8 | `outputs/study_13_24/comparisons` including the paired comparison files |
| Table S5, Figure S12 | Compact permutation SHAP aggregates for the internal test sample |
| Tables S6–S11 | Sensitivity summaries, paired analysis outputs and entry-rule comparisons |
| Figures S3–S7 and S11 | Subgroup summaries from the transport and subgroup adapters |
| Figure S13 | Separate first-day minimum and 24-hour landmark analysis |

The code generates analytical results and figure inputs. Page layout, artwork, screenshots and manuscript production are outside this source release. [Source provenance](config/provenance.json) distinguishes original source hashes from the portable copies. Individual run manifests were available for the primary runner, registry, transport extension, comparator scripts and SQL. Other supporting files are identified separately. `SHA256SUMS` covers the complete release except the checksum list itself.

