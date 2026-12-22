# Input data

The code that builds the cohort is not part of this repository. This page describes what the pipeline expects, so that you can prepare the files from your own credentialed copy of MIMIC. `JustiGraph/tests/make_synthetic.py` writes a small synthetic example of the same layout and is the quickest reference for column names and types.

All paths are relative to `paths.root` (default `~/justigraph`).

## Raw files from PhysioNet

| Path | Source |
|---|---|
| `data/raw/mimic-iv/hosp/labevents.csv.gz`, `d_labitems.csv.gz` | MIMIC-IV v3.1 |
| `data/raw/mimic-iv-ecg/record_list.csv`, `machine_measurements.csv` | MIMIC-IV-ECG v1.0 |
| `data/raw/mimic-iv-ed/ed/edstays.csv.gz` | MIMIC-IV-ED v2.2; read only by `analysis/subgroup_analysis.py`, and only if the cohort file has no column `race` |

## Prepared files

### `data/processed/main/cohort_final.parquet`: one row per emergency department visit

| Column | Meaning |
|---|---|
| `stay_id`, `subject_id` | Identifiers of MIMIC-IV-ED |
| `t_arr`, `outtime` | Arrival and departure (`outtime`: only for `analysis/cohort_summary.py`) |
| `t_ecg_index`, `index_study_id` | Time and MIMIC-IV-ECG `study_id` of the index ECG |
| `T0`, `T1`, `T3` | Decision times: index ECG + 5 min, arrival + 1 h, arrival + 3 h |
| `label_acs` | 1 if the visit has a diagnosis of ACS, otherwise 0 |
| `split` | `train`, `val`, `select`, `calib`, `test` or `test_temporal`; all visits of a patient are in the same split |
| `age`, `sex` (`M`/`F`), `race` | For the cohort description and the subgroups |
| `cc_chest_pain`, `anchor_year_group` | Only for `analysis/cohort_summary.py` |

**Inclusion:** age 18 or older with a recorded disposition; a 12-lead ECG between 30 minutes before and 120 minutes after arrival (the earliest is the index ECG); a chief complaint of chest pain or an equivalent, or blood drawn for troponin T within three hours of arrival; more than six hours since the patient's preceding visit; an index ECG that passed an automatic signal quality check.

**Outcome:** one of these codes among the ED diagnoses or the discharge diagnoses of the linked hospital stay, in any position. ICD-10-CM: I20.0, I21.0 to I21.4, I21.9, I22, I24.0, I24.8, I24.9. ICD-9-CM: 411.1, 410.x0, 410.x1, 411.81, 411.89. Not counted: I21.A1, I21.A9, 410.x2.

**Splits:** patients with the anchor year group 2017–2019 form `test_temporal`. The others are assigned at random, by patient and stratified by any visit with ACS: 60% `train`, 10% `val`, 10% `select`, 5% `calib`, 15% `test`.

### `data/processed/main/static_T0.parquet`, `static_T1.parquet`, `static_T3.parquet`

One row per `stay_id`, only with information available at that decision time. Every other column is a numeric feature; missing values are allowed. The **prefix sets the type** of the evidence node. A column that contains only 0 and 1 becomes a node only when it is 1.

| Columns | Type |
|---|---|
| `age`, `sex_male`, `arrival_*` | Demographic |
| `acuity` | Triage (ESI level, 1 is most urgent) |
| `triage_*`: `temperature`, `heartrate`, `resprate`, `o2sat`, `sbp`, `dbp`, `pain` | Vital sign |
| `cc_*`, for example `cc_chest_pain`, `cc_dyspnoea` | Chief complaint |
| `hx_*`, for example `hx_cad`, `hx_diabetes`; from encounters that ended before arrival | Previous disease |
| `med_*`, for example `med_statin`; and `medrecon_done` | Home medication |

The narrative rules know the names listed in `JustiGraph_v2_1/tests/test_narrative.py`. New feature names need an entry in `GROUPS` in `justigraph/narrative.py`.

### `data/processed/main/events_T0.parquet`, `events_T1.parquet`, `events_T3.parquet`

Vital signs charted up to the decision time, in long form: `stay_id`, `item` (such as `vital_heartrate`, `vital_o2sat`, `vital_sbp`, `vital_dbp`), `value`, `dt_hours` (hours between charting and the decision time) and `source` (`vital`; other rows are ignored). The latest value of each item is used.

### Optional and descriptive files

- `data/processed/main/agents/ecg_tools.parquet` (**optional**; used in the paper): `study_id` and the 0/1 flags `ste_flag` (ST elevation), `std_flag` (ST depression) and `stmt_lbbb_or_paced` (left bundle branch block or paced rhythm). Without it, these three nodes are missing and the results differ from the paper.
- `data/processed/main/cohort_flow.csv` (only for `analysis/cohort_summary.py`): `step` (text that begins with the step number 1 to 5), `stays`, `patients`.

Laboratory values are taken directly from `labevents`. A result counts from its `storetime`; earlier results are samples drawn before arrival, within 365 days. The item identifiers are in `JustiGraph/configs/justigraph.yaml`.
