# JustiGraph

Code for *JustiGraph: Justification-Preserving Sparsification of Temporal Evidence Graphs for Faithful and Verifiable Explanations of Early Acute Coronary Syndrome Risk*.

JustiGraph estimates the risk of acute coronary syndrome (ACS) in the emergency department at three decision times and explains each estimate with a small, audited set of findings:

- **Evidence graph and risk model:** the findings recorded for a visit are nodes; an attention network, trained with random removal of evidence, estimates the risk.
- **JPS** (justification-preserving sparsification) searches for a small evidence set that keeps the estimate when random other evidence is added. A statistical audit on new random contexts confirms the set.
- **JPS-T** updates the set at the next decision time, starting from the evidence that did not change.
- **Narratives:** a local language model describes the set, and deterministic rules check every sentence.

This is research code. It is **not a medical device and not for clinical use**.

## What is not in this repository

There are no patient data, no trained models and no result files. The study uses MIMIC-IV, MIMIC-IV-ED and MIMIC-IV-ECG, which credentialed users can obtain from [PhysioNet](https://physionet.org). Trained models and per-visit outputs are derived from patient data and cannot be shared.

The code that builds the cohort from the raw tables is not included either. [DATA.md](DATA.md) defines the files the pipeline expects.

## Layout

The study ran in three stages. Each stage reads the outputs of the earlier ones and never changes them. The folder names are used in the configuration files, so please keep them.

| Folder | Content |
|---|---|
| `JustiGraph/` | Stage 1: evidence at each decision time, evidence graph, risk models and baselines. It also holds the first, superseded version of the explanations. |
| `JustiGraph_v2/` | Stage 2: the robust certificate, JPS, JPS-T and the attribution baselines (experiments E1 to E4). |
| `JustiGraph_v2_1/` | Stage 3: Tree-of-Evidence baseline, paired comparisons, the temporal test set and the final narratives (E5). |
| `analysis/` | Cohort description and subgroup analysis; both write aggregates only. |
| `paper/` | Tables and figures from the aggregate exports. |

## Installation

Python 3.11 or later:

```bash
pip install -r requirements.txt
```

A GPU is strongly recommended for the full run. The language model (Qwen2.5-7B-Instruct) runs in a separate vLLM environment; `JustiGraph/scripts/start_llm.sh` creates it. Without it, step 05 is skipped, and stage 3 then cannot run, because it reads the narratives of stage 2.

## Try it without patient data

This runs all three stages on synthetic data, on a CPU, with a stand-in for the language model. **The numbers it produces have no meaning.** It takes about 15 minutes on four CPU cores. The run is too small for `paper/make_figures.py`, because most values are hidden by the privacy rules.

```bash
S=/tmp/justigraph_synth
python JustiGraph/tests/make_synthetic.py $S
python JustiGraph_v2_1/tests/fake_llm.py 8011 &
A="--extra-config configs/smoke.yaml --set paths.root=$S --set project.run_tag=main --set llm.start_server=false --set llm.endpoint=http://127.0.0.1:8011/v1"
SMALL="--set explain.n_stays=16 --set explain.stability_stays=6 --set llm.n_stays=4"
FAST="--set explain.search_contexts=32 --set explain.audit_contexts=300 --set explain.eval_contexts=50"
bash JustiGraph/run_justigraph.sh $A $SMALL --set project.seeds=[11,23,37]
bash JustiGraph_v2/run_justigraph.sh $A $SMALL $FAST --set explain.calibration.n_stays=6
bash JustiGraph_v2_1/run_justigraph.sh $A $SMALL $FAST
kill %1
```

Tests with known answers:

```bash
python JustiGraph_v2/tests/test_certificate.py
python JustiGraph_v2_1/tests/test_certificate.py
python JustiGraph_v2_1/tests/test_narrative.py
```

## Reproduce the study

1. Put the files of [DATA.md](DATA.md) below one folder. The default is `~/justigraph`; change it in the three `configs/justigraph.yaml` files or with `--set paths.root=/your/folder`. **Keep this folder outside the git clone.**
2. Run the stages in this order. All steps are resumable.

```bash
bash JustiGraph/run_justigraph.sh
bash JustiGraph_v2/run_justigraph.sh
bash JustiGraph_v2_1/run_justigraph.sh
bash JustiGraph_v2_1/run_justigraph.sh --temporal
python analysis/cohort_summary.py --out JustiGraph_cohort_summary.csv
python analysis/subgroup_analysis.py --out JustiGraph_subgroups.csv
```

Outputs are written to `<root>/<stage>/outputs/`. Only the zip files in `outputs/export/` and the two CSV files are meant to leave the machine that holds the data. They contain aggregates; counts from 1 to 9 are hidden, and an audit stops the export if one is found.

3. Make the tables and figures from the exports:

```bash
cd paper
python make_tables.py JustiGraph_v2_1_Results_<date>.zip --temporal JustiGraph_v2_1_Temporal_Results_<date>.zip --narratives
python make_figures.py JustiGraph_v2_1_Results_<date>.zip --narratives
python make_subgroups.py JustiGraph_subgroups.csv
python make_figure_1.py
```

### Which script produces which result

| Result in the paper | Computed by | Table or figure made by |
|---|---|---|
| Scenario and workflow figure (invented patient) | no data | `paper/make_figure_1.py` |
| Cohort flow and characteristics | `analysis/cohort_summary.py` | read from its CSV file |
| Discrimination and calibration of the risk models | `JustiGraph/scripts/03_train.py` | `make_tables.py` (`tab_discrimination`, `tab_deciles`) |
| Choice of ε and p on the selection split | `JustiGraph_v2/scripts/04_explain.py` | `make_tables.py` (`tab_calibration`) |
| E1, size and robustness of the sets | `JustiGraph_v2/scripts/04_explain.py`; Tree-of-Evidence: `JustiGraph_v2_1/scripts/04_baseline.py` | `make_figures.py` (`Fig4_size_fidelity`), `make_tables.py` (`tab_fidelity`, `tab_matched`) |
| E2, consistency over time | the same two scripts | `make_figures.py` (`Fig5_temporal_consistency`), `make_tables.py` (`tab_temporal`) |
| JPS against Shapley + pruning, paired | `JustiGraph_v2_1/scripts/04_baseline.py` | `make_tables.py` (`tab_direct_size`, `tab_direct_drift`) |
| E1 and E2 on the temporal test set | `JustiGraph_v2_1/run_justigraph.sh --temporal` | `make_tables.py` (`tab_fidelity_temporal`, `tab_temporal_temporal`) |
| Patient groups | `analysis/subgroup_analysis.py` | `make_subgroups.py` (`Fig9_subgroups`, `tab_subgroups*`) |
| Insertion and deletion curves | `JustiGraph_v2/scripts/04_explain.py` | `make_figures.py` (`Fig3_insertion_deletion`) |
| E3, stability | `JustiGraph_v2/scripts/04_explain.py` | `make_figures.py` (`Fig6_stability`) |
| E4, training with and without evidence removal | `JustiGraph_v2/scripts/04_explain.py` | `make_figures.py` (`Fig7_removal_aware_training`) |
| E5, narratives | `JustiGraph_v2_1/scripts/05_narratives.py` | `make_figures.py` (`Fig8_narratives`), `make_tables.py` (`tab_narratives`) |

The numbers in the file names are not the figure numbers of the paper.

### Settings that matter for the comparison with the paper

- **Gradient boosting:** the paper uses scikit-learn's `HistGradientBoostingClassifier` (version 1.9.1, on the CPU), which is the default here: learning rate 0.05, at most 31 leaf nodes, up to 400 iterations with early stopping on 10% of the training data. `--set baselines.gbm.backend=xgboost` selects XGBoost instead, which is a different model and gives different numbers.
- **Certificate:** ε and p are chosen by a fixed rule on the selection split, not on the test set. The certificate was designed after a first version had been evaluated on the same test visits; the temporal test set was added for this reason.
- **Narrative errors:** report the `draft_*` measures. Errors in the final texts are zero by construction, as far as the automatic rules detect them. The rules have not been validated by people; `JustiGraph_v2_1/scripts/07_review.py` supports such a check.
- **Changes for publication:** paths, comments and the README files were edited, and the choice of the gradient boosting model was made explicit. The methods are unchanged.

## Data protection

- Run the pipeline only where you are allowed to keep the MIMIC data. The language model client refuses any address other than the local machine, so that no patient data reach an external service.
- Never commit data, models or outputs. `.gitignore` blocks the usual file types, but it is no substitute for care.

## Licence and citation

MIT licence, see [LICENSE](LICENSE). It covers the code only, not the MIMIC data. Please cite as given in [CITATION.cff](CITATION.cff).
