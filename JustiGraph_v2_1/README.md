# Stage 3: Tree-of-Evidence, paired comparisons, narratives

Nothing is trained; the outputs of stages 1 and 2 are only read.

```bash
bash run_justigraph.sh --smoke       # quick check
bash run_justigraph.sh               # full run
bash run_justigraph.sh --temporal    # E1 and E2 on the temporal test set (separate export, no narratives)
python scripts/07_review.py          # optional: manual check of the narrative rules, 160 claims
```

| Step | Content |
|---|---|
| `00_check` | Files present, model gives the predictions of stage 1, sets of stage 2 belong to this data. |
| `04_baseline` | Tree-of-Evidence on the visits and with the certificate of stage 2; tables with all methods. |
| `05_narratives` | New narratives on 300 new visits × 2 decision times × 5 conditions. |
| `06_report` | Summary, privacy audit and export. |

If vLLM does not start, step 05 ends without narratives. Delete `outputs/logs/<run_tag>/done/05_narratives` and start again.

## Tree-of-Evidence baseline (arXiv 2604.07692)

Re-implemented from the description in the paper, not the authors' code: beam search (width 8) with score C(S) + λ·(1 − |p(S) − p(V)|) − μ·|S|, λ = 1, μ = 0.05, at most 10 steps, stop at τ_conf = τ_suff = 0.9.

- **`toe`:** search and stopping rule as published, then audited with our certificate. ACS is rare, so most probabilities are close to zero and the empty set already looks nearly right in probability units. The rule therefore stops early here; this follows from the low prevalence and is not a fault of the original work.
- **`toe_prune`:** the same search, continued until the certificate holds, then the same pruning as JPS. This is the fair comparison.
- **Differences from the paper:** evidence is our graph nodes instead of time windows and note chunks; there is no trained selector; equal states in a beam are merged. The quantities behind the two thresholds are assumed to be C(S) and 1 − |p(S) − p(V)|.

## Paired comparisons and time order

- `E1_E2_direct.csv`: paired differences `method_a − method_b` with patient-level bootstrap intervals, and the share of visits in which the set of `method_a` is smaller, equal or larger.
- `E2_time_order.csv`, `E2_temporal_ordered.csv`: if the index ECG was recorded more than 55 minutes after arrival, T0 is later than T1. These files count such visits and repeat the comparison without them.

## Narratives

- **Conditions:** `certified` (JPS-T set), `shapley_cert`, `shapley_prune`, `shapley_topk` (as many nodes as the JPS-T set), `free` (all evidence, never corrected).
- **Rules:** each clause and each finding is checked for wrong or missing citations, omitted evidence, findings outside the set, and a direction that contradicts the evidence.
- **Correction:** a draft with an error is sent back with the reasons, up to four drafts. What is still wrong is replaced by the description of the evidence.
- **Reading `E5_narratives.csv`:** `draft_*` describes the language model. `final_*` errors are zero by construction, as far as the rules detect them. `rejected_first`, `repaired` and `n_attempts` show the cost.
- **`E5_detectors_on_v2.csv`** compares the rules of stages 2 and 3 on the same texts. The older rules misread some phrases, so their rates should not be used.
- **`07_review.py`** draws claims in random order and asks a person for a judgement. Claims and answers stay where the data are; only `E5_detector_review.csv` is exported.
