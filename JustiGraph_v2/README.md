# Stage 2: robust certificate, JPS and JPS-T

Uses the evidence graphs and trained models of stage 1. Nothing is trained, and the files of stage 1 are only read.

```bash
bash run_justigraph.sh --smoke     # quick check on 100 visits
bash run_justigraph.sh             # full run
```

| Step | Content |
|---|---|
| `00_check` | Checks that the loaded models give the predictions of stage 1. |
| `04_explain` | Chooses the certificate on the selection split, then runs E1 to E4 on 2,000 test visits per decision time. |
| `05_narratives` | First run of the narratives. The paper reports those of stage 3, which has a corrected detector. |
| `06_report` | Summary, privacy audit and export. |

If GPU memory runs out: `--set compute.mask_chunk=65536 --set compute.infer_batch=8192`.

## The certificate

For a visit with evidence V, model logit f and evidence set S:

1. **Robust sufficiency:** `P_R(|f(S ∪ R) − f(V)| ≤ ε) ≥ p`. R is a random subset of V; for each context, a keep probability is drawn from U(0, 1).
2. **Point sufficiency:** `|f(S) − f(V)| ≤ ε`.
3. **Necessity:** `|f(V) − f(V \ S)| ≥ δ`, with δ = 0.5.

- **Audit:** condition 1 is tested on 1,000 new contexts that the search never saw. The one-sided 95% Clopper–Pearson lower bound must reach p. A set that fails is enlarged and audited again, at most three audits in total, with the error level split over them. The statement is per visit and concerns the sampling of contexts, not clinical truth.
- **Status:** `certified` (all three), `sufficient_only` (not necessary), `baseline` (the empty set is sufficient), `uncertified` (audit failed).
- **Choice of ε and p:** the strictest of (0.25, 0.9), (0.25, 0.8), (0.5, 0.9), (0.5, 0.8) for which the median set size on 200 visits of the selection split is at most 10 for both JPS and Shapley + pruning.

## Methods

- **`jps`:** greedy selection on the mean gap over random contexts, then pruning until no node can be dropped.
- **`jps_t`:** JPS that starts from the unchanged evidence of the previous explanation, which is also pruned last.
- **`shapley_prune`:** a Shapley ranking with the same certificate and pruning. It separates the effect of the certificate from that of the search.
- **`shapley`, `ig`, `occlusion`, `attention`, `maskopt`, `random`:** the shortest prefix of the ranking that meets the same certificate.
- **`jps_v1`:** the search of stage 1 under the new audit.

## Tables (`outputs/results/<run_tag>/tables`)

| Experiment | Files |
|---|---|
| E1 size, status, pass rates | `E1_fidelity.csv`, `E1_at_k.csv`, `E1_by_label.csv`, `E1_matched_size.csv`, `E1_calibration.csv` |
| E2 consistency over time | `E2_temporal.csv` |
| E3 stability | `E3_stability.csv` |
| E4 removal-aware training | `E4_removal_training.csv` |
| E5 narratives | `E5_narratives.csv` |

`auc_del_path` measures deletion toward the output of the empty graph and is capped there, so that overshooting earns nothing.
