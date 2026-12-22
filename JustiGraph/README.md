# Stage 1: evidence graph and risk models

```bash
bash run_justigraph.sh --smoke     # quick check on 3,000 patients (run_tag smoke)
bash run_justigraph.sh             # full run (run_tag main)
```

| Step | Content |
|---|---|
| `00_check` | Checks the input files and prints the `d_labitems` label of each laboratory item. |
| `01_build` | Evidence available at T0 (index ECG + 5 min), T1 (arrival + 1 h) and T3 (arrival + 3 h). |
| `02_encode` | Evidence graph: a node is a feature and a value bin; bins come from the training split only. |
| `03_train` | Evidence-graph network (three seeds, and one model without evidence removal), gradient boosting, logistic regression; discrimination and calibration. |
| `04_explain`, `05_narratives` | First version of the explanations and narratives. **Superseded by stages 2 and 3; the paper does not report these results.** |
| `06_report` | Summary, privacy audit and export. |

- **Inputs:** see [DATA.md](../DATA.md).
- **Outputs:** `<root>/JustiGraph/outputs/`.
- **Repeat a step:** delete `outputs/logs/<run_tag>/done/<step>`.
- **Change a setting:** `--set key=value`, for example `--set explain.n_stays=1000`. Write floats with a dot.

## Model

Attention takes a keep weight m in [0, 1] for every node, added as log m to the key logits. m = 0 removes a node exactly; values in between are used only by gradient-based baselines. During training, evidence is removed at random, so that the network has seen incomplete inputs before the explanations remove evidence.

## Why the explanations were replaced

The first certificate only asked whether the estimate from the set alone is close to the full estimate. With several dozen candidate findings, a single one often meets this by coincidence, and the search stopped there. Stage 2 therefore requires that the estimate also holds when random other evidence is added.
