# family2: frozen comparison family

Primary n=8956; corrected linear gains. Intervals are conditional on the frozen checkpoints.

| Comparison | Difference | Simultaneous interval | Holm p | Reject |
|---|---:|---:|---:|---|
| F2.1 | +0.05633 | [+0.0416, +0.0709] | 0.000400 | True |
| F2.2 | +0.15047 | [+0.1328, +0.1683] | 0.000400 | True |

## Corroborating endpoints

Descriptive paired endpoints. A catalog ordering requires both bounds to agree; these endpoint comparisons do not identify the unobserved true-gain ordering.

| Comparison | Endpoint | Difference | Direction agrees with primary |
|---|---|---:|---|
| F2.1 | dcg@10_upper | +0.05864 | True |
| F2.2 | dcg@10_upper | +0.14574 | True |
