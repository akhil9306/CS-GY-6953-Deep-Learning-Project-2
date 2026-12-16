# Script-trace variant 'compact' (format compact, SFT share of train 0.667): SFT on script-written training solutions + GRPO step reward

Previous long-format script run: SFT 294/300, SFT + GRPO 297/300.

| Model | Correct | All | N * N - N | (N - N) * N | N + N * N | N * N | N - N | N + N | v1 |
|---|---|---|---|---|---|---|---|---|---|
| SFT only | 297/300 | 99.00% | 96% | 100% | 100% | 100% | 100% | 98% | 292/300 |
| SFT + GRPO (best ckpt) | 295/300 | 98.33% | 94% | 100% | 100% | 98% | 100% | 98% | 298/300 |

GRPO checkpoints (validation): s50: 98.33% s100: 98.33% s150: 98.33% s200: 98.33% s250: 98.00% s300: 98.00% s350: 98.00% s400: 98.33% s450: 98.33% s500: 98.33%
Best: runs/grpo/checkpoint-500

Best model on validation: SFT only (99.00%) -> file submission_sft.csv
Decision: NOT better than v1 on validation (99.00% vs 99.33%). Submit submission_sft.csv only if it is better.
