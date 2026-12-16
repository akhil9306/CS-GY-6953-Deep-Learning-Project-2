# Script-trace variant (SFT on script-written training solutions + GRPO step reward)

| Model | Correct | All | N * N - N | (N - N) * N | N + N * N | N * N | N - N | N + N | v1 |
|---|---|---|---|---|---|---|---|---|---|
| SFT only | 294/300 | 98.00% | 88% | 100% | 100% | 100% | 100% | 100% | 292/300 |
| SFT + GRPO (best ckpt) | 297/300 | 99.00% | 96% | 98% | 100% | 100% | 100% | 100% | 298/300 |

GRPO checkpoints (validation): s50: 98.67% s100: 98.33% s150: 99.00% s200: 98.67% s250: 98.67% s300: 98.67% s350: 99.00% s400: 98.67% s450: 98.67% s500: 98.67%
Best: runs/grpo/checkpoint-350

Best model on validation: SFT + GRPO (best ckpt) (99.00%) -> file submission.csv
Decision: NOT better than v1 on validation (99.00% vs 99.33%). Submit submission.csv only if it is better.
