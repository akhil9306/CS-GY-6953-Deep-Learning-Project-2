# Variant ideas_123: ideas [1, 2, 3]

## Training traces (per sampling round)

| Round | Kept | From plain | From answer hint | Label-verified | Digit-level | Weak questions | Rescued by hint |
|---|---|---|---|---|---|---|---|
| rft_r0 | 3285 | 2805 | 480 | 993 | 0 | 773 | 474 |
| rft_r1 | 3556 | 3306 | 250 | 1097 | 0 | 293 | 249 |

## Validation accuracy (300 questions; v1 = the submitted main run)

| Model | Correct | All | A*B-C | (N-N)*N | N+N*N | N*N | v1 |
|---|---|---|---|---|---|---|---|
| SFT only | 292/300 | 97.33% | 88% | 96% | 100% | 100% | 292/300 |
| SFT + GRPO (best ckpt) | 298/300 | 99.33% | 98% | 98% | 100% | 100% | 298/300 |

## GRPO checkpoints (validation, all)

s50: 99.00% s100: 98.67% s150: 99.00% s200: 99.00% s250: 98.33% s300: 99.33% s350: 99.00% s400: 99.33% s450: 99.33% s500: 99.33%

Best: runs/grpo/checkpoint-500

Decision: NOT better than v1 on validation (99.33% vs 99.33%). Submit this variant only if it is better.
