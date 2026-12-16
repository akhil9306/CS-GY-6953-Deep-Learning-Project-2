# Variant ideas_12: ideas [1, 2]

## Training traces (per sampling round)

| Round | Kept | From plain | From answer hint | Label-verified | Digit-level | Weak questions | Rescued by hint |
|---|---|---|---|---|---|---|---|
| rft_r0 | 3285 | 2805 | 480 | 993 | 0 | 773 | 474 |
| rft_r1 | 3548 | 3297 | 251 | 1104 | 0 | 302 | 250 |

## Validation accuracy (300 questions; v1 = the submitted main run)

| Model | Correct | All | A*B-C | (N-N)*N | N+N*N | N*N | v1 |
|---|---|---|---|---|---|---|---|
| SFT only | 293/300 | 97.67% | 88% | 98% | 100% | 100% | 292/300 |
| SFT + GRPO (best ckpt) | 298/300 | 99.33% | 96% | 100% | 100% | 100% | 298/300 |

## GRPO checkpoints (validation, all)

s50: 99.00% s100: 99.33% s150: 98.33% s200: 99.00% s250: 99.33% s300: 99.00% s350: 99.00% s400: 99.00% s450: 99.00% s500: 99.00%

Best: runs/grpo/checkpoint-250

Decision: NOT better than v1 on validation (99.33% vs 99.33%). Submit this variant only if it is better.
