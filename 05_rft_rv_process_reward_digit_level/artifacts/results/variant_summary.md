# Variant ideas_1234: ideas [1, 2, 3, 4]

## Training traces (per sampling round)

| Round | Kept | From plain | From answer hint | Label-verified | Digit-level | Weak questions | Rescued by hint |
|---|---|---|---|---|---|---|---|
| rft_r0 | 3295 | 2863 | 432 | 978 | 987 | 724 | 427 |
| rft_r1 | 3524 | 3206 | 318 | 1018 | 1072 | 390 | 318 |

## Validation accuracy (300 questions; v1 = the submitted main run)

| Model | Correct | All | A*B-C | (N-N)*N | N+N*N | N*N | v1 |
|---|---|---|---|---|---|---|---|
| SFT only | 288/300 | 96.00% | 80% | 98% | 100% | 100% | 292/300 |
| SFT + GRPO (best ckpt) | 295/300 | 98.33% | 94% | 100% | 98% | 100% | 298/300 |

## GRPO checkpoints (validation, all)

s50: 97.33% s100: 98.00% s150: 97.67% s200: 98.00% s250: 98.33% s300: 98.33% s350: 98.33% s400: 98.00% s450: 98.33% s500: 98.33%

Best: runs/grpo/checkpoint-500

Decision: NOT better than v1 on validation (98.33% vs 99.33%). Submit this variant only if it is better.
