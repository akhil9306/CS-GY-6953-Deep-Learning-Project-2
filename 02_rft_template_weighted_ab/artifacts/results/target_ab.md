# A * B - C weighting x2.0: paired comparison on validation (checkpoint 350)

| Arm | Checkpoint | A*B-C correct | Other templates | Total | Fixed vs A | Broken vs A | Net |
|---|---|---|---|---|---|---|---|
| A s42 (main run) | grpo/checkpoint-350 | 48/50 | 250/250 | 298/300 | - | - | - |
| B s42 | tgtB_s42/checkpoint-350 | 47/50 | 248/250 | 295/300 | 0 | 3 | -3 |
| B s43 | tgtB_s43/checkpoint-350 | 47/50 | 249/250 | 296/300 | 0 | 2 | -2 |

Training exposure:
- B s42: A*B-C = 55.2% of the GRPO pool, 234 distinct questions, 500 steps completed
- B s43: A*B-C = 55.1% of the GRPO pool, 241 distinct questions, 500 steps completed

Decision rule: switch to B only if every B seed has Net > 0 and fixes more A*B-C questions than it breaks elsewhere. Otherwise keep the current submission.
