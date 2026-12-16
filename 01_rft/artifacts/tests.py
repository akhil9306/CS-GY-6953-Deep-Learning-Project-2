"""CPU-only sanity checks (no GPU / model download). Run: python tests.py"""
import ast
import operator
import re

from common import (CAP, DATA, FEWSHOT, LORA_PRESETS, TASK, expected_params, messages,
                    parse_answer, read_csv)
from rewards import digit_match, shaped_reward, starter_reward

# Starter parser behaviour is unchanged.
assert parse_answer('Working: 5 + 2 = 7\nFINAL: 7') == 7
for bad in ('7', 'FINAL: 7\nFINAL: 8', 'FINAL: 7.0', 'FINAL: 7\nextra', ''):
    assert parse_answer(bad) == -999999

# Rewards.
assert starter_reward(['FINAL: 7', 'FINAL: 8', '7'], [7, 7, 7]) == [1.0, 0.1, 0.0]
r = shaped_reward(['FINAL: 5122', 'FINAL: 5148', 'FINAL: 1', 'nothing'], [5122] * 4)
assert r[0] == 1.0 and r[3] == 0.0 and 0.1 <= r[2] < r[1] < 0.4, r
assert digit_match(5148, 5122) == 0.5 and digit_match(-3, 3) == 0.0
conv = [[{'role': 'assistant', 'content': 'FINAL: 3'}]]
assert shaped_reward(conv, [3]) == [1.0]

# Every "a op b = c" in the few-shot demos is arithmetically correct and each demo parses.
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def ev(s):
    def go(n):
        if isinstance(n, ast.BinOp):
            return OPS[type(n.op)](go(n.left), go(n.right))
        return n.value
    return go(ast.parse(s, mode='eval').body)


rows = {r['expression'] for f in ('train', 'validation', 'test') for r in read_csv(DATA / f'{f}.csv')}
for expr, comp in FEWSHOT:
    assert expr not in rows, f'few-shot {expr} overlaps the dataset'
    assert parse_answer(comp) == ev(expr), (expr, comp)
    for line in comp.splitlines()[:-1]:
        parts = [p.strip() for p in line.split('=')]
        assert len({ev(p) for p in parts}) == 1, line

# Prompt is fixed and does not leak difficulty / id.
m = messages('12 + 3')
assert m == [{'role': 'user', 'content': TASK.format(expr='12 + 3')}]
assert not re.search(r'easy|medium|hard|test_|train_', m[0]['content'])

# LoRA presets respect the cap; starter preset matches the PDF (540,672).
assert expected_params('starter_qv8') == 540_672
for name in LORA_PRESETS:
    n = expected_params(name)
    print(f'{name:>12}: {n:>9,} trainable params')
    assert n <= CAP, name

# Data overview.
for split in ('train', 'validation', 'test'):
    rs = read_csv(DATA / f'{split}.csv')
    pats = sorted({re.sub(r"\d+", "N", r['expression']) for r in rs})
    print(f'{split}: {len(rs)} rows, patterns {pats}')
print('All tests passed.')
