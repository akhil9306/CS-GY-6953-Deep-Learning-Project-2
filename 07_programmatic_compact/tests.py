"""CPU-only sanity checks (no GPU / model download). Run: python tests.py"""
import ast
import operator
import re

from common import (CAP, DATA, FEWSHOT_DIGITS, FEWSHOT_TENS, IDEAS, LORA_PRESETS, TASK, VARIANT,
                    expected_params, messages, parse_answer, read_csv)
from rewards import digit_match, process_reward, shaped_reward, starter_reward
import traces
from traces import (abc_slots, digit_level, label_bank, product_check, slot_credit,
                    trace_score)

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
for expr, comp in FEWSHOT_TENS + FEWSHOT_DIGITS:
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
# ---- variant tools (traces.py / process reward) ----
bank = label_bank()
nn = [r for r in read_csv(DATA / 'train.csv') if re.fullmatch(r'\d+ \* \d+', r['expression'])]
assert len(nn) == 300 and all(bank[tuple(map(int, r['expression'].split(' * ')))] == int(r['answer']) for r in nn)
assert all(ev(f'{x} * {y}') == v for (x, y), v in bank.items())       # bank = training labels
x, y = next(k for k in bank if k[0] >= 10)                              # some 2-digit x 1-digit label
# a fake A * B - C whose tens slot (split B = y*10 + 3) is known from the bank
e = f'{x} * {y}3 - 5'
sl = dict((o, (t, n)) for o, t, n in abc_slots(e))
assert sl['B'][0] == str(bank[(x, y)]) + '0'
good = f'{x} * {y}3 = {x} * {y}0 + {x} * 3\n{x} * {y}0 = {bank[(x, y)]}0\nFINAL: 1'
bad = f'{x} * {y}0 = {bank[(x, y)] + 1}0\nFINAL: 1'
assert product_check(good)[0] >= 1 and product_check(bad)[1] == 1
av, er = slot_credit(e, good)
assert er >= 1 and av >= er
assert slot_credit('12 + 3', 'FINAL: 15') == (0, 0)
# process reward: correct = 1.0, invalid = 0, wrong final with a verified partial > wrong without
gold = ev(e)
r = process_reward([good.replace('FINAL: 1', f'FINAL: {gold}'), 'nothing', good, bad], [gold] * 4,
                   expression=[e] * 4)
assert r[0] == 1.0 and r[1] == 0.0 and r[2] > r[3] >= 0.04, r
assert process_reward(['FINAL: 15', 'FINAL: 14'], [15, 15], expression=['12 + 3'] * 2) == [1.0, 0.04]
# digit-level format detector (idea 4)
assert digit_level(FEWSHOT_DIGITS[-1][1]) and not digit_level(FEWSHOT_TENS[-1][1])
assert digit_level('50 * 7 = 350\n7 * 7 = 49\n399 * 10 = 3990') and not digit_level('57 * 7 = 399')
# hinted traces: no hint words, real working
row = {'expression': '(84 - 29) * 6', 'answer': '330'}
assert trace_score(row, FEWSHOT_TENS[4][1], hinted=True) is not None
assert trace_score(row, 'The given answer is 330\n55 * 6 = 330\nFINAL: 330', hinted=True) is None
assert trace_score(row, '(84 - 29) * 6 = 330\nFINAL: 330', hinted=True) is None
assert trace_score(row, 'FINAL 330', hinted=False) is None
print('variant:', VARIANT, '| ideas', sorted(IDEAS))
print('All tests passed.')

# Script-written solutions (training only): every line is arithmetically true, every final
# value equals the training label, and the step reward behaves as specified.
import script_traces
from rewards import script_reward
for r in read_csv(DATA / 'train.csv'):
    L, v = script_traces.solve(r['expression'])
    assert v == int(r['answer']), r
    for line in L:
        parts = [p.strip() for p in line.split('=')]
        assert len({ev(p) for p in parts}) == 1, line
c = script_traces.completion('57 * 79 - 22')
if script_traces.FORMAT == 'compact':
    assert c == '57*7=399\n57*9=513\n3990+513=4503\n4503-22=4481\nFINAL: 4481', c
    assert script_traces.completion('33 * 50 - 83') == '33*5=165\n1650-83=1567\nFINAL: 1567'
    assert script_traces.completion('66 - 41') == '66-41=25\nFINAL: 25'
    # whitespace-insensitive step matching
    assert script_traces.step_credit('57 * 79 - 22', '57 * 7 = 399\n57*9=513\nFINAL: 4481') == 0.5
    assert script_reward([c, 'FINAL: 4481', c.replace('FINAL: 4481', 'FINAL: 4480'), 'x'],
                         [4481] * 4, ['57 * 79 - 22'] * 4) == [1.0, 0.72, 0.3, 0.0]
else:
    assert c.endswith('FINAL: 4481') and '4503 - 20 = 4483' in c, c
    assert script_reward([c, 'FINAL: 4481', c.replace('FINAL: 4481', 'FINAL: 4480'), 'x'],
                         [4481] * 4, ['57 * 79 - 22'] * 4) == [1.0, 0.72, 0.3, 0.0]
# the SFT / GRPO split is stratified, disjoint and covers every training question
_rows = read_csv(DATA / 'train.csv')
_a, _b = script_traces.split_ids(_rows, 0.667)
assert not (_a & _b) and len(_a | _b) == len(_rows) and len(_a) == 6 * 200, (len(_a), len(_b))
print('script trace checks ok')
