"""Script-written worked solutions for the TRAINING questions (instructor-approved:
"Is it OK to also use these script-written solutions in the GRPO reward?" -> "works";
"Can we use a short python program to generate the SFT data?" -> "okay, no test leakage").

Used for training only:
  * SFT targets: one worked solution per training question, kept only if its final value
    equals the training label (write_sft_data).
  * GRPO process reward: the steps of the script solution for the (training) question being
    rewarded are compared with the lines the model wrote (rewards.script_reward).
Never used at inference: predict.py only calls the model (common.messages + starter parser),
and write_sft_data refuses any file other than data/train.csv.

Format (chosen to fix the observed error types and fit the 128-token limit; the longest
solution, for A * B - C, is 110 tokens with the Qwen tokenizer):
  * every addition/subtraction of a two-digit number is split: tens first, then ones
        1836 - 66   ->   1836 - 60 = 1776 / 1776 - 6 = 1770
  * a two-digit x one-digit product is split into tens and ones
        43 * 7 = 40 * 7 + 3 * 7 / 40 * 7 = 280 / 3 * 7 = 21 / 280 + 20 = 300 / 300 + 1 = 301
  * A * B (two-digit x two-digit, only in A * B - C) uses the tens/ones of B with the shift
    written as its own line (A * t, then A * t0), then the sum, then the split subtraction:
        57 * 79 = 57 * 70 + 57 * 9 / 57 * 7 = 399 / 57 * 70 = 3990 / 57 * 9 = 513 /
        3990 + 513 = 4503 / 4503 - 20 = 4483 / 4483 - 2 = 4481 / FINAL: 4481
"""
import json
import re
from pathlib import Path


def _addsub(x, op, y, L):
    r = x + y if op == '+' else x - y
    t, o = (y // 10) * 10, y % 10
    if t and o:
        m = x + t if op == '+' else x - t
        L += [f'{x} {op} {t} = {m}', f'{m} {op} {o} = {r}']
    else:
        L.append(f'{x} {op} {y} = {r}')
    return r


def _mul21(a, b, L):
    """a: any non-negative int (< 100), b: one digit."""
    if a < 10:
        L.append(f'{a} * {b} = {a * b}')
        return a * b
    t, o = (a // 10) * 10, a % 10
    if o == 0:
        L.append(f'{a} * {b} = {a * b}')
        return a * b
    L += [f'{a} * {b} = {t} * {b} + {o} * {b}', f'{t} * {b} = {t * b}', f'{o} * {b} = {o * b}']
    return _addsub(t * b, '+', o * b, L)


def _mul22(a, b, L):
    t, o = b // 10, b % 10
    if o == 0:                                  # 33 * 50: no ones part
        L += [f'{a} * {t} = {a * t}', f'{a} * {b} = {a * b}']
        return a * b
    L += [f'{a} * {b} = {a} * {t * 10} + {a} * {o}', f'{a} * {t} = {a * t}',
          f'{a} * {t * 10} = {a * t * 10}', f'{a} * {o} = {a * o}',
          f'{a * t * 10} + {a * o} = {a * b}']
    return a * b


def solve(expression):
    """-> (lines without the FINAL line, final value). Raises on an unknown template."""
    n = [int(x) for x in re.findall(r'\d+', expression)]
    pat = re.sub(r'\d+', 'N', expression.strip())
    L = []
    if pat == 'N + N':
        r = _addsub(n[0], '+', n[1], L)
    elif pat == 'N - N':
        r = _addsub(n[0], '-', n[1], L)
    elif pat == 'N * N':
        r = _mul21(n[0], n[1], L) if n[1] < 10 else _mul21(n[1], n[0], L)
    elif pat == 'N + N * N':
        p = n[1] * n[2]
        L.append(f'{n[1]} * {n[2]} = {p}')
        r = _addsub(n[0], '+', p, L)
    elif pat == '(N - N) * N':
        d = _addsub(n[0], '-', n[1], L)
        r = _mul21(d, n[2], L) if d >= 0 else None
        if r is None:
            raise ValueError(expression)
    elif pat == 'N * N - N':
        r = _addsub(_mul22(n[0], n[1], L), '-', n[2], L)
    else:
        raise ValueError(f'unknown template: {expression}')
    return L, r


def completion(expression):
    L, r = solve(expression)
    return '\n'.join(L + [f'FINAL: {r}'])


def norm(line):
    return re.sub(r'\s+', '', line)


def step_credit(expression, text):
    """Fraction of the script's step lines that appear (whitespace-insensitive) in text."""
    try:
        steps = solve(expression)[0]
    except (ValueError, IndexError):
        return 0.0
    have = {norm(l) for l in text.splitlines()}
    return sum(norm(s) in have for s in steps) / len(steps) if steps else 0.0


def write_sft_data(train_csv, out):
    from common import read_csv
    if Path(train_csv).name != 'train.csv':
        raise SystemExit('script solutions are written for the TRAINING split only')
    rows, bad = read_csv(train_csv), []
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        for r in rows:
            L, v = solve(r['expression'])
            if v != int(r['answer']):           # keep only solutions that match the label
                bad.append(r['id'])
                continue
            f.write(json.dumps({'id': r['id'], 'expression': r['expression'],
                                'difficulty': r.get('difficulty'),
                                'completion': completion(r['expression'])}) + '\n')
    print(f'{len(rows) - len(bad)}/{len(rows)} script solutions match their training labels '
          f'(dropped: {bad})')
    return bad


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='data/train.csv')
    p.add_argument('--out', default='gen/script_sft.jsonl')
    p.add_argument('--check_tokens', action='store_true')
    a = p.parse_args()
    write_sft_data(a.train, a.out)
    if a.check_tokens:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')
        rows = [json.loads(l) for l in open(a.out)]
        lens = [len(tok(r['completion'] + '<|im_end|>', add_special_tokens=False)['input_ids'])
                for r in rows]
        print(f'completion tokens: max {max(lens)}, mean {sum(lens) / len(lens):.1f} (limit 128)')
        assert max(lens) <= 128
