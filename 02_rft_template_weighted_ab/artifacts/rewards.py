"""GRPO reward functions. They only compare the parsed final answer with the provided
TRAINING label (RLVR). No intermediate step is checked or computed.

- starter: 1.0 correct / 0.1 valid-but-wrong / 0.0 invalid (unchanged from reward.py)
- binary:  1.0 correct / 0.0 otherwise (pure verifiable reward)
- shaped:  1.0 correct / 0.1 + 0.3 * (fraction of right-aligned digits that match) for a
           valid-but-wrong answer / 0.0 invalid. A wrong answer can never earn more than
           0.4, so the optimum is unchanged, but groups in which every sample is wrong
           (common on hard questions) no longer have zero reward variance, so they
           still produce a learning signal ("closer" answers are preferred).
- shaped_len: shaped, but a CORRECT answer loses up to 0.2 for long working
           (> 250 characters, full penalty at 400). Prefers short traces, which are less
           likely to be cut off at the 128-token limit.
"""
from reward import INVALID, arithmetic_reward, parse_answer


def _texts(completions):
    return [c[0]['content'] if isinstance(c, list) else c for c in completions]


def digit_match(pred, gold):
    p, g = str(abs(pred)), str(abs(gold))
    if (pred < 0) != (gold < 0):
        return 0.0
    width = max(len(p), len(g))
    p, g = p.rjust(width, '#'), g.rjust(width, '#')
    return sum(a == b for a, b in zip(p, g)) / width


def shaped_reward(completions, answer, **kwargs):
    out = []
    for t, a in zip(_texts(completions), answer):
        p, a = parse_answer(t), int(a)
        if p == INVALID:
            out.append(0.0)
        elif p == a:
            out.append(1.0)
        else:
            out.append(0.1 + 0.3 * digit_match(p, a))
    return out


def starter_reward(completions, answer, **kwargs):
    return arithmetic_reward(completions, answer, **kwargs)


def binary_reward(completions, answer, **kwargs):
    return [float(parse_answer(t) == int(a)) for t, a in zip(_texts(completions), answer)]


def shaped_len_reward(completions, answer, **kwargs):
    out = []
    for t, r in zip(_texts(completions), shaped_reward(completions, answer)):
        if r == 1.0:
            r -= 0.2 * min(1.0, max(0, len(t.strip()) - 250) / 150)
        out.append(r)
    return out


REWARDS = {'starter': starter_reward, 'shaped': shaped_reward, 'binary': binary_reward,
           'shaped_len': shaped_len_reward}
