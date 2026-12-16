"""GRPO reward functions. starter/shaped only compare the parsed final answer with the
TRAINING label (RLVR); process (idea 3) also credits partial products that match training
labels (label bank, see traces.py). No value is ever computed by Python.

- starter: 1.0 correct / 0.1 valid-but-wrong / 0.0 invalid (unchanged from reward.py)
- shaped:  1.0 correct / 0.1 + 0.3 * (fraction of right-aligned digits that match) for a
           valid-but-wrong answer / 0.0 invalid. A wrong answer can never earn more than
           0.4, so the optimum is unchanged, but groups in which every sample is wrong
           (common on hard questions) no longer have zero reward variance, so they
           still produce a learning signal ("closer" answers are preferred).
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


def process_reward(completions, answer, expression=None, **kwargs):
    """Idea 3 (process-based reward, "Let's Verify Step by Step" style), per completion:
        0.04  valid FINAL line (parsable)
        0.80  correct final answer
        0.08  tens partial product of A * B - C matches the training label bank
        0.08  ones partial product matches the label bank
    A partial product the bank does not know is "unavailable" and its 0.08 moves to the
    final-answer term, so every question has the same maximum (1.0) and a correct answer
    with unverifiable working still gets 1.0. Templates without a two-digit x two-digit
    product get 0.04 + 0.96 * correct. Invalid output gets 0. The partial products must
    belong to the question's own factors (either one split; see traces.slot_credit), and
    their values come from training labels, never from Python arithmetic."""
    from traces import slot_credit
    exprs = expression if expression is not None else [''] * len(answer)
    out = []
    for t, a, e in zip(_texts(completions), answer, exprs):
        p, a = parse_answer(t), int(a)
        if p == INVALID:
            out.append(0.0)
            continue
        avail, earned = slot_credit(e, t)
        final_w = 0.80 + 0.08 * (2 - avail)
        out.append(round(0.04 + final_w * (p == a) + 0.08 * earned, 6))
    return out


def script_reward(completions, answer, expression=None, **kwargs):
    """Process reward against the script-written solution of the TRAINING question
    (instructor-approved), per completion:
        0.02  valid FINAL line (parsable)
        0.70  correct final answer
        0.28  x fraction of the script's step lines the completion contains
    Invalid output gets 0. Maximum 1.0 = right answer reached with exactly the script steps."""
    from script_traces import step_credit
    exprs = expression if expression is not None else [''] * len(answer)
    out = []
    for t, a, e in zip(_texts(completions), answer, exprs):
        p, a = parse_answer(t), int(a)
        if p == INVALID:
            out.append(0.0)
            continue
        out.append(round(0.02 + 0.70 * (p == a) + 0.28 * step_credit(e, t), 6))
    return out


def starter_reward(completions, answer, **kwargs):
    return arithmetic_reward(completions, answer, **kwargs)


REWARDS = {'starter': starter_reward, 'shaped': shaped_reward, 'process': process_reward,
           'script': script_reward}
