"""Training-time trace tools for the ideas switched on in variant.json.

Nothing here is used at inference (predict.py only uses common.messages + the starter parser).

Idea 1  answer-conditioned generation (STaR "rationalization"): for questions where plain
        sampling produced too few correct traces, the model is shown the TRAINING label as a
        hint and asked to derive it. The hint is removed again: the kept trace is paired with
        the ordinary question-only prompt for SFT.
Idea 2  bidirectional decomposition + label-bank verification: A * B - C questions also get
        extra samples with an explicit plan that splits the FIRST factor, and every
        product the model writes is checked against the LABEL BANK, i.e. the answers of the
        "N * N" training rows (two-digit x one-digit products, both operand orders).
        No product is computed by Python: a value is "verified" only if a training label
        says so. Traces that contradict a label are dropped; verified traces are preferred.
Idea 3  process reward for GRPO (see rewards.process_reward), built on the same label bank.
Idea 4  digit-level multiplication format: every product is built from single-digit
        products (40 * 30, 7 * 30, 40 * 6, 7 * 6) and additions (preferred in selection,
        asked for by the inference prompt and shown in the round-0 demonstrations).

Checks use only string operations and dictionary lookups of training labels.
"""
import re
from functools import lru_cache

from common import (DATA, FEWSHOT_DIGITS, FEWSHOT_TENS, IDEAS, messages, read_csv,
                    with_fewshot)

PROD = re.compile(r'^\s*(\d+)\s*\*\s*(\d+)\s*$')
ABC = re.compile(r'^\s*(\d+) \* (\d+) - (\d+)\s*$')
HINT_WORDS = re.compile(r'verified|given|hint|provided|the answer is|expected', re.I)


@lru_cache(maxsize=1)
def label_bank():
    """{(x, y): label} from the 'N * N' TRAINING rows only (both operand orders)."""
    bank = {}
    for r in read_csv(DATA / 'train.csv'):
        m = PROD.match(r['expression'])
        if m:
            x, y = int(m.group(1)), int(m.group(2))
            bank[(x, y)] = bank[(y, x)] = int(r['answer'])
    return bank


def split_digits(n):
    """57 -> ('5', '7') as strings: tens digit and ones digit (no arithmetic)."""
    s = str(n)
    return (s[:-1] or '0'), s[-1]


def lines_with_values(text):
    """[(lhs, rhs_number_string)] for every 'lhs = <integer>' line."""
    out = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split('=')]
        if len(parts) >= 2 and re.fullmatch(r'-?\d+', parts[-1]):
            out.append((parts[0], parts[-1]))
    return out


def product_check(text):
    """Product lines 'x * y = z' whose value a training label fixes.
    Also 'x * t0 = z' (t0 a multiple of ten): checked as label(x, t) followed by '0'.
    Returns (verified, contradicted)."""
    bank = label_bank()
    ver = con = 0
    for lhs, rhs in lines_with_values(text):
        m = PROD.match(lhs)
        if not m:
            continue
        x, y = m.group(1), m.group(2)
        exp = None
        if (int(x), int(y)) in bank:
            exp = str(bank[(int(x), int(y))])
        elif len(y) >= 2 and y.endswith('0') and (int(x), int(y[:-1])) in bank:
            exp = str(bank[(int(x), int(y[:-1]))]) + '0'
        elif len(x) >= 2 and x.endswith('0') and (int(y), int(x[:-1])) in bank:
            exp = str(bank[(int(y), int(x[:-1]))]) + '0'
        if exp is not None:
            if rhs == exp:
                ver += 1
            else:
                con += 1
    return ver, con


def abc_slots(expression):
    """For 'A * B - C': the partial products of both decompositions that the label bank
    knows. Returns [(order, tens_string_or_None, ones_string_or_None)], order 'B' means
    B is split into tens + ones (A * t0 + A * o), order 'A' splits A."""
    m = ABC.match(expression)
    if not m:
        return []
    bank = label_bank()
    a, b = int(m.group(1)), int(m.group(2))
    out = []
    for order, x, y in (('B', a, b), ('A', b, a)):
        t, o = split_digits(y)
        tens = str(bank[(x, int(t))]) + '0' if t != '0' and (x, int(t)) in bank else None
        ones = str(bank[(x, int(o))]) if o != '0' and (x, int(o)) in bank else None
        out.append((order, tens, ones))
    return out


def slot_credit(expression, text):
    """(available, earned) partial-product slots for an A * B - C trace. A slot is earned
    when the label-bank value appears as the result of some line (format-agnostic, so it
    works for the tens/ones format and the digit-level format, in either order)."""
    slots = abc_slots(expression)
    if not slots:
        return 0, 0
    values = {rhs for _, rhs in lines_with_values(text)}
    best = None
    for _, tens, ones in slots:
        avail = [v for v in (tens, ones) if v]
        earned = sum(v in values for v in avail)
        key = (earned, len(avail))
        if best is None or key > best:
            best = key
    return best[1], best[0]


def nonzero_digits(s):
    return sum(ch != '0' for ch in s)


def digit_level(text):
    """Idea 4 format: every computed product has single-digit factors up to trailing zeros
    (50 * 7, 7 * 9, 300 * 4) or is a shift by a power of ten (399 * 10)."""
    found = False
    for lhs, _ in lines_with_values(text):
        m = PROD.match(lhs)
        if not m:
            continue
        found = True
        x, y = m.group(1), m.group(2)
        shift = re.fullmatch(r'10+', x) or re.fullmatch(r'10+', y)
        if not shift and (nonzero_digits(x) > 1 or nonzero_digits(y) > 1):
            return False
    return found


def needs_products(expression):
    """Does the question contain a product with a multi-digit factor?"""
    nums = re.findall(r'\d+', expression)
    return '*' in expression and any(len(n) > 1 for n in nums)


def trace_score(row, text, hinted):
    """None = reject; otherwise a sort key (higher is better) for trace selection."""
    if 'FINAL:' not in text:                          # exact format for SFT targets
        return None
    ver, con = product_check(text)
    avail, earned = slot_credit(row['expression'], text)
    if hinted:
        # Guard against working fabricated to reach the given answer: no hint words, real
        # intermediate lines, no product that contradicts a label, and for A * B - C at
        # least one label-bank partial product when the bank knows one.
        steps = len(lines_with_values(text))
        if (HINT_WORDS.search(text) or con or steps < (2 if needs_products(row['expression']) else 1)
                or (avail and not earned)):
            return None
    # Idea 4 is a strong PREFERENCE, not a filter: the frozen base rarely writes A * B - C
    # digit by digit (probe: 0/96), so a hard filter would leave hard questions without
    # traces. Digit-level traces win whenever they exist; their share grows over rounds.
    digits = int(digit_level(text)) if 4 in IDEAS and needs_products(row['expression']) else 0
    if 2 in IDEAS:
        if con:
            return None
        return (digits, ver + earned, -len(text))
    return (digits, 0, 0)


# --------------------------------------------------------------------------------------
# Training-only generation prompts (never used for SFT inputs, GRPO or inference)
# --------------------------------------------------------------------------------------
SPLIT_TENS = 'splitting any multiplication into tens and ones'
SPLIT_DIGITS = ('doing every multiplication digit by digit: split each number into tens and '
                'ones, multiply every pair of parts, then add those products')


def plan_line(expression, order):
    """Opening line that fixes which factor of A * B - C is split (string operations only)."""
    m = ABC.match(expression)
    if not m or order is None:
        return ''
    a, b = m.group(1), m.group(2)
    x, y = (a, b) if order == 'B' else (b, a)
    t, o = split_digits(y)
    if t == '0' or o == '0':
        return ''
    return f' Begin with the line: {a} * {b} = {x} * {t}0 + {x} * {o}'


def gen_prompt(row, answer=None, order=None):
    """Chat messages for SAMPLING training traces.
    answer: training label shown as a hint (idea 1); order: 'A'/'B' plan (idea 2)."""
    split = SPLIT_DIGITS if 4 in IDEAS else SPLIT_TENS
    text = f"Calculate {row['expression']}. Use standard order of operations."
    if answer is not None:
        text += (f' The verified answer is {answer}. Derive it independently, showing every '
                 'intermediate result, and do not mention that the answer was given.')
    text += (f' First write the working in plain text (no LaTeX, no \\boxed), one operation per '
             f'line, {split}.{plan_line(row["expression"], order)}'
             ' Then write a last line that is exactly FINAL: followed by the integer answer, '
             'e.g. FINAL: 42')
    return [{'role': 'user', 'content': text}]


def _demo(msgs, fewshot, demos=None):
    return with_fewshot(msgs, demos) if fewshot else msgs


def _split_demos(msgs, n, fewshot):
    """Idea 4 in round 0: half the samples with the digit-level demos, half with the v1
    demos. The frozen base almost never writes A * B - C digit by digit and gets far fewer
    of them right with the digit demos (probe: 17/118 vs 55/96 correct), so the v1 demos
    keep the hard template supplied; digit-level traces still win in selection."""
    if not (fewshot and 4 in IDEAS):
        return [(_demo(msgs, fewshot), n)]
    h = n // 2
    return [(_demo(msgs, True, FEWSHOT_DIGITS), n - h), (_demo(msgs, True, FEWSHOT_TENS), h)]


def sampling_plan(row, n, fewshot=False):
    """[(prompt_messages, k)] for plain (unhinted) sampling of n traces of one question.
    Idea 2: A * B - C questions get n // 4 EXTRA samples whose plan splits the FIRST factor
    (the plain prompt nearly always splits the second one). A forced plan alone is much
    worse than the plain prompt (probe on 12 training questions: 18/96 vs 55/96 correct),
    so it is only added, never substituted."""
    plan = _split_demos(messages(row['expression']), n, fewshot)
    if 2 in IDEAS and ABC.match(row['expression']) and plan_line(row['expression'], 'A'):
        plan.append((_demo(gen_prompt(row, order='A'), fewshot), max(1, n // 4)))
    return plan


def hint_plan(row, n, fewshot=False):
    """[(prompt_messages, k)] for answer-conditioned sampling (idea 1)."""
    return _split_demos(gen_prompt(row, int(row['answer'])), n, fewshot)
