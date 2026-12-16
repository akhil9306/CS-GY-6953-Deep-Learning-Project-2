"""Shared pieces: base model loading, the FIXED prompt template, LoRA presets,
generation helpers and evaluation metrics.

Everything that touches inference (prompt, decoding settings, parser) lives here
so that SFT, GRPO, checkpoint selection and the final submission all use exactly
the same template. The answer parser is the unmodified starter `reward.parse_answer`.
"""
import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from reward import INVALID, parse_answer  # unmodified starter parser

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
CAP = 1_000_000            # trainable-parameter cap from the project spec
MAX_NEW_TOKENS = 128       # inference limit from the project spec
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'

# --------------------------------------------------------------------------------------
# Prompt (fixed template; never conditioned on id or difficulty)
# --------------------------------------------------------------------------------------
# Which ideas are switched on (variant.json; see traces.py). Read once at import.
VARIANT = json.loads((ROOT / 'variant.json').read_text()) if (ROOT / 'variant.json').exists() \
    else {'name': 'v1', 'ideas': []}
IDEAS = set(VARIANT.get('ideas', []))

# Chosen among a few wordings by zero-shot validation accuracy of the frozen base model
# (the original wording made the model answer in LaTeX/\boxed with no FINAL line at all).
TASK_TENS = ('Calculate {expr}. Use standard order of operations. First write the working in plain '
             'text (no LaTeX, no \\boxed), one operation per line, splitting any multiplication into '
             'tens and ones. Then write a last line that is exactly FINAL: followed by the integer '
             'answer, e.g. FINAL: 42')
# Idea 4: same prompt, but asks for digit-by-digit multiplication.
TASK_DIGITS = ('Calculate {expr}. Use standard order of operations. First write the working in '
               'plain text (no LaTeX, no \\boxed), one operation per line, doing every '
               'multiplication digit by digit: split each number into tens and ones, multiply '
               'every pair of parts, then add those products. Then write a last line that is '
               'exactly FINAL: followed by the integer answer, e.g. FINAL: 42')
TASK = TASK_DIGITS if 4 in IDEAS else TASK_TENS


def messages(expression):
    """The single prompt used for SFT, GRPO, validation and the Kaggle submission."""
    return [{'role': 'user', 'content': TASK.format(expr=expression)}]


# Few-shot demonstrations (as in v1). Used ONLY to bootstrap round-0 sampling from the
# frozen base model (zero-shot, the base solves ~1% of A * B - C samples; see README).
# They are NOT part of the inference prompt. The expressions are made up (checked in
# tests.py to be arithmetically correct and absent from train/validation/test).
FEWSHOT_TENS = [
    ('58 + 27', '58 + 27 = 85\nFINAL: 85'),
    ('93 - 46', '93 - 46 = 47\nFINAL: 47'),
    ('37 * 8', '37 * 8 = 30 * 8 + 7 * 8\n30 * 8 = 240\n7 * 8 = 56\n240 + 56 = 296\nFINAL: 296'),
    ('45 + 6 * 7', '6 * 7 = 42\n45 + 42 = 87\nFINAL: 87'),
    ('(84 - 29) * 6', '84 - 29 = 55\n55 * 6 = 50 * 6 + 5 * 6\n50 * 6 = 300\n5 * 6 = 30\n'
                      '300 + 30 = 330\nFINAL: 330'),
    ('47 * 36 - 58', '47 * 36 = 47 * 30 + 47 * 6\n47 * 30 = 1410\n47 * 6 = 282\n'
                     '1410 + 282 = 1692\n1692 - 58 = 1634\nFINAL: 1634'),
]
# Idea 4: the same made-up questions; a two-digit x two-digit product is built from four
# single-digit partial products (tens/ones of both factors), then added. Without a plan line
# this fits the 128-token limit even for 98 * 99 - 99 (111 tokens with the Qwen tokenizer;
# the layout with a plan line and "x 10" shifts needed 140).
FEWSHOT_DIGITS = FEWSHOT_TENS[:5] + [
    ('47 * 36 - 58', '40 * 30 = 1200\n7 * 30 = 210\n40 * 6 = 240\n7 * 6 = 42\n'
                     '1200 + 210 = 1410\n240 + 42 = 282\n1410 + 282 = 1692\n1692 - 58 = 1634\n'
                     'FINAL: 1634'),
]
FEWSHOT = FEWSHOT_DIGITS if 4 in IDEAS else FEWSHOT_TENS


def with_fewshot(msgs, demos=None):
    """Prepend the demonstrations (each with the ordinary prompt) to a generation prompt."""
    demo = []
    for e, c in demos or FEWSHOT:
        demo += [messages(e)[0], {'role': 'assistant', 'content': c}]
    return demo + msgs


def fewshot_messages(expression):
    return with_fewshot(messages(expression))


# --------------------------------------------------------------------------------------
# LoRA presets (Qwen2.5-0.5B: hidden 896, MLP 4864, k/v out 128, 24 layers)
# params per adapted matrix = r * (d_in + d_out)
# --------------------------------------------------------------------------------------
ATTN = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
MLP = ['gate_proj', 'up_proj', 'down_proj']
LORA_PRESETS = {
    # name: (target_modules, {module: rank})
    'starter_qv8': (['q_proj', 'v_proj'], {'q_proj': 8, 'v_proj': 8}),      # 540,672
    'attn4_mlp1':  (ATTN + MLP, {**{m: 4 for m in ATTN}, **{m: 1 for m in MLP}}),  # 955,392
    'all_r1':      (ATTN + MLP, {m: 1 for m in ATTN + MLP}),                 # 549,888
    'attn7':       (ATTN, {m: 7 for m in ATTN}),                             # 946,176
    'mlp2':        (MLP, {m: 2 for m in MLP}),                               # 829,440
}
DIMS = {'q_proj': (896, 896), 'k_proj': (896, 128), 'v_proj': (896, 128), 'o_proj': (896, 896),
        'gate_proj': (896, 4864), 'up_proj': (896, 4864), 'down_proj': (4864, 896)}


def expected_params(preset, layers=24):
    _, ranks = LORA_PRESETS[preset]
    return layers * sum(r * sum(DIMS[m]) for m, r in ranks.items())


def lora_config(preset, alpha_over_r=2.0):
    """alpha = 2r for every module (same alpha/r = 2 scaling as the starter)."""
    from peft import LoraConfig
    targets, ranks = LORA_PRESETS[preset]
    base_r = max(ranks.values())
    return LoraConfig(task_type='CAUSAL_LM', r=base_r, lora_alpha=alpha_over_r * base_r,
                      target_modules=targets,
                      rank_pattern={m: r for m, r in ranks.items() if r != base_r},
                      alpha_pattern={m: alpha_over_r * r for m, r in ranks.items() if r != base_r},
                      lora_dropout=0.0, bias='none')


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_lora(model):
    return sum(p.numel() for n, p in model.named_parameters() if 'lora_' in n)


def upcast_trainable(model):
    """FP32 adapter weights (stable optimizer updates; base stays bf16)."""
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()


# --------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------
def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('Select a GPU runtime (A100 or L4).')
    # T4 (compute capability 7.5) has no bf16 -> fp16. FORCE_FP16=1 reproduces the T4 path elsewhere.
    bf16 = torch.cuda.get_device_capability()[0] >= 8 and os.environ.get('FORCE_FP16') != '1'
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype,
                                                 attn_implementation='sdpa').to('cuda')
    # Qwen ships a *sampling* generation_config (temperature/top-p/top-k and a
    # repetition penalty). Reset to neutral values so that greedy decoding is plain
    # argmax and matches what GRPO sampled during training (TRL uses penalty 1.0).
    gc = model.generation_config
    gc.do_sample, gc.temperature, gc.top_p, gc.top_k = False, 1.0, 1.0, 50
    gc.repetition_penalty = 1.0
    gc.pad_token_id = tok.pad_token_id
    return model, tok, bf16


def load_with_adapter(adapter, trainable=False):
    from peft import PeftModel
    model, tok, bf16 = load_base()
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
    return model, tok, bf16


# --------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------
def render(tok, msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate(model, tok, prompt_msgs, batch=64, sample=False, n=1, temperature=1.0,
             top_p=1.0, max_new_tokens=MAX_NEW_TOKENS, progress=True):
    """Returns a list (len = len(prompt_msgs)) of lists of n completions."""
    import torch
    out = []
    step = max(1, batch // n)
    for i in range(0, len(prompt_msgs), step):
        chunk = prompt_msgs[i:i + step]
        inputs = tok([render(tok, m) for m in chunk], padding=True, add_special_tokens=False,
                     return_tensors='pt').to('cuda')
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, use_cache=True,
                  repetition_penalty=1.0)
        if sample:
            kw.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=0,
                      num_return_sequences=n)
        else:
            kw.update(do_sample=False)
        with torch.inference_mode():
            ids = model.generate(**inputs, **kw)
        texts = tok.batch_decode(ids[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        out += [texts[j * n:(j + 1) * n] for j in range(len(chunk))]
        if progress:
            print(f'  generated {min(i + step, len(prompt_msgs))}/{len(prompt_msgs)}', flush=True)
    return out


# --------------------------------------------------------------------------------------
# Data + metrics
# --------------------------------------------------------------------------------------
def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def pattern(expression):
    return re.sub(r'\d+', 'N', expression)


def accuracy_report(rows, preds):
    """rows: csv dicts with answer; preds: list of ints (aligned). Returns dict."""
    rep = {}
    groups = defaultdict(list)
    for r, p in zip(rows, preds):
        ok = int(r['answer']) == p
        groups['all'].append(ok)
        groups[r['difficulty']].append(ok)
        groups['pattern: ' + pattern(r['expression'])].append(ok)
    for k, v in groups.items():
        rep[k] = {'acc': sum(v) / len(v), 'n': len(v)}
    rep['invalid_format'] = sum(p == INVALID for p in preds)
    return rep


def print_report(rep, title=''):
    if title:
        print(f'===== {title} =====')
    for k in ['all', 'easy', 'medium', 'hard']:
        if k in rep:
            print(f'{k:>8}: {rep[k]["acc"]:.2%} (n={rep[k]["n"]})')
    for k in sorted(x for x in rep if x.startswith('pattern')):
        print(f'   {k:<28} {rep[k]["acc"]:.2%} (n={rep[k]["n"]})')
    print(f'invalid/missing FINAL: {rep["invalid_format"]}')


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))
