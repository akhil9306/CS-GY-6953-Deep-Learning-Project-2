"""Script-trace variant (format and SFT/GRPO split from variant.json). Runs on Kaggle 2 x T4 (both GPUs used) or one GPU (e.g. Colab A100):

  script solutions for the 1800 TRAINING questions (verified against the labels)
  -> SFT (fresh LoRA, attn4_mlp1)              -> eval on validation + fallback test submission
  -> pass-rate stats on train (8 samples)      -> GRPO with the script step reward
  -> checkpoint selection on validation        -> final validation + submission.csv

Every step is its own process (log in logs/<step>.log) and is SKIPPED if its output exists,
so re-running after a Colab disconnect resumes where it stopped.

    python run_script.py            # real run
    python run_script.py --smoke    # tiny end-to-end test
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
V1 = {'final_val': 298, 'sft_val': 292, 'n': 300}     # submitted v1 main run (validation)
LONG = {'final_val': 297, 'sft_val': 294}            # previous script run (long format)
T0 = time.time()
FAILED = []
GPUS = [0]


def say(msg):
    print(f'[{(time.time() - T0) / 60:6.1f} min] {msg}', flush=True)


def step(name, args, done=None, tail=0, gpu=0):
    if done and (ROOT / done).exists():
        say(f'SKIP {name} (already done)')
        return True
    env = dict(os.environ, TOKENIZERS_PARALLELISM='false', PYTHONIOENCODING='utf-8',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', USE_TF='0', USE_FLAX='0',
               CUDA_VISIBLE_DEVICES=str(GPUS[gpu % len(GPUS)]))
    log = ROOT / 'logs' / f'{name}.log'
    say(f'START {name} on GPU {GPUS[gpu % len(GPUS)]}  (logs/{log.name})')
    start = time.time()
    with open(log, 'w', encoding='utf-8') as f:
        f.write('$ python ' + ' '.join(map(str, args)) + '\n')
        f.flush()
        rc = subprocess.run([PY, '-u', *map(str, args)], cwd=ROOT, env=env, stdout=f,
                            stderr=subprocess.STDOUT).returncode
    lines = log.read_text(encoding='utf-8', errors='replace').splitlines()
    if rc != 0:
        FAILED.append(name)
        print(f'FAILED {name}. Last lines:\n' + '\n'.join('      | ' + l for l in lines[-25:]),
              flush=True)
        return False
    say(f'DONE {name} in {(time.time() - start) / 60:.1f} min')
    if tail:
        keep = [l for l in lines if '%|' not in l and not l.lstrip().startswith('{')][-tail:]
        print('\n'.join('      | ' + l for l in keep), flush=True)
    return True


def parallel(jobs):
    """jobs: [dict(name=, args=, done=, tail=)] -> one per GPU at the same time."""
    res = [False] * len(jobs)

    def go(i, j):
        res[i] = step(**j, gpu=i)
    ts = [threading.Thread(target=go, args=(i, j)) for i, j in enumerate(jobs)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return all(res)


def gpu_info():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.total', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True).stdout.strip().splitlines()
        rows = [[int(x) for x in l.split(',')] for l in out if l.strip()]
        return [r[0] for r in rows] or [0], min(r[1] for r in rows) / 1024
    except (FileNotFoundError, ValueError):
        return [0], 16.0


def main(a):
    global GPUS
    (ROOT / 'logs').mkdir(exist_ok=True)
    GPUS, mem = gpu_info()
    if a.gpus:
        GPUS = [int(g) for g in a.gpus.split(',')]
    n = len(GPUS)
    # Same experiment on every GPU type; only the per-pass sizes change with memory.
    # GRPO always uses 8 prompts x 8 generations = 64 completions per optimizer step.
    if a.smoke:
        pb, rb, mb, gb, ga = 32, 32, 8, 8, 2
    elif mem >= 35:                       # A100 40/80 GB
        pb, rb, mb, gb, ga = 128, 512, 32, 16, 4
    else:                                 # T4 16 GB (Kaggle 2 x T4)
        pb, rb, mb, gb, ga = 64, 224, 8, 8, 8
    lim = ['--limit', 30] if a.smoke else []
    tlim = ['--limit', 10] if a.smoke else []
    say(f'script variant; GPUs {GPUS} ({mem:.0f} GiB each); smoke={a.smoke}; '
        f'batches predict {pb} / sample {rb} / sft micro {mb} / grpo {gb} x accum {ga}')
    ok = (step('tests', ['tests.py'], tail=2)
          and step('script_data', ['script_traces.py', '--out', 'gen/script_sft.jsonl', '--check_tokens',
                                   '--grpo_out', 'gen/grpo_train.csv'],
                   'gen/grpo_train.csv', tail=3)
          and step('sft', ['sft.py', '--data', 'gen/script_sft.jsonl', '--output', 'runs/sft',
                           '--epochs', 1 if a.smoke else a.sft_epochs, '--lr', a.sft_lr,
                           '--micro_batch', mb], 'runs/sft/stats.json', tail=3))
    if not ok:
        return finish()
    # pass-rate stats on the training questions (for GRPO question weighting), split over GPUs
    stats = 'gen/rft_r2.stats.json'
    ok = (ROOT / stats).exists() or (
        parallel([dict(name=f'pass_stats_part{k}', args=[
            'rft.py', '--adapter', 'runs/sft/adapter', '--plain', '--samples', 4 if a.smoke else 8,
            '--keep', 0, '--hint_samples', 0, '--out', 'gen/rft_r2.jsonl', '--seed', 2, '--batch', rb,
            '--data', 'gen/grpo_train.csv',
            '--shard', k, '--num_shards', n, *(['--limit', 24] if a.smoke else [])],
            done=f'gen/rft_r2.jsonl.part{k}.stats.json') for k in range(n)])
        and step('pass_stats_merge', ['rft.py', '--merge', '--num_shards', n, '--out', 'gen/rft_r2.jsonl'],
                 stats, tail=4))
    if not ok:
        return finish()
    # GRPO on the first GPU; the last GPU meanwhile evaluates the SFT-only model
    def sft_evals():
        step('eval_sft', ['predict.py', '--adapter', 'runs/sft/adapter', '--data', 'data/validation.csv',
                          '--output', 'results/sft_val.csv', '--batch', pb, *lim],
             'results/sft_val.metrics.json', tail=12, gpu=n - 1)
        step('submission_sft', ['predict.py', '--adapter', 'runs/sft/adapter', '--data', 'data/test.csv',
                                '--output', 'submission_sft.csv', '--batch', pb, *tlim],
             'submission_sft.csv', gpu=n - 1)
    ev = threading.Thread(target=sft_evals)
    ev.start()
    if n == 1:
        ev.join()
    ok = step('grpo', ['grpo.py', '--output', 'runs/grpo', '--init_adapter', 'runs/sft/adapter',
                       '--data', 'gen/grpo_train.csv',
                       '--pass_stats', stats, '--reward', 'script',
                       '--steps', 4 if a.smoke else a.grpo_steps, '--lr', a.grpo_lr,
                       '--num_generations', 8, '--temperature', 1.0, '--beta', 0.0,
                       '--per_device_batch', gb, '--grad_accum', ga,
                       '--save_steps', 2 if a.smoke else 50], 'runs/grpo/stats.json', tail=6)
    ev.join()
    ok = ok and (
        (ROOT / 'runs/grpo/checkpoint_eval.json').exists()
        or (parallel([dict(name=f'select_ckpt_part{k}', args=[
                'eval_checkpoints.py', '--run', 'runs/grpo', '--batch', pb, '--shard', k, '--num_shards', n, *lim],
                done=f'runs/grpo/checkpoint_eval.part{k}.json') for k in range(n)]) if n > 1 else True)
        and step('select_ckpt', ['eval_checkpoints.py', '--run', 'runs/grpo', '--batch', pb, *lim,
                                 *(['--merge', '--num_shards', n] if n > 1 else [])],
                 'runs/grpo/checkpoint_eval.json', tail=14))
    if ok:
        final = [dict(name='eval_final', args=['predict.py', '--adapter', 'runs/grpo/best_adapter', '--data',
                                               'data/validation.csv', '--output', 'results/final_val.csv',
                                               '--batch', pb, *lim], done='results/final_val.metrics.json', tail=12),
                 dict(name='submission', args=['predict.py', '--adapter', 'runs/grpo/best_adapter', '--data',
                                               'data/test.csv', '--output', 'submission.csv', '--batch', pb, *tlim])]
        if n > 1:
            parallel(final)
        else:
            [step(**j) for j in final]
    finish()


def finish():
    def load(p):
        p = ROOT / p
        return json.loads(p.read_text()) if p.exists() else None
    pats = ['pattern: N * N - N', 'pattern: (N - N) * N', 'pattern: N + N * N', 'pattern: N * N',
            'pattern: N - N', 'pattern: N + N']
    var = json.loads((ROOT / 'variant.json').read_text())
    L = [f"# Script-trace variant '{var['name']}' (format {var.get('format', 'long')}, "
         f"SFT share of train {var.get('sft_fraction', 1.0)}): SFT on script-written training solutions "
         f"+ GRPO step reward", '',
         f"Previous long-format script run: SFT {LONG['sft_val']}/300, SFT + GRPO {LONG['final_val']}/300.", '',
         '| Model | Correct | All | ' + ' | '.join(p.replace('pattern: ', '') for p in pats) + ' | v1 |',
         '|---' * (len(pats) + 4) + '|']
    best = None
    for label, p, ref, sub in [('SFT only', 'results/sft_val.metrics.json', V1['sft_val'], 'submission_sft.csv'),
                               ('SFT + GRPO (best ckpt)', 'results/final_val.metrics.json', V1['final_val'],
                                'submission.csv')]:
        m = load(p)
        if m:
            n = m['all']['n']
            L.append(f"| {label} | {round(m['all']['acc'] * n)}/{n} | {m['all']['acc']:.2%} | "
                     + ' | '.join(f"{m[k]['acc']:.0%}" if k in m else '-' for k in pats) + f" | {ref}/{V1['n']} |")
            if best is None or m['all']['acc'] > best[0]:
                best = (m['all']['acc'], label, sub)
    ce = load('runs/grpo/checkpoint_eval.json')
    if ce:
        L += ['', 'GRPO checkpoints (validation): ' + ' '.join(
            f"{Path(r['checkpoint']).name.replace('checkpoint-', 's')}: {r['all']:.2%}" for r in ce['results']),
              f"Best: {ce['best']['checkpoint']}"]
    if best:
        ref = V1['final_val'] / V1['n']
        L += ['', f'Best model on validation: {best[1]} ({best[0]:.2%}) -> file {best[2]}',
              f"Decision: {'BETTER than' if best[0] > ref else 'NOT better than'} v1 on validation "
              f"({best[0]:.2%} vs {ref:.2%}). Submit {best[2]} only if it is better."]
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results/variant_summary.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L), flush=True)
    say(f'ALL DONE. Failed steps: {FAILED or "none"}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--sft_epochs', type=int, default=2)
    p.add_argument('--sft_lr', type=float, default=2e-4)
    p.add_argument('--grpo_steps', type=int, default=500)
    p.add_argument('--grpo_lr', type=float, default=3e-5)
    p.add_argument('--gpus', default='', help='e.g. "0,1"; default: all visible GPUs')
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    os.chdir(ROOT)
    main(a)
