"""Full pipeline for one VARIANT (variant.json: which of ideas 1-4 are on) on Kaggle 2 x T4.

Same recipe as v1 (rft r0 -> SFT r0 -> rft r1 -> final SFT -> pass-rate stats -> GRPO ->
checkpoint selection -> validation + test predictions), with the ideas switched on in
variant.json (see traces.py and rewards.py). v1's baselines and ablations are not rerun
(their results are already in the v1 report); instead BOTH GPUs work on the critical path:
sampling and checkpoint selection are split in two halves, one per GPU.

Every step is its own process with its log in logs/<step>.log and is SKIPPED if its output
exists. A global deadline time-boxes GRPO (Kaggle sessions are capped at 12 h).

    python run_t4x2.py            # real run
    python run_t4x2.py --smoke    # tiny end-to-end test (minutes)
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
V1_REFERENCE = {'final_val': 298, 'sft_val': 292, 'n': 300}   # v1 main run (validation)


class Pipeline:
    def __init__(self, a, gpus):
        self.a, self.gpus = a, gpus
        self.t0 = time.time()
        self.deadline = self.t0 + a.hours * 3600
        (ROOT / 'logs').mkdir(exist_ok=True)
        self.failed = []
        self.lock = threading.Lock()
        self.variant = json.loads((ROOT / 'variant.json').read_text())
        self.ideas = set(self.variant['ideas'])

    def say(self, msg):
        with self.lock:
            print(f'[{(time.time() - self.t0) / 60:6.1f} min] {msg}', flush=True)

    def left(self):
        return (self.deadline - time.time()) / 60

    def step(self, gpu, name, args, done=None, show_tail=0):
        if done and (ROOT / done).exists():
            self.say(f'SKIP {name} (already done)')
            return True
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM='false',
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PYTHONIOENCODING='utf-8')
        log = ROOT / 'logs' / f'{name}.log'
        self.say(f'START {name} on GPU {gpu}  (logs/{log.name})')
        start = time.time()
        with open(log, 'w', encoding='utf-8') as f:
            f.write('$ python ' + ' '.join(map(str, args)) + '\n')
            f.flush()
            rc = subprocess.run([PY, '-u', *map(str, args)], cwd=ROOT, env=env,
                                stdout=f, stderr=subprocess.STDOUT).returncode
        lines = log.read_text(encoding='utf-8', errors='replace').splitlines()
        if rc != 0:
            with self.lock:
                self.failed.append(name)
                print(f'FAILED {name} after {(time.time() - start) / 60:.1f} min. Last lines:\n'
                      + '\n'.join('      | ' + l for l in lines[-25:]), flush=True)
            return False
        self.say(f'DONE {name} in {(time.time() - start) / 60:.1f} min')
        if show_tail:
            keep = [l for l in lines if not l.lstrip().startswith(('generated', '{'))
                    and '%|' not in l][-show_tail:]
            with self.lock:
                print('\n'.join('      | ' + l for l in keep), flush=True)
        return True

    def parallel(self, jobs):
        """jobs: [(name, args, done)] -> run one per GPU at the same time. True if all ok."""
        res = [False] * len(jobs)

        def go(i, gpu, job):
            res[i] = self.step(gpu, *job)
        ts = []
        for i, job in enumerate(jobs):
            ts.append(threading.Thread(target=go, args=(i, self.gpus[i % len(self.gpus)], job)))
            ts[-1].start()
            if len(ts) == len(self.gpus):          # more jobs than GPUs: wait for a batch
                [t.join() for t in ts]
                ts = []
        [t.join() for t in ts]
        return all(res)

    def sample(self, name, out, extra, seed, show=8):
        """rft.py split over all GPUs, then merged into <out> (+ .stats.json/.summary.json)."""
        a, n = self.a, len(self.gpus)
        lim = ['--limit', 24] if a.smoke else []
        stats = out.replace('.jsonl', '.stats.json')
        if (ROOT / stats).exists():
            self.say(f'SKIP {name} (already done)')
            return True
        ok = self.parallel([(f'{name}_part{k}', ['rft.py', *extra, '--batch', a.rft_batch, '--out', out,
                                                  '--seed', seed, '--shard', k, '--num_shards', n, *lim],
                             f'{out}.part{k}.stats.json') for k in range(n)])
        return ok and self.step(self.gpus[0], f'{name}_merge', ['rft.py', '--merge', '--num_shards', n,
                                                                 '--out', out], stats, show_tail=show)

    def run(self):
        a, g0 = self.a, self.gpus[0]
        g1 = self.gpus[-1]
        vlim = ['--limit', 30] if a.smoke else []
        ep = ['--epochs', 1] if a.smoke else []
        s0, s1 = (4, 4) if a.smoke else (16, 8)
        self.say(f'Variant {self.variant}; GPUs {self.gpus}; deadline in {a.hours:.1f} h; smoke={a.smoke}')
        self.step(g0, 'tests', ['tests.py'], show_tail=3)
        self.step(g0, 'download_model', ['-c', 'from transformers import AutoModelForCausalLM as M, '
                  'AutoTokenizer as T; n="Qwen/Qwen2.5-0.5B-Instruct"; T.from_pretrained(n); '
                  'M.from_pretrained(n); print("model cached")'])
        hint = [] if 1 in self.ideas else ['--hint_samples', 0]
        ok = (self.sample('rft_r0', 'gen/rft_r0.jsonl', ['--samples', s0, *hint], 0)
              and self.step(g0, 'sft_r0', ['sft.py', '--data', 'gen/rft_r0.jsonl', '--output', 'runs/sft_r0', *ep],
                            'runs/sft_r0/stats.json')
              and self.sample('rft_r1', 'gen/rft_r1.jsonl', ['--adapter', 'runs/sft_r0/adapter',
                                                              '--samples', s1, *hint], 1)
              and self.step(g0, 'sft', ['sft.py', '--data', 'gen/rft_r0.jsonl', 'gen/rft_r1.jsonl',
                                        '--output', 'runs/sft', *ep], 'runs/sft/stats.json')
              and self.sample('rft_r2_stats', 'gen/rft_r2.jsonl', ['--adapter', 'runs/sft/adapter', '--plain',
                                                                   '--samples', s1, '--keep', 0,
                                                                   '--hint_samples', 0], 2, show=4))
        if not ok:
            self.say('SFT stage failed: GRPO cannot start.')
            return self.finish()
        # GRPO on GPU 0 while GPU 1 evaluates the SFT-only model
        reward = 'process' if 3 in self.ideas else 'shaped'
        budget = max(5, self.left() - a.reserve_min)
        steps = 4 if a.smoke else a.grpo_steps
        ev = threading.Thread(target=self.step, args=(g1, 'eval_sft', [
            'predict.py', '--adapter', 'runs/sft/adapter', '--data', 'data/validation.csv',
            '--output', 'results/sft_val.csv', *vlim], 'results/sft_val.metrics.json', 14))
        ev.start()
        ok = self.step(g0, 'grpo_main', [
            'grpo.py', '--output', 'runs/grpo', '--init_adapter', 'runs/sft/adapter',
            '--pass_stats', 'gen/rft_r2.stats.json', '--reward', reward, '--steps', steps,
            '--lr', a.lr, '--num_generations', 8, '--temperature', 1.0, '--beta', 0.0,
            '--per_device_batch', 4 if a.smoke else 8, '--grad_accum', 2 if a.smoke else 8,
            '--save_steps', 2 if a.smoke else 50, '--time_budget_min', f'{budget:.0f}'],
            'runs/grpo/stats.json')
        ev.join()
        n = len(self.gpus)
        ok = ok and (self.parallel([(f'select_ckpt_part{k}', ['eval_checkpoints.py', '--run', 'runs/grpo',
                                                              '--shard', k, '--num_shards', n, *vlim],
                                     f'runs/grpo/checkpoint_eval.part{k}.json') for k in range(n)])
                     and self.step(g0, 'select_ckpt', ['eval_checkpoints.py', '--run', 'runs/grpo', '--merge',
                                                       '--num_shards', n], 'runs/grpo/checkpoint_eval.json',
                                   show_tail=14))
        if ok:
            self.parallel([
                ('eval_final', ['predict.py', '--adapter', 'runs/grpo/best_adapter', '--data',
                                'data/validation.csv', '--output', 'results/final_val.csv', *vlim],
                 'results/final_val.metrics.json'),
                ('submission', ['predict.py', '--adapter', 'runs/grpo/best_adapter', '--data', 'data/test.csv',
                                '--output', 'submission.csv', *(['--limit', 10] if a.smoke else [])],
                 None)])
        return self.finish()

    def finish(self):
        write_summary(self.variant)
        self.say(f'ALL DONE in {(time.time() - self.t0) / 60:.1f} min. Failed steps: {self.failed or "none"}')


def write_summary(variant):
    """results/variant_summary.md: what the ideas did to the data, SFT and final accuracy."""
    def load(p):
        p = ROOT / p
        return json.loads(p.read_text()) if p.exists() else None
    L = [f"# Variant {variant['name']}: ideas {sorted(variant['ideas'])}", '']
    L += ['## Training traces (per sampling round)', '',
          '| Round | Kept | From plain | From answer hint | Label-verified | Digit-level | Weak questions | Rescued by hint |',
          '|---|---|---|---|---|---|---|---|']
    for r in ['rft_r0', 'rft_r1']:
        s = load(f'gen/{r}.summary.json')
        if s:
            kept = s.get('kept_plain', 0) + s.get('kept_hint', 0)
            L.append(f"| {r} | {kept} | {s.get('kept_plain', 0)} | {s.get('kept_hint', 0)} | "
                     f"{s.get('kept_verified', 0)} | {s.get('kept_digit_level', 0)} | "
                     f"{s.get('weak_questions', 0)} | {s.get('weak_rescued', 0)} |")
    L += ['', '## Validation accuracy (300 questions; v1 = the submitted main run)', '',
          '| Model | Correct | All | A*B-C | (N-N)*N | N+N*N | N*N | v1 |', '|---|---|---|---|---|---|---|---|']
    pats = ['pattern: N * N - N', 'pattern: (N - N) * N', 'pattern: N + N * N', 'pattern: N * N']
    for label, p, ref in [('SFT only', 'results/sft_val.metrics.json', V1_REFERENCE['sft_val']),
                          ('SFT + GRPO (best ckpt)', 'results/final_val.metrics.json', V1_REFERENCE['final_val'])]:
        m = load(p)
        if m:
            n = m['all']['n']
            L.append(f"| {label} | {round(m['all']['acc'] * n)}/{n} | {m['all']['acc']:.2%} | "
                     + ' | '.join(f"{m[k]['acc']:.0%}" if k in m else '-' for k in pats)
                     + f" | {ref}/{V1_REFERENCE['n']} |")
    ce = load('runs/grpo/checkpoint_eval.json')
    if ce:
        L += ['', '## GRPO checkpoints (validation, all)', '',
              ' '.join(f"{Path(r['checkpoint']).name.replace('checkpoint-', 's')}: {r['all']:.2%}"
                       for r in ce['results']), '', f"Best: {ce['best']['checkpoint']}"]
    m = load('results/final_val.metrics.json')
    if m:
        n = m['all']['n']
        got, ref = m['all']['acc'], V1_REFERENCE['final_val'] / V1_REFERENCE['n']
        L += ['', f"Decision: {'BETTER than' if got > ref else 'NOT better than'} v1 on validation "
                  f"({got:.2%} vs {ref:.2%}). Submit this variant only if it is better."]
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results/variant_summary.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L), flush=True)


def detect_gpus():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
                             capture_output=True, text=True).stdout.split()
        return [int(x) for x in out] or [0]
    except FileNotFoundError:
        return [0]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--hours', type=float, default=11.0, help='hard wall-clock budget (Kaggle cap: 12 h)')
    p.add_argument('--reserve_min', type=float, default=40, help='minutes kept for ckpt selection + predictions')
    p.add_argument('--grpo_steps', type=int, default=500)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--rft_batch', type=int, default=0, help='sequences per generate() call (0 = auto)')
    p.add_argument('--gpus', default='', help='e.g. "0,1"; default: all visible GPUs')
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    if not a.rft_batch:          # idea 4 has longer demos/completions: smaller batches on 16 GB
        a.rft_batch = 176 if 4 in json.loads((ROOT / 'variant.json').read_text())["ideas"] else 224
    gpus = [int(g) for g in a.gpus.split(',')] if a.gpus else detect_gpus()
    os.chdir(ROOT)
    Pipeline(a, gpus).run()
