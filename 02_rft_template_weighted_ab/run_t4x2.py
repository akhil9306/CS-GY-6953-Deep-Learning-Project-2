"""Full pipeline on two GPUs (Kaggle "GPU T4 x2") as two PARALLEL LANES, one per GPU.

Lane A (GPU 0): the critical path
    round-0 sampling -> SFT r0 -> round-1 sampling -> final SFT -> SFT-only eval
    -> pass-rate stats -> MAIN GRPO (time-boxed) -> checkpoint selection -> final val + test
Lane B (GPU 1): everything that can run alongside
    starter baselines (frozen base + supplied 150-step GRPO) -> frozen base with our prompt
    -> ablation "GRPO without SFT" -> [waits for SFT from lane A] -> ablation "starter reward"
    -> ablation "G = 4" (only if time allows)
Final phase (GPU 0): main-run checkpoint-150 eval (fair comparison with the 150-step
    ablations), tables, plots, examples, submission check.

Every step runs as its own process (each lane = exactly the single-GPU code), its output goes
to logs/<step>.log, and a step is SKIPPED if its output already exists. A global deadline
(Kaggle sessions are capped at 12 h) time-boxes GRPO and drops optional steps when time is short.
With one GPU the lanes run one after the other.

    python run_t4x2.py                       # real run
    python run_t4x2.py --smoke               # tiny end-to-end test (minutes)
"""
import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


class Pipeline:
    def __init__(self, a):
        self.a = a
        self.t0 = time.time()
        self.deadline = self.t0 + a.hours * 3600
        self.logs = ROOT / 'logs'
        self.logs.mkdir(exist_ok=True)
        self.sft_ready = threading.Event()
        self.failed = []
        self.lock = threading.Lock()

    # ---------------------------------------------------------------- helpers
    def say(self, lane, msg):
        el = (time.time() - self.t0) / 60
        with self.lock:
            print(f'[{el:6.1f} min] [{lane}] {msg}', flush=True)

    def left(self):
        return (self.deadline - time.time()) / 60

    def step(self, lane, gpu, name, args, done=None, cwd=None, need_min=0, show_tail=0):
        """Run one script. Returns True if the step's output exists afterwards."""
        if done and (ROOT / done).exists():
            self.say(lane, f'SKIP {name} (already done)')
            return True
        if self.left() < need_min:
            self.say(lane, f'SKIP {name} (only {self.left():.0f} min left, needs ~{need_min})')
            return False
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM='false',
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PYTHONIOENCODING='utf-8')
        log = self.logs / f'{name}.log'
        self.say(lane, f'START {name} on GPU {gpu}  (log: logs/{log.name})')
        start = time.time()
        with open(log, 'w', encoding='utf-8') as f:
            f.write('$ python ' + ' '.join(map(str, args)) + '\n')
            f.flush()
            rc = subprocess.run([PY, '-u', *map(str, args)], cwd=cwd or ROOT, env=env,
                                stdout=f, stderr=subprocess.STDOUT).returncode
        mins = (time.time() - start) / 60
        lines = log.read_text(encoding='utf-8', errors='replace').splitlines()
        if rc != 0:
            with self.lock:
                self.failed.append(name)
            self.say(lane, f'FAILED {name} after {mins:.1f} min. Last lines of logs/{log.name}:')
            with self.lock:
                print('\n'.join('      | ' + l for l in lines[-25:]), flush=True)
            return False
        self.say(lane, f'DONE {name} in {mins:.1f} min')
        if show_tail:
            keep = [l for l in lines if not l.lstrip().startswith(('generated', '0%', '{'))
                    and '%|' not in l][-show_tail:]
            with self.lock:
                print('\n'.join('      | ' + l for l in keep), flush=True)
        return True

    # ---------------------------------------------------------------- lanes
    def lane_a(self, gpu):
        a, L = self.a, 'A'
        lim = ['--limit', 24] if a.smoke else []
        vlim = ['--limit', 30] if a.smoke else []
        s0 = 4 if a.smoke else 16
        s1 = 4 if a.smoke else 8
        ep = ['--epochs', 1] if a.smoke else []
        ok = False
        try:
            ok = (self.step(L, gpu, 'rft_r0', ['rft.py', '--samples', s0, '--batch', a.rft_batch,
                                               '--out', 'gen/rft_r0.jsonl', '--seed', 0, *lim],
                            done='gen/rft_r0.stats.json', show_tail=4)
                  and self.step(L, gpu, 'sft_r0', ['sft.py', '--data', 'gen/rft_r0.jsonl',
                                                   '--output', 'runs/sft_r0', *ep],
                                done='runs/sft_r0/stats.json')
                  and self.step(L, gpu, 'rft_r1', ['rft.py', '--adapter', 'runs/sft_r0/adapter',
                                                   '--samples', s1, '--batch', a.rft_batch,
                                                   '--out', 'gen/rft_r1.jsonl', '--seed', 1, *lim],
                                done='gen/rft_r1.stats.json', show_tail=4)
                  and self.step(L, gpu, 'sft', ['sft.py', '--data', 'gen/rft_r0.jsonl',
                                                'gen/rft_r1.jsonl', '--output', 'runs/sft', *ep],
                                done='runs/sft/stats.json')
                  and self.step(L, gpu, 'eval_sft', ['predict.py', '--adapter', 'runs/sft/adapter',
                                                     '--data', 'data/validation.csv',
                                                     '--output', 'results/sft_val.csv', *vlim],
                                done='results/sft_val.metrics.json', show_tail=12)
                  and self.step(L, gpu, 'rft_r2_stats', ['rft.py', '--adapter', 'runs/sft/adapter',
                                                         '--samples', s1, '--keep', 0,
                                                         '--batch', a.rft_batch,
                                                         '--out', 'gen/rft_r2.jsonl', '--seed', 2, *lim],
                                done='gen/rft_r2.stats.json', show_tail=4))
        finally:
            self.sft_ready.set()          # never leave lane B waiting
        if not ok:
            self.say(L, 'SFT stage failed: main GRPO cannot start.')
            return
        # Main GRPO, time-boxed so checkpoint selection + final phase still fit.
        budget = max(5, self.left() - a.reserve_min)
        steps = 4 if a.smoke else a.grpo_steps
        ok = self.step(L, gpu, 'grpo_main', [
            'grpo.py', '--output', 'runs/grpo', '--init_adapter', 'runs/sft/adapter',
            '--pass_stats', 'gen/rft_r2.stats.json', '--reward', 'shaped', '--steps', steps,
            '--lr', a.lr, '--num_generations', 8, '--temperature', 1.0, '--beta', 0.0,
            *a.mem, '--save_steps', 2 if a.smoke else 50, '--time_budget_min', f'{budget:.0f}'],
            done='runs/grpo/stats.json')
        ok = ok and self.step(L, gpu, 'select_ckpt', ['eval_checkpoints.py', '--run', 'runs/grpo', *vlim],
                              done='runs/grpo/checkpoint_eval.json', show_tail=12)
        if ok:
            self.step(L, gpu, 'eval_final', ['predict.py', '--adapter', 'runs/grpo/best_adapter',
                                             '--data', 'data/validation.csv',
                                             '--output', 'results/final_val.csv', *vlim],
                      done='results/final_val.metrics.json', show_tail=12)
            self.step(L, gpu, 'submission', ['predict.py', '--adapter', 'runs/grpo/best_adapter',
                                             '--data', 'data/test.csv', '--output', 'submission.csv',
                                             *(['--limit', 10] if a.smoke else [])],
                      show_tail=2)

    def lane_b(self, gpu):
        a, L = self.a, 'B'
        vlim = ['--limit', 30] if a.smoke else []
        st = 'starter'
        # --- baselines (unchanged starter code)
        if self.step(L, gpu, 'starter_base', ['baseline.py', 'predict', '--data', 'validation.csv',
                                              '--output', 'base_validation.csv', *vlim],
                     cwd=ROOT / st, done=f'{st}/base_validation.jsonl', show_tail=5):
            self.step(L, gpu, 'score_starter_base', ['analyze.py', 'score', '--pred', f'{st}/base_validation.csv',
                                                     '--data', 'data/validation.csv',
                                                     '--out', 'results/starter_base_val.metrics.json'])
        if (self.step(L, gpu, 'starter_grpo', ['baseline.py', 'train', '--steps', 2 if a.smoke else 150,
                                               '--output', 'run'],
                      cwd=ROOT / st, done=f'{st}/run/stats.json', need_min=40)
                and self.step(L, gpu, 'starter_grpo_eval', ['baseline.py', 'predict', '--adapter', 'run/adapter',
                                                            '--data', 'validation.csv',
                                                            '--output', 'grpo_validation.csv', *vlim],
                              cwd=ROOT / st, done=f'{st}/grpo_validation.jsonl', show_tail=5)):
            self.step(L, gpu, 'score_starter_grpo', ['analyze.py', 'score', '--pred', f'{st}/grpo_validation.csv',
                                                     '--data', 'data/validation.csv',
                                                     '--out', 'results/starter_grpo_val.metrics.json'])
        self.step(L, gpu, 'base_ourprompt', ['predict.py', '--data', 'data/validation.csv',
                                             '--output', 'results/base_ourprompt_val.csv', *vlim],
                  done='results/base_ourprompt_val.metrics.json', show_tail=5)

        # --- ablations: each changes ONE factor vs. the main run, at ABL_STEPS steps
        steps = 2 if a.smoke else a.abl_steps
        common = ['--steps', steps, '--lr', a.lr, '--temperature', 1.0, '--beta', 0.0,
                  '--save_steps', 0, *a.mem]

        def ablation(name, extra, need_sft):
            if need_sft:
                self.sft_ready.wait()
                if not (ROOT / 'gen/rft_r2.stats.json').exists():
                    self.say(L, f'SKIP abl_{name} (SFT stage did not finish)')
                    return
            need = 3 if a.smoke else a.abl_need_min
            budget = max(5, self.left() - a.reserve_min)
            if self.step(L, gpu, f'abl_{name}', ['grpo.py', '--output', f'runs/abl_{name}', *extra,
                                                  *common, '--time_budget_min', f'{budget:.0f}'],
                         done=f'runs/abl_{name}/stats.json', need_min=need + a.reserve_min):
                self.step(L, gpu, f'eval_abl_{name}', ['predict.py', '--adapter', f'runs/abl_{name}/adapter',
                                                       '--data', 'data/validation.csv',
                                                       '--output', f'results/abl_{name}_val.csv', *vlim],
                          done=f'results/abl_{name}_val.metrics.json', show_tail=5)

        sft_init = ['--init_adapter', 'runs/sft/adapter', '--pass_stats', 'gen/rft_r2.stats.json']
        if 'nosft' in a.ablations:
            ablation('nosft', ['--lora', 'attn4_mlp1', '--reward', 'shaped'], need_sft=False)
        if 'starter_reward' in a.ablations:
            ablation('starter_reward', [*sft_init, '--reward', 'starter'], need_sft=True)
        if 'g4' in a.ablations:
            ablation('g4', [*sft_init, '--reward', 'shaped', '--num_generations', 4], need_sft=True)

    # ---------------------------------------------------------------- final phase
    def final(self, gpu):
        a, L = self.a, 'F'
        vlim = ['--limit', 30] if a.smoke else []
        ck = 'runs/grpo/checkpoint-2' if a.smoke else 'runs/grpo/checkpoint-150'
        if (ROOT / ck).exists():
            self.step(L, gpu, 'eval_grpo_step150', ['predict.py', '--adapter', ck, '--data', 'data/validation.csv',
                                                    '--output', 'results/grpo_step150_val.csv', *vlim],
                      done='results/grpo_step150_val.metrics.json', show_tail=5)
        self.step(L, gpu, 'report_table', ['analyze.py', 'table', '--metrics',
            'Frozen base (starter prompt)=results/starter_base_val.metrics.json',
            'Supplied GRPO baseline=results/starter_grpo_val.metrics.json',
            'Frozen base (our prompt)=results/base_ourprompt_val.metrics.json',
            'SFT only (RFT warm start)=results/sft_val.metrics.json',
            'Final: SFT + GRPO=results/final_val.metrics.json',
            'GRPO main @ step 150=results/grpo_step150_val.metrics.json',
            'Ablation: GRPO w/o SFT=results/abl_nosft_val.metrics.json',
            'Ablation: starter reward=results/abl_starter_reward_val.metrics.json',
            'Ablation: G=4=results/abl_g4_val.metrics.json'], show_tail=12)
        runs = ['Main: SFT init, shaped reward=runs/grpo']
        for label, d in [('No SFT', 'runs/abl_nosft'), ('Starter reward', 'runs/abl_starter_reward'),
                         ('G=4', 'runs/abl_g4'), ('Starter baseline', 'starter/run')]:
            if (ROOT / d / 'history.json').exists():
                runs.append(f'{label}={d}')
        os.environ['MPLBACKEND'] = 'Agg'
        if (ROOT / 'runs/grpo/history.json').exists():
            self.step(L, gpu, 'plot_grpo', ['analyze.py', 'curves', '--runs', *runs,
                                            '--out', 'figs/grpo_curves.png'])
        if (ROOT / 'runs/sft/history.json').exists():
            self.step(L, gpu, 'plot_sft', ['analyze.py', 'sftloss', '--runs', 'SFT round 0=runs/sft_r0',
                                           'SFT final=runs/sft', '--out', 'figs/sft_loss.png'])
        if (ROOT / 'results/final_val.jsonl').exists():
            self.step(L, gpu, 'examples', ['analyze.py', 'examples', '--pred', 'results/final_val.jsonl',
                                           '--k', 2])

    def run(self, gpus):
        self.say('-', f'GPUs: {gpus}; deadline in {self.a.hours:.1f} h; smoke={self.a.smoke}')
        self.step('-', gpus[0], 'tests', ['tests.py'])
        self.step('-', gpus[0], 'download_model', ['-c', 'from transformers import AutoModelForCausalLM as M, '
                  'AutoTokenizer as T; n="Qwen/Qwen2.5-0.5B-Instruct"; T.from_pretrained(n); '
                  'M.from_pretrained(n); print("model cached")'])
        if len(gpus) >= 2:
            ta = threading.Thread(target=self.lane_a, args=(gpus[0],))
            tb = threading.Thread(target=self.lane_b, args=(gpus[1],))
            ta.start(); tb.start(); ta.join(); tb.join()
        else:                                   # one GPU: critical path first, then the rest
            self.lane_a(gpus[0]); self.lane_b(gpus[0])
        self.final(gpus[0])
        self.say('-', f'ALL DONE in {(time.time() - self.t0) / 60:.1f} min. '
                      f'Failed steps: {self.failed or "none"}')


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
    p.add_argument('--reserve_min', type=float, default=45, help='minutes kept for ckpt selection + report')
    p.add_argument('--grpo_steps', type=int, default=500)
    p.add_argument('--abl_steps', type=int, default=150)
    p.add_argument('--abl_need_min', type=float, default=50, help='skip an ablation if less time is left')
    p.add_argument('--ablations', nargs='*', default=['nosft', 'starter_reward', 'g4'])
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--rft_batch', type=int, default=256)
    p.add_argument('--gpus', default='', help='e.g. "0,1"; default: all visible GPUs')
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    # T4 16 GB: 8 prompts x G=8 = 64 completions per optimizer step, 8 per forward/backward pass.
    a.mem = ['--per_device_batch', 4 if a.smoke else 8, '--grad_accum', 2 if a.smoke else 8]
    gpus = [int(g) for g in a.gpus.split(',')] if a.gpus else detect_gpus()
    os.chdir(ROOT)
    Pipeline(a).run(gpus)
