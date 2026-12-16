"""Builds Project2_Kaggle_Experiments.ipynb (run: python make_exp_notebook.py)."""
import json

cells = []


def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n')})


def code(s):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                  'source': s.strip('\n')})


md(r'''
# Project 2: controlled experiments (Kaggle, GPU T4 ×2)

This notebook runs **after** the main run. It reuses the main run's SFT adapter, traces and final model, and tests one change at a time against a reference recipe (`ref`):

- reward (starter, binary, length penalty)
- loss (`grpo`, `dr_grpo`, std scaling, μ = 2, KL)
- optimizer (learning rate, schedule, AdamW β₂, Adafactor, RMSprop)
- sampling (G, temperature)
- data weighting and curriculum
- LoRA shape and α
- continuing GRPO from the final model on its remaining errors

Every experiment is 200 GRPO steps from the same start. All checkpoints are scored on validation, and test predictions are written for the best one.

**Inputs (right panel → Add Input):**
1. The code dataset. Make a **new version** of it from `project2_t4x2.zip` (this zip).
2. **Your main run's output:** Your Work → Notebooks → the main-run notebook. Its `dlp2/` folder holds `runs/sft`, `gen/`, `runs/grpo`, and `results/`.
3. For sessions 2 and 3, also add **the previous experiment session's output**, so finished experiments are skipped and the table accumulates.

Then: **Accelerator: GPU T4 x2**, Internet On, set `SESSION` below → **Save Version → Save & Run All (Commit)**.
''')

md('## 0. Setup: code, earlier results, libraries')
code(r'''
import os, sys, shutil, subprocess, glob, json, zipfile
from pathlib import Path
WORK = Path('/kaggle/working/dlp2') if Path('/kaggle').exists() else Path('.').resolve()
if Path('/kaggle').exists():
    # 1) code: the input folder that has experiments.py but no runs/ (i.e. the dataset, not an output)
    hits = [Path(h).parent for h in glob.glob('/kaggle/input/**/experiments.py', recursive=True)]
    code_dirs = [h for h in hits if not (h / 'runs').exists() and not (h / 'exp').exists()]
    assert code_dirs or hits, 'Add the code dataset (new version with experiments.py) as an input'
    src = (code_dirs or hits)[0]
    shutil.copytree(src, WORK, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('runs', 'gen', 'results', 'exp', 'logs', 'figs'))
    print('code from', src)
    # 2) earlier results: every input folder that contains runs/ or exp/ (main run, earlier sessions)
    prev = sorted({Path(h).parents[3] for h in glob.glob('/kaggle/input/**/runs/sft/adapter/adapter_config.json', recursive=True)}
                  | {Path(h).parents[2] for h in glob.glob('/kaggle/input/**/exp/*/summary.json', recursive=True)},
                  key=lambda p: ((p / 'exp').exists(), str(p)))        # main run first, then sessions
    for d in prev:
        for sub in ['runs', 'gen', 'results', 'exp', 'figs', 'starter/run']:
            if (d / sub).exists():
                shutil.copytree(d / sub, WORK / sub, dirs_exist_ok=True)
        print('restored earlier results from', d)
    # 2b) fallback: only artifacts.zip of the main run was uploaded (no traces -> LoRA experiments skip)
    if not (WORK / 'runs/sft/adapter').exists():
        for z in glob.glob('/kaggle/input/**/artifacts.zip', recursive=True):
            zipfile.ZipFile(z).extractall(WORK)
            if (WORK / 'final_adapter').exists():
                shutil.copytree(WORK / 'final_adapter', WORK / 'runs/grpo/best_adapter', dirs_exist_ok=True)
            print('restored from', z)
    os.chdir(WORK)
for f in ['runs/sft/adapter', 'gen/rft_r0.jsonl', 'gen/rft_r1.jsonl', 'gen/rft_r2.stats.json',
          'runs/grpo/best_adapter', 'runs/grpo/stats.json', 'results/final_val.metrics.json']:
    print(f'{"ok     " if Path(f).exists() else "MISSING"} {f}')
print('finished experiments so far:', sorted(p.parent.name for p in Path('exp').glob('*/summary.json')))
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)
subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], check=False)
''')

md(r'''
## 1. Choose what to run
`SESSION = 1, 2 or 3` picks a suggested queue (below). Experiments that are already finished are skipped, and ones that would not fit in the time left are skipped too, so you can rerun a session. Add names to `EXTRA` to queue more; `python experiments.py --list` shows the full catalogue.

| Session | Experiments |
|---|---|
| 1 | `cont_hard` (aimed at the hard-template errors), `ref`, `ref_s2` (seed noise), rewards (`rw_binary`, `rw_starter`, `rw_lenpen`), `scale_std`, `loss_grpo`, `g16`, `lr1e-5` |
| 2 | Optimizers and schedules (`lr1e-4`, `const_lr`, `opt_adafactor`, `adam_b2_099`), `mu2`, `kl004`, `temp07`, `uniform`, `hard_x2`, `loss_drgrpo`, `curriculum` |
| 3 | LoRA shapes and α (each with its own SFT), `ref_s3` |
''')
code(r'''
SESSION = 1
EXTRA   = []        # e.g. ['temp12', 'cont_hard_x2']
STEPS   = 200       # GRPO steps per experiment (same for all = controlled comparison)
HOURS   = 11.0

print(subprocess.run([sys.executable, 'experiments.py', '--list'], capture_output=True, text=True).stdout)
''')

md('## 2. Run (both GPUs pull from one queue; progress lines show `[GPU0]` / `[GPU1]`)')
code(r'''
cmd = [sys.executable, '-u', 'experiments.py', '--session', str(SESSION), '--steps', str(STEPS),
       '--hours', str(HOURS), '--run', *EXTRA]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end='', flush=True)
print('exit code', p.wait())
''')

md(r'''
## 3. Results across all sessions
**Val @ last step** compares experiments fairly, because every run gets the same number of steps. **Val best** uses the best checkpoint on validation, which is what you would submit. **N\*N−N** is the hard 2-digit × 2-digit template, where the remaining errors are.

Compare each row with the spread of the `ref` seeds: with 300 validation questions, 1 question is 0.33 points.
''')
code(r'''
subprocess.run([sys.executable, 'experiments.py', '--summary'])
from IPython.display import Image, Markdown, display
for f in sorted(glob.glob('figs/exp_*.png')):
    print(f); display(Image(f))
''')

md(r'''
## 4. Package the results
`exp_results.zip` holds, for every experiment:
- its summary, checkpoint scores, training history, best adapter and test predictions (`submission.csv`)
- the combined table and the plots

The whole `dlp2/` folder is also saved as this version's output; add it as an input to the next session.

**If an experiment clearly beats the main model**, meaning by more than the seed noise, submit its `exp/<name>/submission.csv`. Then put `exp/<name>/grpo/best_adapter` in the repo as the final adapter. The inference script (`predict.py`) is unchanged.
''')
code(r'''
for d in Path('exp').glob('*/grpo'):
    if (d.parent / 'summary.json').exists():  # finished: scores saved, keep only best + final adapter
        for c in d.glob('checkpoint-*'):
            shutil.rmtree(c, ignore_errors=True)
dest = Path('/kaggle/working/exp_results.zip' if Path('/kaggle').exists() else 'exp_results.zip')
with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for pattern in ['exp/*/summary.json', 'exp/*/submission.csv', 'exp/*/sft_val.metrics.json',
                    'exp/*/grpo/stats.json', 'exp/*/grpo/history.json', 'exp/*/grpo/checkpoint_eval.json',
                    'exp/*/grpo/best_adapter/*', 'exp/*/sft/stats.json', 'exp/*/sft/history.json',
                    'results/experiments_table.md', 'figs/exp_*.png', 'logs/*', '*.py']:
        for f in glob.glob(pattern):
            if Path(f).is_file():
                z.write(f)
print(dest, f'{dest.stat().st_size / 1e6:.1f} MB')
''')

nb = {'cells': cells,
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isInternetEnabled': True,
                              'isGpuEnabled': True}},
      'nbformat': 4, 'nbformat_minor': 5}
for i, c in enumerate(nb['cells']):
    c['id'] = f'c{i:02d}'
    c['source'] = [l + '\n' for l in c['source'].split('\n')]
    c['source'][-1] = c['source'][-1].rstrip('\n')
with open('Project2_Kaggle_Experiments.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print('wrote Project2_Kaggle_Experiments.ipynb with', len(cells), 'cells')
