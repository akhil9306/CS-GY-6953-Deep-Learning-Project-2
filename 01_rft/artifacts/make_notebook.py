"""Builds Project2_Kaggle_T4x2.ipynb (run: python make_notebook.py)."""
import json

cells = []


def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n')})


def code(s):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                  'source': s.strip('\n')})


md(r'''
# Deep Learning Project 2: LoRA + GRPO on Qwen2.5-0.5B-Instruct (Kaggle, GPU T4 ×2)

**Run it with "Save Version → Save & Run All (Commit)".** The run continues in the background for up to 12 h, so you can close the browser.

**How both T4s are used:** two lanes run in parallel, one per GPU. Each step is a separate process running the single-GPU code, so there's no distributed-training risk.

| GPU 0, lane A (critical path) | GPU 1, lane B (alongside) |
|---|---|
| Round-0 sampling: 16 traces per training question, keep the correct ones | Frozen base model (starter code and prompt) |
| SFT round 0 → round-1 sampling → final SFT | Supplied 150-step GRPO baseline (starter code, unchanged) |
| SFT-only validation accuracy | Frozen base model with our prompt |
| Pass-rate stats → **main GRPO** (500 steps, time-boxed) | Ablation: GRPO without SFT |
| Checkpoint selection on validation → final validation + `submission.csv` | Ablations: starter reward, then G = 4 (each runs only if time allows) |

A final phase then produces the comparison table, reward and loss plots, and examples of successes and failures.

**T4 settings:**
- **Precision:** fp16, since T4s have no bf16. Adapter weights stay in fp32.
- **GRPO batches:** 8 prompts × G = 8, so 64 completions per update, processed 8 per forward/backward pass.
- **Memory:** SFT micro-batches of 8 keep memory low.

**Adapter:** the LoRA preset is `attn4_mlp1`, for **955,392 trainable parameters** (cap 1M).

Every step is skipped if its output already exists. A global deadline stops GRPO cleanly and drops optional ablations so the run finishes well within Kaggle's 12-hour limit.
''')

md('## 0. Setup: find the uploaded code, install the pinned libraries')
code(r'''
import os, sys, shutil, subprocess, glob, json
from pathlib import Path
if Path('/kaggle').exists():
    hits = glob.glob('/kaggle/input/**/run_t4x2.py', recursive=True)
    assert hits, 'Add the uploaded code dataset (Add Input) - run_t4x2.py not found under /kaggle/input'
    src = Path(hits[0]).parent
    WORK = Path('/kaggle/working/dlp2')
    shutil.copytree(src, WORK, dirs_exist_ok=True)     # /kaggle/input is read-only
    os.chdir(WORK)
print('code from:', os.getcwd())
subprocess.run(['nvidia-smi'], check=False)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)
out = subprocess.run([sys.executable, '-c', 'import torch, transformers, trl, peft; '
                      'print("torch", torch.__version__, "| transformers", transformers.__version__, '
                      '"| trl", trl.__version__, "| peft", peft.__version__, "| GPUs:", '
                      '[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])'],
                     capture_output=True, text=True)
print(out.stdout or out.stderr)
''')

md(r'''
## 1. Run the whole pipeline (about 6–9 h on T4 ×2)
Progress lines look like `[ 123.4 min] [A] DONE sft in 12.3 min`. Each step's full output is in `logs/<step>.log`.
''')
code(r'''
HOURS      = 11.0      # hard budget for this cell (Kaggle limit is 12 h per session)
GRPO_STEPS = 500       # main GRPO run (stops early and saves if the time budget runs out)
ABL_STEPS  = 150       # each ablation
ABLATIONS  = ['nosft', 'starter_reward', 'g4']   # dropped automatically if time is short
LR         = 3e-5

cmd = [sys.executable, '-u', 'run_t4x2.py', '--hours', str(HOURS), '--grpo_steps', str(GRPO_STEPS),
       '--abl_steps', str(ABL_STEPS), '--lr', str(LR), '--ablations', *ABLATIONS]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end='', flush=True)
print('exit code', p.wait())
''')

md('## 2. Results: validation accuracy (overall and by difficulty), trainable parameters, compute')
code(r'''
for name, f in [('SFT (final)', 'runs/sft/stats.json'), ('Main GRPO', 'runs/grpo/stats.json')]:
    if Path(f).exists():
        s = json.loads(Path(f).read_text())
        extra = f" | steps completed = {s['steps_completed']}" if 'steps_completed' in s else ''
        print(f"{name}: trainable params = {s['trainable_parameters']:,} | GPU = {s['gpu']} | "
              f"time = {s['seconds']/60:.1f} min | peak mem = {s['peak_allocated_gib']:.1f} GiB{extra}")
if Path('runs/grpo/checkpoint_eval.json').exists():
    ce = json.loads(Path('runs/grpo/checkpoint_eval.json').read_text())
    print('\nValidation accuracy per GRPO checkpoint:')
    for r in ce['results']:
        print(f"  {Path(r['checkpoint']).name:>16}: all {r['all']:.1%}  easy {r['easy']:.1%}  "
              f"medium {r['medium']:.1%}  hard {r['hard']:.1%}")
    print('  selected:', ce['best']['checkpoint'])
print()
print(Path('logs/report_table.log').read_text().split('\n', 1)[1] if Path('logs/report_table.log').exists() else 'no table')
''')
code(r'''
from IPython.display import Image, display
for f in ['figs/grpo_curves.png', 'figs/sft_loss.png']:
    if Path(f).exists():
        print(f); display(Image(f))
''')
code(r'''
# Representative successes and failures of the final model (validation set)
if Path('logs/examples.log').exists():
    print(Path('logs/examples.log').read_text().split('\n', 1)[1])
''')

md('## 3. Submission file and artifacts (download them from the **Output** tab of this version)')
code(r'''
import csv, zipfile
if Path('submission.csv').exists():
    sub = list(csv.DictReader(open('submission.csv')))
    ids = [r['id'] for r in csv.DictReader(open('data/test.csv'))]
    assert [r['id'] for r in sub] == ids, 'ids do not match test.csv'
    print('submission rows:', len(sub), '| invalid (-999999):', sum(r['answer'] == '-999999' for r in sub))
    shutil.copy('submission.csv', '/kaggle/working/submission.csv' if Path('/kaggle').exists() else 'submission_copy.csv')
if Path('runs/grpo/best_adapter').exists():
    shutil.copytree('runs/grpo/best_adapter', 'final_adapter', dirs_exist_ok=True)
dest = '/kaggle/working/artifacts.zip' if Path('/kaggle').exists() else 'artifacts.zip'
with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for pattern in ['*.py', '*.md', '*.txt', '*.ipynb', 'submission.csv', 'submission.jsonl',
                    'final_adapter/*', 'results/*', 'figs/*', 'logs/*', 'gen/*.stats.json',
                    'runs/*/stats.json', 'runs/*/history.json', 'runs/*/checkpoint_eval.json',
                    'runs/sft/adapter/*', 'starter/*.py', 'starter/*.csv', 'starter/*.jsonl',
                    'starter/run/stats.json', 'starter/run/history.json']:
        for f in glob.glob(pattern):
            if Path(f).is_file():
                z.write(f)
print(dest, f'{Path(dest).stat().st_size/1e6:.1f} MB')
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
with open('Project2_Kaggle_T4x2.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print('wrote Project2_Kaggle_T4x2.ipynb with', len(cells), 'cells')
