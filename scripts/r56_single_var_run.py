"""r56: three single-variable arms vs r50 (TODO candidates A/B/G, docs/tts_finetune_deepdive_20261123.md).

Each arm changes exactly one thing; everything else = r50 (r49 data, r64/alpha64, dropout .05, LM+DiT q/k/v/o,
lr 1e-4, batch 2x8, wd .01, 3 epochs, warmup ~9.8%):
  rank32   - LoRA r/alpha 64 -> 32 (scale stays 1). arXiv 2606.26618 saw r64 hurt Korean; old r32 verdict came from
             the noise-driven stage gate, so it is untested under the current production review.
  maxdur12 - drop train rows longer than 12s (val unchanged). Short dubbing cues are the main failure mode; total
             hours drop, so this confounds "shorter" with "less" - plan.json records lost hours per language.
  mlp      - add gate/up/down_proj to LM and DiT LoRA targets. merge_lora and production from_pretrained read
             targets from lora_config.json, so no serving change is needed.
The rank32 / mlp changes are voxft.train.yaml_builder.RECIPES. Production is never switched by this script.

  python scripts/r56_single_var_run.py build|train rank32|maxdur12|mlp
  python -m voxft.review stage r56_<arm> /root/autodl-tmp/r56_<arm>_20261203   # short cues vs r50, then dev
"""
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import yaml

from voxft.paths import ROOT as REPO
from voxft.review import read_jsonl, sha
from voxft.train.yaml_builder import RECIPES

ROOT = Path('/root/autodl-tmp')
R50 = ROOT / 'r50_3ep_20261103'
BASE = ROOT / 'r49_segments_20261103'
ARMS = ('rank32', 'maxdur12', 'mlp')
MAX_DUR = 12.0
EFFECTIVE_BATCH = 16


def arm_config(cfg: dict, arm: str) -> dict:
    """Return a copy of the r50 config with only the arm's variable changed."""
    cfg = json.loads(json.dumps(cfg))
    if arm not in ARMS:
        raise ValueError(f'unknown arm {arm}')
    cfg['lora'].update(RECIPES.get(arm, {}))
    return cfg


def cap_rows(rows, max_dur=MAX_DUR):
    kept = [r for r in rows if r['duration'] <= max_dur]
    lost = defaultdict(float)
    for r in rows:
        if r['duration'] > max_dur:
            lost[r['lang']] += r['duration'] / 3600
    return kept, {k: round(v, 3) for k, v in sorted(lost.items())}


def _out(arm):
    return ROOT / f'r56_{arm}_20261203'


def build(arm):
    out = _out(arm)
    out.mkdir(exist_ok=False)
    rows = read_jsonl(BASE / 'train.jsonl')
    lost = {}
    if arm == 'maxdur12':
        rows, lost = cap_rows(rows)
        (out / 'train.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows),
                                         encoding='utf-8')
        train_manifest = out / 'train.jsonl'
    else:
        train_manifest = BASE / 'train.jsonl'
    cfg = arm_config(yaml.safe_load((R50 / 'train.yaml').read_text()), arm)
    steps = math.ceil(3 * len(rows) / EFFECTIVE_BATCH)
    cfg.update(train_manifest=str(train_manifest), val_manifest=str(BASE / 'val.jsonl'),
               num_iters=steps, max_steps=steps, save_interval=steps, warmup_steps=round(steps * 145 / 1480),
               save_path=str(out / 'checkpoint'), tensorboard=str(out / 'checkpoint/logs'))
    (out / 'train.yaml').write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    plan = {'run_name': f'lora_joint3_r56_{arm}_3ep', 'arm': arm, 'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'rows': len(rows), 'steps': steps, 'epochs': 3, 'lost_hours_by_lang': lost, 'lora': cfg['lora'],
            'inputs_sha256': {str(p): sha(p) for p in {train_manifest, BASE / 'val.jsonl', R50 / 'train.yaml',
                                                           out / 'train.yaml', Path(__file__)}},
            'change_vs_r50': arm, 'production_changed': False}
    (out / 'plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(plan, ensure_ascii=False, indent=1))


def train(arm):
    """Blocking run of the official trainer + SwanLab bridge; verifies frozen inputs and the final step."""
    out = _out(arm)
    plan = json.loads((out / 'plan.json').read_text(encoding='utf-8'))
    for p, d in plan['inputs_sha256'].items():
        assert sha(p) == d, p
    py = sys.executable
    env = {**os.environ, 'PATH': f'{REPO}/.venv/bin:/root/.local/bin:/usr/bin:/bin', 'HF_HUB_OFFLINE': '1',
           'TRANSFORMERS_OFFLINE': '1', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'OMP_NUM_THREADS': '4'}
    ck = out / 'checkpoint'
    (ck / 'logs').mkdir(parents=True, exist_ok=True)
    bridge = subprocess.Popen([py, '-X', 'utf8', '-u', '-m', 'voxft.train.swanlab_bridge', str(ck / 'logs'),
                               plan['run_name']], cwd=REPO, env=env,
                              stdout=(out / 'bridge.log').open('w'), stderr=subprocess.STDOUT)
    code = subprocess.call([py, '-X', 'utf8', '-u', str(REPO / 'third_party/VoxCPM/scripts/train_voxcpm_finetune.py'),
                            '--config_path', str(out / 'train.yaml')], cwd=REPO / 'third_party/VoxCPM', env=env,
                           stdout=(out / 'train.log').open('w'), stderr=subprocess.STDOUT)
    state = json.loads((ck / 'latest/training_state.json').read_text()) if code == 0 else None
    if code != 0 or state['step'] < plan['steps'] - 1:
        bridge.terminate()
        raise RuntimeError(f'training failed: exit {code}, state {state}')
    time.sleep(90)  # let the bridge forward the last scalars
    bridge.terminate()
    latest = sha(ck / 'latest/lora_weights.safetensors')
    for d in sorted(ck.glob('step_*')):          # keep only latest (disk); drop optimizer
        shutil.rmtree(d)
    (ck / 'latest/optimizer.pth').unlink(missing_ok=True)
    (out / 'train.done.json').write_text(json.dumps({'state': state, 'lora_sha256': latest}))
    print('trained', state, latest)


if __name__ == '__main__':
    step, arm = sys.argv[1], sys.argv[2]
    if arm not in ARMS:
        raise SystemExit(f'arm must be one of {ARMS}')
    {'build': build, 'train': train}[step](arm)
