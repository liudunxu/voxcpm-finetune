"""r56: three single-variable arms vs r50 (TODO candidates A/B/G, docs/tts_finetune_deepdive_20261123.md).

Each arm changes exactly one thing; everything else = r50 (r49 data, r64/alpha64, dropout .05, LM+DiT q/k/v/o,
lr 1e-4, batch 2x8, wd .01, 3 epochs, warmup ~9.8%):
  rank32   - LoRA r/alpha 64 -> 32 (scale stays 1). arXiv 2606.26618 saw r64 hurt Korean; old r32 verdict came from
             the noise-driven stage gate, so it is untested under the current production review.
  maxdur12 - drop train rows longer than 12s (val unchanged). Short dubbing cues are the main failure mode; total
             hours drop, so this confounds "shorter" with "less" - plan.json records lost hours per language.
  mlp      - add gate/up/down_proj to LM and DiT LoRA targets. merge_lora and production from_pretrained read
             targets from lora_config.json, so no serving change is needed.
Evaluate each like r54/r55: candidate_stage_20261123.py short cues vs r50, then a NEW unused dev set (reserved sets
are spent). Production is never switched by this script.

  python scripts/r56_single_var_run.py build|train rank32|maxdur12|mlp
"""
import importlib.util
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = Path('/root/autodl-tmp')
R50 = ROOT / 'r50_3ep_20261103'
BASE = ROOT / 'r49_segments_20261103'
ARMS = ('rank32', 'maxdur12', 'mlp')
MAX_DUR = 12.0
MLP = ['gate_proj', 'up_proj', 'down_proj']
EFFECTIVE_BATCH = 16


def arm_config(cfg: dict, arm: str) -> dict:
    """Return a copy of the r50 config with only the arm's variable changed."""
    cfg = json.loads(json.dumps(cfg))
    lora = cfg['lora']
    if arm == 'rank32':
        lora['r'] = lora['alpha'] = 32
    elif arm == 'mlp':
        base = ['q_proj', 'v_proj', 'k_proj', 'o_proj']
        lora['target_modules_lm'] = base + MLP
        lora['target_modules_dit'] = base + MLP
    elif arm != 'maxdur12':
        raise ValueError(f'unknown arm {arm}')
    return cfg


def cap_rows(rows, max_dur=MAX_DUR):
    kept = [r for r in rows if r['duration'] <= max_dur]
    lost = defaultdict(float)
    for r in rows:
        if r['duration'] > max_dur:
            lost[r['lang']] += r['duration'] / 3600
    return kept, {k: round(v, 3) for k, v in sorted(lost.items())}


def _r53():
    spec = importlib.util.spec_from_file_location('r53', HERE / 'r53_balanced_pool_run.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _out(arm):
    return ROOT / f'r56_{arm}_20261203'


def build(arm):
    r53 = _r53()
    out = _out(arm)
    out.mkdir(exist_ok=False)
    rows = r53.rd(BASE / 'train.jsonl')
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
            'inputs_sha256': {str(p): r53.sha(p) for p in {train_manifest, BASE / 'val.jsonl', R50 / 'train.yaml',
                                                           out / 'train.yaml', Path(__file__)}},
            'change_vs_r50': arm, 'production_changed': False}
    (out / 'plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(plan, ensure_ascii=False, indent=1))


def train(arm):
    r53 = _r53()
    r53.OUT, r53.RUN_NAME = _out(arm), f'lora_joint3_r56_{arm}_3ep'
    r53.train()


if __name__ == '__main__':
    step, arm = sys.argv[1], sys.argv[2]
    if arm not in ARMS:
        raise SystemExit(f'arm must be one of {ARMS}')
    {'build': build, 'train': train}[step](arm)
