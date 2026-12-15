"""生产口径候选复评：短句筛 → 开发集，对当前最佳（r50）做分语种「新增 vs 修复」符号检验。

原 scripts/prod_review_20261103.py 系列（2026-11-03 冻结）。**判据不得改动**：严重定义、合并中位数、
p 值门槛、CER 余量都与历史报告共用，改了就不可比。口径：cfg 1.8、步数按参考时长（<2s 28 / 2–5s 24 / ≥5s 22）、
单次生成禁重试、5 seed、Whisper large-v3 独立 GPU 进程。已结束的一次性流程（prepare/三阶段 run/r49 跟进）
在 git 历史里，复评根目录 `ROOT` 的既有 case 集与报告原样沿用。

  python -m voxft.review stage <label> <run_dir> [--gen-workers N] [--short-only]
  python -m voxft.review final <label>...          # 胜过 r50 才动用一次留出集 reserved2
  python -m voxft.review cases <name> <src.jsonl>   # 新 case 集按生产口径补 cfg/步数

局限：评测参考是 FLEURS 说话人、无降噪；同句 5 seed 不独立（按句聚类见 scripts/th_phonetic_rescore.py）；
开发集已被反复择优，只作开发证据；通过不等于语言验收，也不切生产。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from .paths import ROOT as REPO, env

ROOT = Path(env("VOXFT_REVIEW_ROOT") or "/root/autodl-tmp/prod_review_20261103")
SEEDS = [42, 43, 44, 45, 46]
LANGS = ("id", "th", "tl")
# 候选由 stage() 按参数登记；这里只留仍需生成/对照的固定参照
MODELS = {
    "base": "base",
    "r46u10": "/root/autodl-tmp/r46_micro1_20261031/run/checkpoint/step_0000009",
    "r50": "/root/autodl-tmp/r50_3ep_20261103/checkpoint/latest",
}
POOL = ["base", "r46u10", "r50"]  # 合并中位数的固定总体；换成员会改变 runaway 判定

# 容器上限 20 核 / 90GiB：CPU 线程压低，ASR 走 GPU
GEN_WORKERS = 6      # 短句每进程约 6GB
ASR_PROCS = 1
ASR_THREADS = 2
MAX_ASR_JOBS = 1
_asr_jobs: list[dict] = []


def sha(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def steps_for(ref) -> tuple[int, float]:
    import soundfile as sf
    dur = sf.info(ref).duration
    return (28 if dur < 2 else 24 if dur < 5 else 22), round(dur, 3)


def write_jsonl(path, rows) -> None:
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def production_cases(name: str, src) -> Path:
    """把 case 集冻结成生产口径（cfg 1.8、按参考时长定步数）；已存在即拒绝，不覆盖旧集。"""
    out = ROOT / f"{name}_cases.jsonl"
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for row in read_jsonl(src):
        steps, dur = steps_for(row["ref_audio"])
        rows.append({**row, "cfg_value": 1.8, "inference_timesteps": steps, "ref_sec": dur})
    write_jsonl(out, rows)
    return out


def log(msg: str) -> None:
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with (ROOT / "driver.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _env(threads: int) -> dict:
    return {**os.environ, "PATH": f"{REPO}/.venv/bin:/root/.local/bin:/usr/bin:/bin", "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1", "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": str(threads),
            "MKL_NUM_THREADS": str(threads), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def _jsonl_items(pattern: str) -> dict:
    items = {}
    for f in sorted(ROOT.glob(pattern)):
        for row in read_jsonl(f):
            items[(row["case_id"], row["seed"])] = row
    return items


def _expected(cases_name: str) -> int:
    return len(read_jsonl(ROOT / f"{cases_name}_cases.jsonl")) * len(SEEDS)


def _worker(cmd: str, label: str, cases_name: str, k: int, n: int, threads: int) -> subprocess.Popen:
    # target 走 argv：子进程不依赖父进程内存里的 MODELS 登记
    return subprocess.Popen(
        [sys.executable, "-X", "utf8", "-u", "-m", "voxft.review", cmd, label, MODELS[label], cases_name, f"{k}/{n}"],
        cwd=REPO, env=_env(threads), stdout=(ROOT / f"log_{cmd}_{cases_name}_{label}_{k}.log").open("a"),
        stderr=subprocess.STDOUT)


# ---------------- 生成 / ASR 编排（可断点续跑） ----------------
def gen_stage(cases_name: str, label: str, attempts: int = 3) -> None:
    for attempt in range(attempts):
        try:
            return _gen_stage(cases_name, label)
        except RuntimeError as exc:          # 如单分片瞬时 CUDA OOM；已生成的保留
            log(f"gen retry {attempt + 1}/{attempts} for {cases_name}/{label}: {exc}")
            if attempt == attempts - 1:
                raise
            time.sleep(20)


def _gen_stage(cases_name: str, label: str) -> None:
    if len(_jsonl_items(f"gen/{cases_name}_{label}_*.jsonl")) >= _expected(cases_name):
        return
    (ROOT / "gen").mkdir(exist_ok=True)
    # 长句生成进程涨到约 7.8GB：6 个会在 ASR 进程旁 OOM，5 个可容（2026-11-03 实测）
    n = GEN_WORKERS if cases_name == "short" else 5
    procs = [_worker("gen", label, cases_name, k, n, 2) for k in range(n)]
    log(f"gen {cases_name}/{label} ({n} GPU workers)")
    codes = [p.wait() for p in procs]
    got = len(_jsonl_items(f"gen/{cases_name}_{label}_*.jsonl"))
    if any(codes) or got < _expected(cases_name):
        raise RuntimeError(f"gen {cases_name}/{label} exit {codes}, {got}/{_expected(cases_name)}")
    log(f"gen done {cases_name}/{label}")


def _done(cases_name: str, label: str) -> Path:
    return ROOT / f"done_{cases_name}_{label}.json"


def _is_done(cases_name: str, label: str) -> bool:
    done = _done(cases_name, label)
    return done.exists() and "v2" in json.loads(done.read_text())


def asr_stage_async(cases_name: str, label: str) -> None:
    """对已生成完的任务起 ASR 后立即返回（与 GPU 生成流水并行）。"""
    if _is_done(cases_name, label):
        return
    while sum(1 for j in _asr_jobs if any(p.poll() is None for p in j["procs"])) >= MAX_ASR_JOBS:
        time.sleep(5)
    procs = [_worker("asr", label, cases_name, k, ASR_PROCS, ASR_THREADS) for k in range(ASR_PROCS)]
    _asr_jobs.append({"cases": cases_name, "label": label, "procs": procs})
    log(f"asr started {cases_name}/{label} ({ASR_PROCS} GPU procs)")


def finalize(cases_name: str, label: str) -> str:
    """等该任务的 ASR 结束，写报告与完成标记。"""
    done = _done(cases_name, label)
    if _is_done(cases_name, label):
        return json.loads(done.read_text())["report"]
    for j in _asr_jobs:
        if j["cases"] == cases_name and j["label"] == label:
            codes = [p.wait() for p in j["procs"]]
            if any(codes):
                raise RuntimeError(f"asr {cases_name}/{label} exit {codes}")
    items = list(_jsonl_items(f"asr/{cases_name}_{label}_part*.jsonl").values())
    if len(items) != _expected(cases_name):
        raise RuntimeError(f"asr {cases_name}/{label}: {len(items)}/{_expected(cases_name)}")
    from . import eval as evaluation
    (ROOT / "reports").mkdir(exist_ok=True)
    out = ROOT / f"reports/{cases_name}_{label}.json"
    items.sort(key=lambda i: (i["case_id"], i["seed"]))
    out.write_text(json.dumps({"target": MODELS[label], "label": label, "cases": cases_name,
                               "asr": "faster-whisper large-v3 float16 GPU (separate ASR procs); short-set tl forced language",
                               **evaluation._report_metrics(items), "items": items},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    done.write_text(json.dumps({"report": str(out), "sha256": sha(out), "v2": True}), encoding="utf-8")
    log(f"report {cases_name}/{label} -> {out}")
    return str(out)


def gen(label: str, target: str, cases_name: str, shard: str) -> None:
    from . import eval as evaluation, infer
    k, n = map(int, shard.split("/"))
    out = ROOT / f"gen/{cases_name}_{label}_{k}of{n}.jsonl"
    have = set(_jsonl_items(f"gen/{cases_name}_{label}_*.jsonl"))
    cases = [c for i, c in enumerate(read_jsonl(ROOT / f"{cases_name}_cases.jsonl")) if i % n == k]
    model = infer.get_model(None, None if target == "base" else target)
    ref_cache: dict = {}
    with out.open("a", encoding="utf-8") as f:
        for case in cases:
            for seed in SEEDS:
                if (case["case_id"], seed) in have:
                    continue
                kw = infer._gen_kwargs(case["text"], case.get("ref_audio"), None, float(case["cfg_value"]),
                                       int(case["inference_timesteps"]), seed, case.get("control") or "")
                kw["retry_badcase"] = False
                wav, gen_sec = infer._run(model, kw)
                row = {**case, "seed": seed, "wav": wav, "gen_sec": gen_sec,
                       "effective_cfg_value": float(case["cfg_value"]),
                       "effective_inference_timesteps": int(case["inference_timesteps"]),
                       **evaluation._acoustics(wav, case["text"], case.get("ref_audio"), ref_cache)}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{case['case_id']} s{seed} gen={gen_sec}s", flush=True)


def asr(label: str, target: str, cases_name: str, shard: str) -> None:
    from difflib import SequenceMatcher
    from . import eval as ev          # 先加载 .env（HF_HOME），再导入 huggingface_hub
    from faster_whisper import WhisperModel
    k, n = map(int, shard.split("/"))
    rows = sorted(_jsonl_items(f"gen/{cases_name}_{label}_*.jsonl").values(), key=lambda r: (r["case_id"], r["seed"]))
    rows = [r for i, r in enumerate(rows) if i % n == k]
    out = ROOT / f"asr/{cases_name}_{label}_part{k}of{n}.jsonl"
    out.parent.mkdir(exist_ok=True)
    have = set(_jsonl_items(f"asr/{cases_name}_{label}_part*.jsonl"))
    model = WhisperModel("large-v3", device="cuda", compute_type="float16", cpu_threads=ASR_THREADS)
    with out.open("a", encoding="utf-8") as f:
        for r in rows:
            if (r["case_id"], r["seed"]) in have:
                continue
            lang = r["lang"]
            # 1–4 词短句：约 1s 音频上自动检测会判成别的语种 → 短句集强制语种
            language = lang if (cases_name == "short" or lang not in ev.AUTO_DETECT_LANGS) else None
            segs, _ = model.transcribe(r["wav"], language=language, vad_filter=True)
            hyp = " ".join(s.text.strip() for s in segs)
            h, ref = ev._norm(hyp), ev._norm(r["text"])
            r = {**r, "hyp": hyp, "asr_language": language,
                 "similarity": round(SequenceMatcher(None, h, ref).ratio(), 4),
                 "cer": round(ev._error_rate(h, ref), 4),
                 "wer": round(ev._error_rate(ev._norm(hyp, True).split(), ev._norm(r["text"], True).split()), 4)
                 if lang in ev.WER_LANGS else None,
                 "numeric": ev._is_numeric(r), "suspected_truncation": ev._is_truncated(hyp, r["text"]),
                 "over_read": ev._over_read(hyp, r["text"]), "len_ratio": round(len(h) / len(ref), 3) if ref else None}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()


def combine_dev(label: str) -> None:
    items = [i for h in ("dev_a", "dev_b")
             for i in json.loads(Path(json.loads(_done(h, label).read_text())["report"])
                                 .read_text(encoding="utf-8"))["items"]]
    out = ROOT / f"reports/dev_{label}.json"
    out.write_text(json.dumps({"label": label, "items": items}, ensure_ascii=False), encoding="utf-8")
    _done("dev", label).write_text(json.dumps({"report": str(out), "sha256": sha(out), "v2": True}), encoding="utf-8")


# ---------------- 分析（冻结判据） ----------------
def sign_p_one_sided(k: int, n: int) -> float:
    """P(X >= k)，X~Bin(n, .5)。"""
    if n == 0:
        return 1.0
    return sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n


def load_items(path) -> dict:
    return {(i["case_id"], i["seed"]): i for i in json.loads(Path(path).read_text(encoding="utf-8"))["items"]}


def severe_flags(reports: dict, kind: str) -> dict:
    by_case = defaultdict(list)
    for items in reports.values():
        for (cid, _), it in items.items():
            by_case[cid].append(it.get("audio_sec") or 0)
    med = {cid: statistics.median(v) for cid, v in by_case.items()}
    flags = {}
    for label, items in reports.items():
        out = {}
        for key, it in items.items():
            hyp = (it.get("hyp") or "").strip()
            cer = it.get("cer") or 0
            a = it.get("audio_sec") or 0
            if kind == "short":
                runaway = a > max(2.0, 2.5 * med[key[0]])
                sev = not hyp or it.get("over_read") or it.get("suspected_truncation") or cer > 0.5 or runaway
            else:
                runaway = a > 1.8 * med[key[0]]
                sev = not hyp or it.get("over_read") or it.get("suspected_truncation") or cer > 0.3 or runaway
            out[key] = {"severe": bool(sev), "runaway": bool(runaway)}
        flags[label] = out
    return flags


def compare(reports: dict, flags: dict, cand: str, kind: str, ref: str = "base") -> dict:
    res = {}
    cer_margin = 0.03 if kind == "short" else 0.01
    for lang in LANGS:
        keys = [k for k, it in reports[ref].items() if it["lang"] == lang and k in reports[cand]]
        fb, fc = flags[ref], flags[cand]
        new = sum(fc[k]["severe"] and not fb[k]["severe"] for k in keys)
        fixed = sum(fb[k]["severe"] and not fc[k]["severe"] for k in keys)
        cb = statistics.mean(reports[ref][k]["cer"] or 0 for k in keys)
        cc = statistics.mean(reports[cand][k]["cer"] or 0 for k in keys)
        p_worse, p_better = sign_p_one_sided(new, new + fixed), sign_p_one_sided(fixed, new + fixed)
        res[lang] = {"n": len(keys), "base_severe": sum(fb[k]["severe"] for k in keys),
                     "cand_severe": sum(fc[k]["severe"] for k in keys), "new": new, "fixed": fixed,
                     "base_runaway": sum(fb[k]["runaway"] for k in keys),
                     "cand_runaway": sum(fc[k]["runaway"] for k in keys),
                     "p_worse": round(p_worse, 4), "p_better": round(p_better, 4),
                     "cer_base": round(cb, 4), "cer_cand": round(cc, 4),
                     "worse": p_worse < 0.10 or cc - cb > cer_margin, "better": p_better < 0.05}
    return res


def verdict(per_set: list[dict]) -> dict:
    worse = any(v["worse"] for s in per_set for v in s.values())
    better = any(v["better"] for s in per_set for v in s.values())
    return {"pass": (not worse) and better, "any_worse": worse, "any_better": better}


def ctx(cases: str, labels: list[str]) -> tuple[dict, dict]:
    reports = {l: load_items(json.loads(_done(cases, l).read_text())["report"]) for l in labels}
    return reports, severe_flags(reports, "short" if cases == "short" else "dev")


def _totals(cases: str, labels: list[str]) -> dict:
    reports, flags = ctx(cases, labels)
    return {l: sum(f["severe"] for f in flags[l].values()) for l in labels}


# ---------------- 流程 ----------------
def run_cases(cases_list: list[str], labels: list[str]) -> None:
    for cases in cases_list:
        for label in labels:
            gen_stage(cases, label)
            asr_stage_async(cases, label)
    for cases in cases_list:
        for label in labels:
            finalize(cases, label)


def stage(label: str, run_dir: Path, gen_workers: int | None = None, short_only: bool = False) -> dict:
    """短句 675 条筛 vs r50；任一语种显著变差即停，否则跑开发集两半。不动留出集。"""
    global GEN_WORKERS
    if gen_workers:
        GEN_WORKERS = gen_workers  # 与并行训练共用 GPU 时调小
    if not (run_dir / "train.done.json").exists():
        raise SystemExit(f"{label} not trained")
    MODELS[label] = str(run_dir / "checkpoint/latest")
    labels = POOL + [label]
    run_cases(["short"], [label])
    screen = compare(*ctx("short", labels), label, "short", ref="r50")
    worse = [l for l, v in screen.items() if v["worse"]]
    log(f"{label} short screen vs r50: worse {worse} "
        + json.dumps({l: (v["base_severe"], v["cand_severe"]) for l, v in screen.items()}))
    result = {"short_vs_r50": screen, "short_vs_base": compare(*ctx("short", labels), label, "short", ref="base"),
              "screen_worse": worse}
    # 训练占着 GPU 时用 short_only（开发集生成 5×约 7.8GB），之后重跑补开发集
    if not worse and not short_only:
        run_cases(["dev_a", "dev_b"], [label])
        combine_dev(label)
        result["dev_vs_r50"] = compare(*ctx("dev", labels), label, "dev", ref="r50")
        result["dev_vs_base"] = compare(*ctx("dev", labels), label, "dev", ref="base")
    (run_dir / f"{label}_stage.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"{label} stage done")
    return result


def final(candidates: list[str]) -> dict:
    """候选在短句+开发集上 ≥1 语种显著优于 r50 且无语种变差，才对 r50 与它跑一次留出集 reserved2。"""
    labels = ["base", "r50"] + candidates
    sctx, dctx = ctx("short", labels), ctx("dev", labels)
    out = {}
    for c in candidates:
        v = verdict([compare(*sctx, c, "short", ref="r50"), compare(*dctx, c, "dev", ref="r50")])
        out[c] = {"vs_r50": v, "beats_r50": v["any_better"] and not v["any_worse"]}
    winners = [c for c in candidates if out[c]["beats_r50"]]
    s, d = _totals("short", labels), _totals("dev", labels)
    tot = {l: s[l] + d[l] for l in labels}
    winner = min(winners, key=lambda c: tot[c]) if winners else None
    result = {"rule": final.__doc__, "candidates": out, "severe_short_plus_dev": tot, "winner_over_r50": winner}
    log(f"final: beats_r50 {winners}, winner {winner}")
    if winner:
        if winner not in MODELS:
            raise SystemExit(f"先对 {winner} 跑 stage 以登记权重路径")
        run_cases(["reserved2"], ["r50", winner])
        r = compare(*ctx("reserved2", ["r50", winner]), winner, "dev", ref="r50")
        result["reserved2"] = {"vs_r50": r, "verdict": verdict([r])}
        log(f"reserved2 {winner} vs r50: {json.dumps(result['reserved2']['verdict'])}")
    (ROOT / "final_lean.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stage")
    p.add_argument("label")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--gen-workers", type=int)
    p.add_argument("--short-only", action="store_true")
    p = sub.add_parser("final")
    p.add_argument("candidates", nargs="+")
    p = sub.add_parser("cases")
    p.add_argument("name")
    p.add_argument("src", type=Path)
    for name in ("gen", "asr"):  # 内部分片 worker
        p = sub.add_parser(name)
        for arg in ("label", "target", "cases_name", "shard"):
            p.add_argument(arg)
    a = ap.parse_args(argv)
    if a.cmd == "stage":
        stage(a.label, a.run_dir, a.gen_workers, a.short_only)
    elif a.cmd == "final":
        final(a.candidates)
    elif a.cmd == "cases":
        print(production_cases(a.name, a.src))
    else:
        {"gen": gen, "asr": asr}[a.cmd](a.label, a.target, a.cases_name, a.shard)


if __name__ == "__main__":
    main()
