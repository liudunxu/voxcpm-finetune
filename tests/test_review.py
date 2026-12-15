import json

from voxft import review


def _item(case, seed, lang="th", cer=0.0, sec=1.0, hyp="x"):
    return {"case_id": case, "seed": seed, "lang": lang, "cer": cer, "audio_sec": sec, "hyp": hyp}


def test_frozen_severe_rules_and_sign_test():
    base = {(l, s): _item(l, s, l) for l in review.LANGS for s in range(6)}
    cand = {(l, s): _item(l, s, l, cer=0.6) for l in review.LANGS for s in range(6)}  # short rule: cer > 0.5
    reports = {"base": base, "cand": cand}
    flags = review.severe_flags(reports, "short")
    assert not any(f["severe"] for f in flags["base"].values())
    assert all(f["severe"] for f in flags["cand"].values())
    assert not any(f["severe"] for f in review.severe_flags({"cand": {("c", 0): _item("c", 0, cer=0.4)}}, "short")["cand"].values())
    th = review.compare(reports, flags, "cand", "short")["th"]
    assert (th["new"], th["fixed"], th["worse"], th["better"]) == (6, 0, True, False)
    assert th["p_worse"] == round(1 / 64, 4) and review.sign_p_one_sided(0, 0) == 1.0
    assert review.verdict([{"th": th}]) == {"pass": False, "any_worse": True, "any_better": False}


def test_worker_argv_round_trips_through_cli(monkeypatch, tmp_path):
    monkeypatch.setattr(review, "ROOT", tmp_path)
    spawned, called = [], []

    class Popen:
        def __init__(self, argv, **kw):
            spawned.append(argv)
    monkeypatch.setattr(review.subprocess, "Popen", Popen)
    monkeypatch.setitem(review.MODELS, "r99", "/ckpt/latest")
    review._worker("gen", "r99", "short", 1, 6, 2)
    monkeypatch.setattr(review, "gen", lambda *a: called.append(a))
    review.main(spawned[0][spawned[0].index("voxft.review") + 1:])
    assert called == [("r99", "/ckpt/latest", "short", "1/6")]


def test_stage_registers_candidate_and_stops_on_worse_language(monkeypatch, tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "train.done.json").write_text("{}")
    monkeypatch.setattr(review, "ROOT", tmp_path)
    monkeypatch.setattr(review, "MODELS", dict(review.MODELS))
    ran = []
    monkeypatch.setattr(review, "run_cases", lambda cases, labels: ran.append((cases, labels)))
    for label in review.POOL + ["r99"]:
        items = [_item(f"{lang}_c", s, lang, cer=0.9 if label == "r99" else 0.0) for lang in review.LANGS for s in range(6)]
        report = tmp_path / f"short_{label}.json"
        report.write_text(json.dumps({"items": items}))
        (tmp_path / f"done_short_{label}.json").write_text(json.dumps({"report": str(report), "v2": True}))
    result = review.stage("r99", run)
    assert review.MODELS["r99"] == str(run / "checkpoint/latest")
    assert sorted(result["screen_worse"]) == sorted(review.LANGS) and "dev_vs_r50" not in result
    assert ran == [(["short"], ["r99"])]  # no dev generation after a failed screen
    assert json.loads((run / "r99_stage.json").read_text())["screen_worse"]
