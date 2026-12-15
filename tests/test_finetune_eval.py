"""不下载权重的训练计划 / LoRA 接线 / 离线验收回归。"""
import json
import sys
from types import SimpleNamespace

import pytest
import yaml

from voxft import eval as evaluation, infer
from voxft.train import yaml_builder as builder
from voxft.train.launcher import preflight


def test_epoch_plan_and_preflight(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "CONFIG_DIR", tmp_path / "configs")
    monkeypatch.setattr(builder, "CHECKPOINT_DIR", tmp_path / "ckpt")
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"fake")
    train = tmp_path / "train.jsonl"
    train.write_text((json.dumps({"audio": str(wav), "text": "test"}) + "\n") * 320)
    val = tmp_path / "val.jsonl"
    val.write_text("")
    config = builder.build_yaml("trial", str(base), str(train), str(val), epochs=1, gpus=2)
    cfg = yaml.safe_load(config.read_text())
    assert cfg["num_iters"] == cfg["max_steps"] == 10 and cfg["warmup_steps"] == 1
    assert cfg["val_manifest"] == "" and cfg["lora"]["enable_dit"] is True
    assert cfg["lora"]["r"] == 64 and cfg["learning_rate"] == 1e-4
    assert all(i.startswith("警告") for i in preflight(config, 2))
    assert any("GPU 数" in i for i in preflight(config, 1))
    with pytest.raises(ValueError):
        builder.steps_for_epochs(str(train), 4)
    with pytest.raises(ValueError, match="training_cfg_rate"):
        builder.build_yaml("bad", str(base), str(train), overrides={"training_cfg_rate": 0.1})
    # 检查第 4 行之后的坏 ref，不再只抽查前三行。
    with train.open("a") as f:
        f.write(json.dumps({"audio": str(wav), "text": "bad ref", "ref_audio": str(wav)}) + "\n")
    assert any("ref 缺少" in i for i in preflight(config, 2))
    (base / "config.json").write_text(json.dumps({"dit_config": {"cfm_config": {"training_cfg_rate": 0}}}))
    assert any("training_cfg_rate=0" in i for i in preflight(config, 2))


def test_plan_records_langs_and_run_name(tmp_path, monkeypatch):
    """联合 run 事后要能反查训了哪些语种；run 名也要带上，否则一堆 lora_0911 分不清。"""
    monkeypatch.setattr(builder, "CONFIG_DIR", tmp_path / "configs")
    monkeypatch.setattr(builder, "CHECKPOINT_DIR", tmp_path / "ckpt")
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"fake")
    train = tmp_path / "train.jsonl"
    rows = ([{"audio": str(wav), "text": "t", "lang": "th"}] * 2
            + [{"audio": str(wav), "text": "t", "lang": lang} for lang in ("tl", "id")]
            + [{"audio": str(wav), "text": "t"}])       # 没标 lang 的行归 unknown，不许吞掉
    train.write_text("".join(json.dumps(r) + "\n" for r in rows))
    config = builder.build_yaml("joint", "", str(train), epochs=1)
    plan = json.loads(config.with_suffix(".plan.json").read_text())
    assert plan["langs"] == {"id": 1, "th": 2, "tl": 1, "unknown": 1}
    assert plan["train_samples"] == 5
    name = builder.default_run_name("lora", str(train))
    assert name.startswith("lora_joint4_") and "/" not in name and name not in ("", ".", "..")
    assert builder.default_run_name("lora").startswith("lora_")   # 没给清单时退回时间戳


def test_lora_load_config_and_ab_toggles(tmp_path, monkeypatch):
    lora = tmp_path / "adapter"
    lora.mkdir()
    (lora / "lora_config.json").write_text(json.dumps({"base_model": "base",
                                                       "lora_config": {"r": 64, "alpha": 64}}))
    seen, toggles = {}, []
    loaded = (["x.lora_A", "x.lora_B"], [])
    fake_model = SimpleNamespace(
        load_lora=lambda path: loaded,
        set_lora_enabled=toggles.append,
        tts_model=SimpleNamespace(named_parameters=lambda: [("x._orig_mod.lora_A", None), ("x._orig_mod.lora_B", None)]))
    monkeypatch.setitem(sys.modules, "voxcpm.model.voxcpm2", SimpleNamespace(LoRAConfig=lambda **kw: kw))
    monkeypatch.setattr(infer, "_MODEL", None)
    monkeypatch.setattr(infer, "_MODEL_KEY", None)
    monkeypatch.setattr(infer, "_import_voxcpm", lambda: SimpleNamespace(
        from_pretrained=lambda base, **kw: seen.update(kw) or fake_model))
    assert infer.get_model("base", str(lora)) is fake_model
    assert seen["lora_config"] == {"r": 64, "alpha": 64}
    generated = []
    def run(model, kwargs):
        generated.append((toggles[-1], dict(kwargs)))
        return f"{toggles[-1]}.wav", 1
    monkeypatch.setattr(infer, "_run", run)
    infer.synthesize_ab("text", "base", str(lora), control="angry")
    assert [x[0] for x in generated] == [False, True]
    assert generated[0][1] == generated[1][1] and not generated[0][1]["retry_badcase"]
    for loaded in (([], []), (["x.lora_A"], []), (["x.lora_A"], ["bad"])):
        monkeypatch.setattr(infer, "_MODEL_KEY", None)
        with pytest.raises(RuntimeError, match="加载不完整"):
            infer.get_model("base", str(lora))


def test_eval_keeps_conditions_thai_marks_and_unique_reports(tmp_path, monkeypatch):
    from voxft.data import pipeline
    monkeypatch.setattr(evaluation, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setattr(evaluation, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "_whisper_model", lambda lang, size: object())
    monkeypatch.setattr(infer, "get_model", lambda *args: object())
    kwargs = []
    monkeypatch.setattr(infer, "_run", lambda model, kw: kwargs.append(kw) or ("fake.wav", 0.1))
    monkeypatch.setattr(evaluation, "_transcribe", lambda *a: "Hindi mo alam na buntis ka?")
    monkeypatch.setattr(evaluation, "_acoustics", lambda *a: {"f0_std_st": 1.0, "audio_sec": 1.0, "chars_per_sec": 5.0, "metallic": False, "low_snr": False, "speaker_sim": 0.9})
    assert evaluation._norm("ก่ ก") == "ก่ก"
    assert evaluation._error_rate("abc", "ac") == 0.5
    assert evaluation._error_rate("", "ab") == 1
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"fake")
    cases = [{"text": "Hindi mo alam na buntis ka?", "lang": "tl", "control": "surprised",
              "ref_audio": str(ref), "ref_lang": "en", "speaker": "female_lead"}]
    report = evaluation.evaluate("base", "th", cases, seeds=[42, 43])
    again = evaluation.evaluate("base", "th", cases, seeds=[42, 43])
    assert report["report_path"] != again["report_path"]
    assert report["report_path"].startswith(str(tmp_path) + "/")
    assert report["mean_cer"] == 0 and report["items"][0]["ref_lang"] == "en"
    assert report["items"][0]["human_review"]["emotion_fit_1_5"] is None
    assert [kw["seed"] for kw in kwargs] == [42, 43, 42, 43]
    assert all(not kw["retry_badcase"] and kw["text"].startswith("(surprised)") for kw in kwargs)


def test_eval_scores_speaker_sim_against_original_clean_ref(tmp_path, monkeypatch):
    """降质 ref 条件：生成用脏 ref（ref_audio），声学指标对原始干净 ref
    （ref_audio_original）计算——衡量「脏参考下保住多少身份」。"""
    from voxft.data import pipeline
    monkeypatch.setattr(evaluation, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setattr(evaluation, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "_whisper_model", lambda lang, size: object())
    monkeypatch.setattr(infer, "get_model", lambda *args: object())
    gen_kwargs = []
    monkeypatch.setattr(infer, "_run", lambda model, kw: gen_kwargs.append(kw) or ("fake.wav", 0.1))
    monkeypatch.setattr(evaluation, "_transcribe", lambda *a: "Saya tidak tahu")
    seen = []
    monkeypatch.setattr(evaluation, "_acoustics",
                        lambda wav, text, ref, cache: seen.append(ref) or {
                            "f0_std_st": 1.0, "audio_sec": 1.0, "chars_per_sec": 5.0,
                            "metallic": False, "low_snr": False, "speaker_sim": 0.9})
    degraded = tmp_path / "degraded.wav"
    degraded.write_bytes(b"fake")
    cases = [{"text": "Saya tidak tahu", "lang": "id",
              "ref_audio": str(degraded), "ref_audio_original": "/orig/clean_ref.wav"}]
    report = evaluation.evaluate("base", "id", cases, seeds=[42])
    assert seen == ["/orig/clean_ref.wav"]
    assert gen_kwargs[0]["reference_wav_path"] == str(degraded)
    assert report["items"][0]["ref_audio_original"] == "/orig/clean_ref.wav"
    # 没有 ref_audio_original 的 case（旧报告口径）行为不变：对 ref_audio 本身打分。
    seen.clear()
    evaluation.evaluate("base", "id", [{"text": "Saya tidak tahu", "lang": "id",
                                        "ref_audio": str(degraded)}], seeds=[42])
    assert seen == [str(degraded)]


def test_eval_shard_and_merge_roundtrip(tmp_path, monkeypatch):
    """分片必须保持原始 case_id（否则合出来的报告跟整跑的基线配不上对），
    各片并集等于整跑、交集为空；merge 重算的聚合必须与整跑一致。"""
    from voxft.data import pipeline
    monkeypatch.setattr(evaluation, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setattr(evaluation, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "_whisper_model", lambda lang, size: object())
    monkeypatch.setattr(infer, "get_model", lambda *args: object())
    monkeypatch.setattr(infer, "_run", lambda model, kw: ("fake.wav", 0.1))
    monkeypatch.setattr(infer, "_resolve_base", lambda b: b or "base-repo")
    monkeypatch.setattr(evaluation, "_transcribe", lambda *a: "Saya tidak tahu")
    monkeypatch.setattr(evaluation, "_acoustics", lambda *a: {
        "f0_std_st": 1.0, "audio_sec": 2.0, "chars_per_sec": 5.0, "metallic": False,
        "low_snr": False, "speaker_sim": 0.9})
    cases = [{"text": "Saya tidak tahu", "lang": "id"} for _ in range(7)]
    full = evaluation.evaluate("base", "id", cases, seeds=[42])
    shards = [evaluation.evaluate("base", "id", cases, seeds=[42], shard=(k, 3))
              for k in range(3)]
    ids = [i["case_id"] for s in shards for i in s["items"]]
    assert sorted(map(int, ids)) == list(range(7))         # 并集全覆盖且 case_id 是原始序号
    assert all(s["shard"] for s in shards) and "shard" not in full
    assert all("_shard" in s["label"] for s in shards)
    merged = evaluation.merge_reports([s["report_path"] for s in shards])
    assert merged["label"] == full["label"]
    assert merged["mean_cer"] == full["mean_cer"]
    assert merged["by_lang"] == full["by_lang"]
    assert len(merged["items"]) == len(full["items"])
    with pytest.raises(ValueError, match="重复"):
        evaluation.merge_reports([shards[0]["report_path"], shards[0]["report_path"]])
    with pytest.raises(ValueError, match="至少"):
        evaluation.merge_reports([shards[0]["report_path"]])
    bad = json.loads((tmp_path / shards[1]["report_path"]).read_text(encoding="utf-8"))
    bad["cfg_value"] = 9.9
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="口径不一致"):
        evaluation.merge_reports([shards[0]["report_path"], str(bad_path)])
    with pytest.raises(ValueError, match="0 <= k < n"):
        evaluation.evaluate("base", "id", cases, seeds=[42], shard=(3, 3))
    with pytest.raises(ValueError, match="没有分到"):
        evaluation.evaluate("base", "id", cases[:1], seeds=[42], shard=(2, 3))


def test_eval_shard_with_string_case_ids(tmp_path, monkeypatch):
    """真实 case 文件（omnivoice_prod*.jsonl）每行自带字符串 case_id（如 th_nat_01）：
    分片必须按文件顺序序号切而不是 int(case_id)，合并排序也要容忍字符串 id。"""
    from voxft.data import pipeline
    monkeypatch.setattr(evaluation, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setattr(evaluation, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "_whisper_model", lambda lang, size: object())
    monkeypatch.setattr(infer, "get_model", lambda *args: object())
    monkeypatch.setattr(infer, "_run", lambda model, kw: ("fake.wav", 0.1))
    monkeypatch.setattr(infer, "_resolve_base", lambda b: b or "base-repo")
    monkeypatch.setattr(evaluation, "_transcribe", lambda *a: "Saya tidak tahu")
    monkeypatch.setattr(evaluation, "_acoustics", lambda *a: {
        "f0_std_st": 1.0, "audio_sec": 2.0, "chars_per_sec": 5.0, "metallic": False,
        "low_snr": False, "speaker_sim": 0.9})
    cases = [{"text": "Saya tidak tahu", "lang": "id", "case_id": f"id_nat_{i:02d}"}
             for i in range(7)]
    seen = []
    full = evaluation.evaluate("base", "id", cases, seeds=[42], progress=seen.append)
    assert len(seen) == 7 and seen[0].startswith("[1/7] id_nat_00 seed=42")
    shards = [evaluation.evaluate("base", "id", cases, seeds=[42], shard=(k, 3))
              for k in range(3)]
    assert sorted(i["case_id"] for s in shards for i in s["items"]) == \
        sorted(i["case_id"] for i in full["items"])
    merged = evaluation.merge_reports([s["report_path"] for s in shards])
    assert merged["mean_cer"] == full["mean_cer"] and len(merged["items"]) == 7
    assert [i["case_id"] for i in merged["items"]] == [f"id_nat_{i:02d}" for i in range(7)]


def test_every_registry_lang_has_eval_channel():
    """加语种时必须同步 SAMPLE_BY_LANG，否则 eval 直接拒绝该语种的 case。"""
    from voxft.data.registry import SOURCES, TARGET_LANGS
    missing = {s.lang for s in SOURCES} - set(evaluation.SAMPLE_BY_LANG)
    assert not missing, f"registry 里有语种没有验收通道: {missing}"
    assert set(TARGET_LANGS) <= set(evaluation.SAMPLE_BY_LANG)
    assert evaluation.AUTO_DETECT_LANGS == {"tl"}
    # id/tl/en 词间有空格 → 词级 WER；vi 音节空格 → 音节级 WER；th 词间无空格只有 CER
    assert set(evaluation.WER_LANGS) == {"tl", "en", "id", "vi"}


def test_eval_computes_cer_and_wer_for_id_and_tl(tmp_path, monkeypatch):
    """id 与 tl 都是词级 WER；tl 走自动语种检测，报告里要如实记 auto_detect_langs。"""
    from voxft.data import pipeline
    monkeypatch.setattr(evaluation, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setattr(evaluation, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "_whisper_model", lambda lang, size: object())
    monkeypatch.setattr(infer, "get_model", lambda *args: object())
    monkeypatch.setattr(infer, "_run", lambda model, kw: ("fake.wav", 0.1))
    monkeypatch.setattr(evaluation, "_acoustics", lambda *a: {"f0_std_st": 1.0, "audio_sec": 1.0, "chars_per_sec": 5.0, "metallic": False, "low_snr": False, "speaker_sim": 0.9})
    for lang, text in (("id", "Saya tidak tahu"), ("tl", "Hindi ko alam")):
        monkeypatch.setattr(evaluation, "_transcribe", lambda *a, text=text: text)
        report = evaluation.evaluate("base", lang, [{"text": text, "lang": lang}])
        item = report["items"][0]
        assert item["cer"] == 0 and item["wer"] == 0, f"{lang} 应算出 CER 与 WER"
        assert report["asr_auto_detect_langs"] == ["tl"]
        assert report["by_lang"][lang]["cases"] == 1
        assert report["by_lang"][lang]["mean_wer"] == 0


def test_gpu_command_uses_absolute_interpreter():
    """命令常被复制到远程非交互 SSH 里 nohup 执行，那里没有激活的 venv；
    裸 python/torchrun 会静默失败成一行 command not found。"""
    import sys
    from pathlib import Path
    from voxft.train.launcher import gpu_command
    cmd = gpu_command("configs/x.yaml", 1)
    assert sys.executable in cmd
    assert " python " not in cmd.replace(sys.executable, "")
    multi = gpu_command("configs/x.yaml", 2)
    assert str(Path(sys.executable).with_name("torchrun")) in multi


def _fake_report(path, label, nats):
    import json
    items = [{"case_id": c, "seed": s, "lang": lang, "text": f"text {c}", "wav": f"/w/{c}_{s}.wav",
              "human_review": {"naturalness_1_5": None, "cutoff": None, "notes": ""}}
             for c, s, lang in nats]
    path.write_text(json.dumps({"target": label, "label": label, "items": items},
                               ensure_ascii=False), encoding="utf-8")


def test_blind_review_pairs_writes_back_to_the_right_report(tmp_path, monkeypatch):
    """盲听的全部价值在于回写时能正确反解甲/乙 → A/B；映射错了汇总就是反的。"""
    from voxft import eval as ev
    monkeypatch.setattr(ev, "EVAL_DIR", tmp_path)
    cases = [("c1", 42, "vi"), ("c2", 42, "th")]
    _fake_report(tmp_path / "a.json", "base", cases)
    _fake_report(tmp_path / "b.json", "lora", cases)

    session = ev.review_session("a.json", "b.json", seed=7)
    assert len(session) == 2
    for p in session:
        assert {p["who_1"], p["who_2"]} == {"a", "b"}          # 甲乙必来自不同报告
        assert p["wav_1"].endswith(".wav") and p["wav_2"].endswith(".wav")
    # 甲乙顺序必须真的随机，否则评分者能靠位置猜出哪个是 checkpoint
    orders = {(p["case_id"], p["who_1"]) for s in (0, 1, 2, 3, 4)
              for p in ev.review_session("a.json", "b.json", seed=s)}
    assert len({w for _, w in orders}) == 2

    # 按 who_1/who_2 反解打分：给「甲」打 5 分、「乙」打 2 分
    ratings = {ev.review_key(p): {"s1": {"naturalness_1_5": 5, "cutoff": True},
                                  "s2": {"naturalness_1_5": 2, "notes": "数字念错"}}
               for p in session}
    out = ev.save_reviews("a.json", "b.json", session, ratings)
    assert out["rated"] == 2

    import json
    docs = {n: json.loads((tmp_path / f"{n}.json").read_text(encoding="utf-8"))
            for n in ("a", "b")}
    for p in session:
        for slot in ("1", "2"):
            who = p[f"who_{slot}"]
            it = next(i for i in docs[who]["items"]
                      if i["case_id"] == p["case_id"] and i["seed"] == p["seed"])
            want = 5 if slot == "1" else 2
            assert it["human_review"]["naturalness_1_5"] == want, (who, slot)
            assert it["human_review"]["paired_report"] == ("b.json" if who == "a" else "a.json")

    # 甲=5 乙=2 且甲乙各来自一份报告，所以每个语种的 A/B 均值必然一个是 5 一个是 2
    assert set(out["by_lang"]) == {"vi", "th"}
    for v in out["by_lang"].values():
        assert {v["mean_naturalness_a"], v["mean_naturalness_b"]} == {2.0, 5.0}
    assert sum(v["win"] + v["tie"] + v["loss"] for v in out["by_lang"].values()) == 2


def test_review_session_rejects_mismatched_reports(tmp_path, monkeypatch):
    from voxft import eval as ev
    monkeypatch.setattr(ev, "EVAL_DIR", tmp_path)
    _fake_report(tmp_path / "a.json", "base", [("c1", 42, "vi")])
    _fake_report(tmp_path / "b.json", "lora", [("cX", 99, "vi")])
    import pytest
    with pytest.raises(ValueError, match="配不出任何"):
        ev.review_session("a.json", "b.json")


def test_review_guards_conditions_missing_pairs_and_stale_writeback(tmp_path, monkeypatch):
    import json
    from copy import deepcopy
    from voxft import eval as ev

    monkeypatch.setattr(ev, "EVAL_DIR", tmp_path)
    cases = [("c1", 42, "vi"), ("c2", 42, "th")]
    for name in ("a", "b", "replacement"):
        _fake_report(tmp_path / f"{name}.json", name, cases)
    original = json.loads((tmp_path / "b.json").read_text())
    for field, value in (("text", "other"), ("lang", "ms"), ("ref_audio", "/other.wav"),
                         ("control", "angry"), ("numeric", False)):
        invalid = deepcopy(original)
        invalid["items"][0][field] = value
        (tmp_path / "b.json").write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="条件不一致"):
            ev.review_session("a.json", "b.json")
    for rows in (original["items"][:1], original["items"] + original["items"][:1]):
        (tmp_path / "b.json").write_text(json.dumps({**original, "items": rows}))
        with pytest.raises(ValueError):
            ev.review_session("a.json", "b.json")
    (tmp_path / "b.json").write_text(json.dumps({**original, "cfg_value": 1.6}))
    session = ev.review_session("a.json", "b.json")
    replacement = deepcopy(original)
    replacement["items"][0]["wav"] = "/new_take.wav"
    (tmp_path / "replacement.json").write_text(json.dumps(replacement))
    before = {path: path.read_bytes() for path in tmp_path.glob("*.json")}
    with pytest.raises(ValueError, match="会话不符"):
        ev.save_reviews("a.json", "replacement.json", session, {})
    with pytest.raises(ValueError, match="重复"):
        ev.save_reviews("a.json", "b.json", session + session[:1], {})
    assert all(path.read_bytes() == contents for path, contents in before.items())


def test_regressed_splits_red_line_from_noise():
    """每语种只有十几条样本，一个字符就能让均值动 0.002-0.003；
    阈值太紧会让红线每轮都触发，等于没有红线。"""
    from voxft.train.runlog import _regressed
    base = {"by_lang": {"vi": {"mean_cer": 0.07}, "ms": {"mean_cer": 0.085},
                        "th": {"mean_cer": 0.03}, "tl": {"mean_cer": 0.12}}}
    ck = {"label": "ckpt", "by_lang": {"vi": {"mean_cer": 0.53}, "ms": {"mean_cer": 0.0854},
                                       "th": {"mean_cer": 0.02}, "tl": {"mean_cer": 0.12}}}
    out = _regressed([base, ck])["ckpt"]
    assert out["red"] == ["vi 0.0700→0.5300"]
    assert out["noise"] == ["ms 0.0850→0.0854"]   # th 改善、tl 持平，都不该出现
    assert _regressed([base]) == {}


def test_eval_aggregates_duration_and_spectral_metrics(tmp_path, monkeypatch):
    """时长/频谱聚合是 runlog 时长类门禁的输入，缺了键门禁会全部静默跳过。"""
    from voxft.data import pipeline
    monkeypatch.setattr(evaluation, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "_whisper_model", lambda lang, size: object())
    monkeypatch.setattr(infer, "get_model", lambda *args: object())
    monkeypatch.setattr(infer, "_run", lambda model, kw: ("fake.wav", 0.1))
    monkeypatch.setattr(evaluation, "_transcribe", lambda *a: "Saya tidak tahu")
    monkeypatch.setattr(evaluation, "_acoustics", lambda *a: {
        "f0_std_st": 1.0, "audio_sec": 2.0, "chars_per_sec": 5.0, "metallic": False,
        "low_snr": False, "speaker_sim": 0.9, "speech_ratio": 0.9,
        "head_silence_sec": 0.1, "tail_silence_sec": 0.2,
        "spectral_rolloff_99": 7300.0, "band_ratio_2_8k": 0.16})
    report = evaluation.evaluate("base", "id", [{"text": "Saya tidak tahu", "lang": "id"}],
                                 seeds=[42, 43])
    assert report["mean_audio_sec"] == 2.0
    assert report["mean_audio_sec_non_numeric"] == 2.0
    assert report["by_lang"]["id"]["mean_audio_sec_non_numeric"] == 2.0
    assert report["mean_head_silence"] == 0.1
    assert report["mean_tail_silence"] == 0.2
    assert report["p90_tail_silence"] == 0.2
    assert report["mean_spectral_rolloff_99"] == 7300.0
    assert report["mean_band_ratio_2_8k"] == 0.16
    assert report["by_lang"]["id"]["p90_tail_silence"] == 0.2
    assert report["by_lang"]["id"]["mean_head_silence"] == 0.1


def _dur_report(label, *, audio=2.0, cer_nn=0.003, tail_p90=0.10, speech=0.94,
                lang=None, **lang_vals):
    """最小伪报告：top-level + 可选单语种 by_lang 的时长类聚合键。"""
    r = {"label": label, "mean_audio_sec": audio, "mean_audio_sec_non_numeric": audio,
         "mean_cer_non_numeric": cer_nn,
         "p90_tail_silence": tail_p90, "mean_speech_ratio": speech, "by_lang": {}}
    if lang:
        r["by_lang"][lang] = {"mean_audio_sec": lang_vals.get("audio", audio),
                              "mean_audio_sec_non_numeric": lang_vals.get("audio", audio),
                              "mean_cer_non_numeric": lang_vals.get("cer_nn", cer_nn),
                              "p90_tail_silence": lang_vals.get("tail_p90", tail_p90),
                              "mean_speech_ratio": lang_vals.get("speech", speech)}
    return r


def test_duration_gates_flag_the_r2_failure_shape():
    """r2 实测形态：总时长 +12.3% 而 CER 没变、尾静音 0.084→0.292（p90 0.42）、
    speech_ratio 0.94→0.84——三条门禁 overall 与 by_lang 都必须触发。"""
    from voxft.train import runlog
    base = _dur_report("base", lang="ms")
    ck = _dur_report("ck", audio=2.25, tail_p90=0.42, speech=0.84, lang="ms")
    out = runlog._duration_gates([base, ck])["ck"]
    assert any(s.startswith("overall") for s in out["duration_inflation"])
    assert any(s.startswith("ms") for s in out["duration_inflation"])
    assert any(s.startswith("overall") for s in out["tail_silence"])
    assert any(s.startswith("ms") for s in out["tail_silence"])
    assert any(s.startswith("overall") for s in out["speech_ratio"])
    assert any(s.startswith("ms") for s in out["speech_ratio"])


def test_duration_gates_stay_quiet_when_content_also_changed():
    """变长 12% 但 CER 也变差了 → 不是「变长但内容没变」，duration_inflation 不触发；
    涨幅正好 10%、speech_ratio 正好降 0.05 也都在门槛上不触发（严格大于）。"""
    from voxft.train import runlog
    base = _dur_report("base")
    worse = _dur_report("w", audio=2.25, cer_nn=0.05, tail_p90=0.15, speech=0.90)
    out = runlog._duration_gates([base, worse])["w"]
    assert out["duration_inflation"] == [] and out["tail_silence"] == []
    assert out["speech_ratio"] == []
    edge = _dur_report("e", audio=2.2, tail_p90=0.20, speech=0.89)
    out = runlog._duration_gates([base, edge])["e"]
    assert all(not v for v in out.values())


def test_duration_gates_skip_old_reports_without_the_fields():
    """旧报告没有时长聚合字段：跳过不误报。但 tail_silence 的 0.5s 绝对上限只依赖
    checkpoint 自己，base 缺字段时仍生效（对齐官方训练数据尾静音上限）。"""
    from voxft.train import runlog
    old = {"label": "old", "mean_cer": 0.08, "by_lang": {"vi": {"mean_cer": 0.07}}}
    new = {"label": "new", "mean_cer": 0.08, "by_lang": {"vi": {"mean_cer": 0.07}}}
    assert all(not v for v in runlog._duration_gates([old, new])["new"].values())
    ck = {"label": "ck", "p90_tail_silence": 0.6, "by_lang": {}}
    assert runlog._duration_gates([old, ck])["ck"]["tail_silence"]
    assert runlog._duration_gates([old]) == {}


def test_metric_gates_respect_decimal_boundaries():
    from voxft.train import runlog

    for baseline_tail, candidate_tail in ((0.18, 0.28), (0.20, 0.30)):
        base = _dur_report("base", audio=6, tail_p90=baseline_tail, speech=0.9, lang="ms")
        edge = _dur_report("edge", audio=6.6, tail_p90=candidate_tail, speech=0.85, lang="ms")
        assert all(not rows for rows in runlog._duration_gates([base, edge])["edge"].values())
        beyond = _dur_report("beyond", audio=6.6001, tail_p90=candidate_tail + 0.0001,
                             speech=0.8499, lang="ms")
        assert all(len(rows) == 2 for rows in runlog._duration_gates([base, beyond])["beyond"].values())
    base = _dur_report("base", cer_nn=0.03)
    for candidate_cer, should_flag in ((0.04, True), (0.0401, False), (float("nan"), False)):
        candidate = _dur_report("candidate", audio=2.3, cer_nn=candidate_cer)
        assert bool(runlog._duration_gates([base, candidate])["candidate"]["duration_inflation"]) == should_flag
    base = {"label": "base", "by_lang": {"th": {"mean_cer": 0.15}}}
    for candidate_cer, should_flag in ((0.1999, False), (0.20, False), (0.2001, True)):
        candidate = {"label": "candidate", "by_lang": {"th": {"mean_cer": candidate_cer}}}
        assert bool(runlog._regressed([base, candidate])["candidate"]["red"]) == should_flag


def test_runlog_puts_newest_record_first(tmp_path, monkeypatch):
    """读运行记录和写周报都是从上往下读最新的；追加到末尾就得每次翻到底。"""
    from voxft.train import runlog
    monkeypatch.setattr(runlog, "RUNLOG", tmp_path / "runs.md")
    monkeypatch.setattr(runlog, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(runlog, "CHECKPOINT_DIR", tmp_path)
    for run in ("run_a", "run_b"):  # 记录生成要求配置在场：缺配置时不允许推断超参
        (tmp_path / f"{run}.yaml").write_text(
            yaml.safe_dump({"pretrained_path": "/base", "train_manifest": "", "num_iters": 10}),
            encoding="utf-8")
    runlog.append_record("run_a", [], verdict="第一轮")
    runlog.append_record("run_b", [], verdict="第二轮")
    text = (tmp_path / "runs.md").read_text(encoding="utf-8")
    assert text.startswith("# 微调运行记录")
    assert text.index("## run_b") < text.index("## run_a")
    assert text.count("# 微调运行记录") == 1        # 表头不能被重复写进去
    assert "第一轮" in text and "第二轮" in text      # 旧记录不能丢


def test_blind_regression_needs_a_margin_not_a_single_loss():
    """实测 id 拿到 0胜/14平/1负、zh 拿到 0胜/2平/1负，按「负 > 胜」两条都算退化，
    但那只是一两条听感波动。红线喊多了就等于没有红线。"""
    from voxft import eval as ev
    monkey = ev.BLIND_LOSS_MARGIN, ev.BLIND_MIN_LOSSES
    assert monkey == (2, 3)

    def verdict(win, tie, loss):
        return (loss - win >= ev.BLIND_LOSS_MARGIN and loss >= ev.BLIND_MIN_LOSSES)

    assert verdict(0, 14, 1) is False      # id：单条差异，不算
    assert verdict(0, 2, 1) is False       # zh：样本更少，更不算
    assert verdict(2, 11, 2) is False      # ms：胜负持平
    assert verdict(0, 12, 3) is True       # 3 负 0 胜，差值 3 >= 2，算
    assert verdict(1, 10, 4) is True       # 4 负 1 胜，差值 3 >= 2，算
    assert verdict(0, 10, 2) is False      # 差值够但负不足 3 条


def test_is_numeric_catches_thai_number_words():
    """泰文数字词同样会被 Whisper 归一成阿拉伯数字，必须与 \d 一样进 numeric 档；
    显式 numeric 标记优先于一切自动检测。"""
    assert evaluation._is_numeric({"text": "ค่าเข้าชมห้าสิบบาท"}) is True
    assert evaluation._is_numeric({"text": "แถวสองแถวหนึ่ง"}) is True
    assert evaluation._is_numeric({"text": "ลดลงสามสิบเปอร์เซนต์"}) is True
    assert evaluation._is_numeric({"text": "สวัสดีครับวันนี้อากาศดีมาก"}) is False
    assert evaluation._is_numeric({"text": "Terkima kasih banyak"}) is False
    assert evaluation._is_numeric({"text": "อากาศดี", "numeric": True}) is True
    assert evaluation._is_numeric({"text": "ห้าคน", "numeric": False}) is False


def test_eval_per_case_cfg_and_steps_override(tmp_path, monkeypatch):
    """生产按参考时长自适应 steps：case 级 cfg_value/inference_timesteps 覆盖全局并记录有效值。"""
    from voxft.data import pipeline
    monkeypatch.setattr(evaluation, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setattr(evaluation, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "_whisper_model", lambda lang, size: object())
    monkeypatch.setattr(infer, "get_model", lambda *args: object())
    kwargs = []
    monkeypatch.setattr(infer, "_run", lambda model, kw: kwargs.append(kw) or ("fake.wav", 0.1))
    monkeypatch.setattr(evaluation, "_transcribe", lambda *a: "Sige")
    monkeypatch.setattr(evaluation, "_acoustics", lambda *a: {"f0_std_st": 1.0, "audio_sec": 1.0, "chars_per_sec": 5.0, "metallic": False, "low_snr": False, "speaker_sim": 0.9})
    cases = [{"text": "Sige!", "lang": "tl", "inference_timesteps": 28},
             {"text": "Sige!", "lang": "tl"}]
    report = evaluation.evaluate("base", "tl", cases, seeds=[42], cfg_value=1.8,
                                 inference_timesteps=24)
    assert [kw["inference_timesteps"] for kw in kwargs] == [28, 24]
    assert all(kw["cfg_value"] == 1.8 for kw in kwargs)
    assert [i["effective_inference_timesteps"] for i in report["items"]] == [28, 24]


def test_recipe_changes_only_its_lora_fields(monkeypatch, tmp_path):
    import yaml
    from voxft.train import yaml_builder as builder
    monkeypatch.setattr(builder, "CONFIG_DIR", tmp_path)
    train = tmp_path / "train.jsonl"
    train.write_text('{"audio": "a.wav", "text": "x", "lang": "th"}\n', encoding="utf-8")
    load = lambda name, **kw: yaml.safe_load(builder.build_yaml(name, "", str(train), **kw).read_text())
    base, mlp, r32 = load("a"), load("b", recipe="mlp"), load("c", recipe="rank32")
    assert "target_modules_lm" not in base["lora"] and base["lora"]["r"] == 64
    assert mlp["lora"]["target_modules_dit"][-3:] == ["gate_proj", "up_proj", "down_proj"]
    assert (r32["lora"]["r"], r32["lora"]["alpha"]) == (32, 32)
    for other in (mlp, r32):
        assert {k: v for k, v in other.items() if k not in ("lora", "save_path", "tensorboard")} == \
               {k: v for k, v in base.items() if k not in ("lora", "save_path", "tensorboard")}
