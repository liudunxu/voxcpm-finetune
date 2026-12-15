# voxft — VoxCPM 2 多语种微调工作台

基于 [VoxCPM 2](https://github.com/OpenBMB/VoxCPM) 的 LoRA 微调工作台：用一个联合 LoRA 提升泰语、Tagalog/Taglish、印尼语（越南语、英语备料中）的零样本克隆配音质量，按语种分别验收。覆盖数据下载与加工、混合、训练、离线评测、生产口径复评、LoRA 合并与 HuggingFace 同步，带 Gradio 页面（端口 6006）。

- 当前最佳权重：r50（`FrankLiuDundun/voxcpm-finetune-lora`）。配方 r/alpha 64、dropout 0.05、LM+DiT、lr 1e-4、batch 2×8、3 epoch。
- 开发约定与踩坑见 [AGENTS.md](AGENTS.md)，待办见 [TODO.md](TODO.md)，训练记录见 [docs/runs.md](docs/runs.md)。

## 安装

```bash
git clone --recurse-submodules <repo>     # 已克隆：git submodule update --init --recursive
uv sync                                   # Python 3.11；macOS CPU/MPS，Linux CUDA 12.4
uv sync --group qc                        # Whisper 质检、PyAV、泰语切分
cp .env.example .env                      # HF_TOKEN、VOXCPM_BASE_PATH；可选 SWANLAB_API_KEY
uv run voxft-ui                           # 工作台，端口 6006
uv run pytest
```

数据下载、真实音频加工、训练与评测只在 Linux GPU 机执行；本地只做开发与单测。远程 `.env` 把 `VOXFT_DATA_ROOT` / `VOXFT_CKPT_ROOT` / `HF_HOME` 指到大盘，国内默认 `HF_ENDPOINT=https://hf-mirror.com`。

## 结构

依赖只向下：`data → train → infer → eval / review → lora / hub → ui`。

| 路径 | 职责 |
|---|---|
| `src/voxft/data/` | 数据源清单、下载、加工管线（16k / 裁静音 / 3–30s / 质检 / 身份隔离 / 配 ref / 混合）、自备素材导入、MMS-FA 停顿切短段 |
| `src/voxft/train/` | 官方训练配置生成（含候选配方）、预检与启动、SwanLab 桥接、运行记录 |
| `src/voxft/infer.py`、`qc/` | 加载基座/LoRA 合成；声学指标 |
| `src/voxft/eval.py` | 离线评测：CER/WER/疑似漏尾/声学，按语种聚合，盲听会话 |
| `src/voxft/review.py` | 生产口径候选复评：短句筛 → 开发集 → 留出集，判据冻结 |
| `src/voxft/lora/`、`hub/` | LoRA 合并、HuggingFace 上传 |
| `src/voxft/ui/` | Gradio 页面：数据集 / 素材导入 / 训练 / 试听 / 盲听评估 / 模型管理 |
| `scripts/` | 一次性实验接线与小工具；结束的实验脚本不保留 |
| `third_party/VoxCPM/` | 官方仓库 submodule，只读 |

## 工作流

```bash
# 1. 数据：下载 → 加工 → 混合（按有效时长配比；th/tl/id 等权 + 中文 10 + 英文 5）
uv run python -m voxft.data.download --source fleurs_th --max-samples 100
uv run python -m voxft.data.pipeline --source fleurs_th --out fleurs_th_v1
uv run python -m voxft.data.pipeline --mix fleurs_th_v1=28.3 fleurs_tl_v1=28.3 fleurs_id_v1=28.3 aishell3_v1=10 replay_en_v1=5 --out joint_v1
# 自备视频/音轨：切分 → 转写 → 页面试听标注 → 追加
uv run python -m voxft.data.ingest --input ep01.mp4 --append --holdout ep01 --process
# 长朗读句按停顿切成 3–6s 准确短段（贴近配音 cue 长度）
uv run python -m voxft.data.segment align 0/1 --sources fleurs_th --src <eligible.jsonl> --out <新目录>

# 2. 训练：生成配置（默认 r50 配方、3 epoch）→ 预检并打印训练命令
uv run python -m voxft.train.yaml_builder --train <train.jsonl> --val <val.jsonl> --run <name>
uv run python -m voxft.train.launcher configs/<name>.yaml 1

# 3. 评测：同一份多语种 case、base 与 checkpoint 同 seed 对比，看 by_lang
uv run python -m voxft.eval base <ckpt>/latest --lang th --texts-file cases.jsonl --seeds 42 43 44
# 生产口径复评：短句筛 vs 当前最佳，不变差才跑开发集；胜出才用一次留出集
uv run python -m voxft.review stage <label> <run_dir>
uv run python -m voxft.review final <label>

# 4. 发布
uv run python -m voxft.lora.merge --lora-dir <ckpt>/latest --out <merged>
```

## 数据原则

- **质量优先于数量**：只加准确转写的增量；伪标注源先做双 ASR 一致性过滤。已确认或疑似有问题的样本一律从候选剔除并保留排除清单，后续增量继承。
- **保留克隆能力**：30–50% 样本带已验证同说话人 `ref_audio`；身份未知不配 ref，不靠聚类或同名强凑。
- **先隔离再配对**：按身份、会话、原音频的连通组切 train/val，再在集合内配 ref；评测文本不得进训练。
- **长度对齐用途**：配音 cue 多为 1–6s，朗读语料 p50 在 10s 以上，短 cue 出分布是主要失败模式 ⇒ 用停顿切分补准确短段。
- **不用合成语音补量**；许可不明的源不用。各源的许可、规模与取舍见 [docs/corpus_sourcing.md](docs/corpus_sourcing.md)。
- 训练文本保留标点与大小写；控制前缀只用可信标签（中/英文），不从能量或 F0 猜情绪。

原始清单 JSONL 字段：`audio`、`text` 必填；可选 `lang`、`speaker` + `speaker_verified`、`session`、`ref_audio`、`reference_only`、`emotion`/`control_*` + `*_verified`。`en/id/tl` 目标若 ≥5s 且 ≤0.8 词/秒会进 `text_duration_review.jsonl` 待审，核对后在新清单写 `text_duration_review` 审批再加工；`uv run python scripts/incremental_mix.py data/processed/<dataset>` 可只读审计一份混合集。

## 训练配方

默认即 r50：LoRA r/alpha 64、dropout 0.05、`enable_lm` + `enable_dit`、`enable_proj=false`、lr 1e-4、weight decay 0.01、batch 2 × 累积 8、3 epoch、warmup 10%。采样率 16000（VAE 输入），48000 仅推理输出。

`--recipe` 提供相对 r50 只改一处的候选（**均未通过分语种验收，不是默认**）：

| 配方 | 改动 | 依据 |
|---|---|---|
| `rank32` | r/alpha 64 → 32 | VoxCPM2 LoRA 论文报告 r64 在部分语种变差 |
| `mlp` | LoRA 目标层加 `gate/up/down_proj`（注意力 + MLP 全线性层） | 全线性层 LoRA 的通行做法 |

DoRA、LoRA+ 等需要改官方 LoRA 层或优化器分组，推理侧也无法直接加载，未采用。方法调研见 [docs/tts_finetune_deepdive_20261123.md](docs/tts_finetune_deepdive_20261123.md)。

## 验收

- 联合模型，**分语种验收**：任一语种相对基座退化即不通过，不用平均数掩盖。
- 至少 3 个 seed（复评用 5 个相邻 seed），base 与候选同 seed 配对；单 seed 结论不可信。
- 统一 `cfg_value=1.8`、禁用坏例重试；交付 `latest`，不按 val loss 选 checkpoint。
- CER/WER/疑似漏尾只是诊断；自然度、口音、情绪必须由母语者盲听（页面「盲听评估」），未评项标「未验证」。

评测 case 每行 `{"text", "lang", "ref_audio"?, "control"?, "seed"?}`，现有集合说明见 [docs/eval_cases.md](docs/eval_cases.md)，门槛见 [docs/qc_gates.md](docs/qc_gates.md)。
