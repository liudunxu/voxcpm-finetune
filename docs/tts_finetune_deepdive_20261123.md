# 开源 TTS 微调方法深挖：东南亚语种社区微调、停止/幻觉对齐、官方微调配方（2026-11-23，持续补充至 2026-11-30）

## 结论与边界

接续 [tts_finetune_deepdive_20261123.md](tts_finetune_deepdive_20261123.md) 与
[tts_finetune_deepdive_20261123.md](tts_finetune_deepdive_20261123.md)，不重复已覆盖的 MOSS / IndexTTS /
CosyVoice / Qwen3 / Ming / Confucius4 / k2-fsa OmniVoice / dots / LongCat / Chatterbox / Dia / CSM / OuteTTS。
本次为联网静态调研 + 本地源码核对，**未训练、未生成音频、未改生产**。
2026-11-25 增补 FireRedTTS3（§8）与 Microsoft VibeVoice（§9）：重点是语义表征、身份/语言条件、
结构化声学计划及长上下文的迁移边界，不改变前述实验排序，也不新增训练轮。
2026-11-30 增补 Sophon-Realtime / tag-tts（§10）：补充 on-policy 候选组、硬约束偏好、裁判校准与回放设计；
Sophon 思考器微调不属于发声模型训练，仍不新增训练轮。

新增最值得做的三件事（按成本排序，均为待验证假设）：

1. **解码期停止诊断（零训练）**：VoxCPM2 停止判定是 `stop_head(...).argmax()`（=固定 p_stop>0.5，未校准），
   上限 `max_len = min(text_len × retry_badcase_ratio_threshold + 10, max_len)`
   （`third_party/VoxCPM/src/voxcpm/model/voxcpm2.py:654`、`:1113`）。LoRA 改了 LM 隐状态而 stop 头冻结，
   **「stop 头在 LoRA 后失准」是推断未验证**。先在已知坏例（短 cue 跑飞、句末专名重复）上逐 patch 记录 p_stop 轨迹，
   区分「p_stop 始终起不来」与「有峰值但 <0.5 被漏掉」，再决定是否做阈值/长度先验实验。
2. **在 VoxCPM2 本体上已有 RL 先例：LoCA**（arXiv [2610.28035](https://arxiv.org/abs/2610.28035)，2026-10-20，已核摘要）。
   以 ASR 对齐定位内容错误区间、把句级 advantage 分配到声学帧，加正/负阈值防漂移；摘要报告多语 CV3 子集
   内容错误相对预训练 VoxCPM2 **−20.5%**、相对 GROW −14.3%。其前身 GROW（[2608.03215](https://arxiv.org/abs/2608.03215)，
   DiTAR 上 WER 2.016→1.558、SIM .676→.715，已核摘要）直接在 flow-matching 回归上做组相对 advantage 加权 + W2 约束，
   **不需要离散似然、不需要 ODE→SDE**——这是此前文档判定「RL 当前不适用连续 latent」的反例，结论需修正为
   「有可行路线，但仍排在数据主线之后」。
3. **短句失败是跨架构普遍问题，没有现成模型解决**：viXTTS（<10 词差、句尾怪音）、F5-TTS
   [#460](https://github.com/SWivid/F5-TTS/issues/460)（≤5 词丢首词/噪声）均有记录 ⇒ 继续「准确转写短片段 + 短句回归集」主线，
   不期待换模型或换配方自动解决。

## 1. 东南亚语种社区/厂商微调（逐条见原文链接）

| 模型 | 数据 / 做法 | 已知问题 | 许可 |
|---|---|---|---|
| [F5-TTS-THAI](https://huggingface.co/VIZINTZOR/F5-TTS-THAI)（[repo](https://github.com/VYNCX/F5-TTS-THAI)） | CV th ~160h + Porjai ~300h + CV-EN ~40h；v2 改 IPA 前端 | v1 漏词/重复，v2 改善但仍有错读；非泰语参考需泰文音译 ref_text | CC-BY-4.0 / MIT |
| [F5-TTS-Vietnamese-ViVoice](https://huggingface.co/hynt/F5-TTS-Vietnamese-ViVoice) | viVoice+VLSP 1000h；ASR 过滤坏转写、demucs 去 BGM、剔 <1s/>30s | 无指标 | NC-SA |
| [viVoice 数据集](https://huggingface.co/datasets/capleaf/viVoice) | 句边界切分、去多余静音；人工抽 1000 条估转写错误率 1.8% | — | NC-SA |
| [viXTTS](https://huggingface.co/capleaf/viXTTS) | XTTS-v2 续训 + 扩 tokenizer | **<10 词不稳定、句尾怪音** | CPML |
| [XTTSv2 新语种微调](https://github.com/anhnh2002/XTTSv2-Finetuning-for-New-Languages) | 扩词表 2000；GPT 全量 lr 5e-6 | **原文：微调 HiFiGAN 解码器反而变差** | 未写 |
| [zalopay/vietnamese-tts](https://huggingface.co/zalopay/vietnamese-tts) | F5 微调，200+h | 人名/生僻词差 | CC-BY-4.0 |
| [F5 印尼语 v1](https://huggingface.co/Eempostor/F5-TTS-INDO-FINETUNE)/[v2](https://huggingface.co/Eempostor/F5-TTS-INDO-FINETUNE-V2) | 新闻 43h / YouTube 132h | 情绪/音色匹配差、长文幻觉 | NC |
| [Vesper 印尼语 F5](https://github.com/happyvictor-Vesper/F5_TTS-finetuned-for-Indonesian) | id-tts-v2 ~67h（+INESCO 3h） | ref_text 不符或语种不符即出错 | NC |
| Tagalog | 未找到克隆型社区微调；只有单说话人 [mms-tts-tgl](https://huggingface.co/facebook/mms-tts-tgl) | — | — |

可借鉴：
- **转写准确度优先**（hynt ASR 过滤、viVoice 人工抽检估错误率）与 r53 教训一致。补一条可操作做法：
  双 ASR 一致过滤后**人工抽检约 1000 条估转写错误率**再入库；th 第二 ASR 可选 typhoon-whisper，vi 可选 PhoWhisper（均待核许可与接入成本）。
- 句边界切分 + 去多余静音 = 现行 MMS-FA 停顿切分 + 尾静音上限，vi 备料直接复用；**尾静音裁切不得裁到最后一个词**（F5 [#1207](https://github.com/SWivid/F5-TTS/issues/1207) 的 ref/text 失配教训）。
- 冻结声学解码器（XTTS 实测微调 HiFiGAN 变差）与现行冻结 AudioVAE 一致，维持。
- 「短句加句末标点更稳」（#460 的 "No..."）仅网友个案，可作推理侧 ≥3 seed 小诊断，不改生产文本。

不可借鉴：扩词表/IPA 前端（VoxCPM2 对 th/tl/id 0 UNK，改前端即改预训练分布；F5-THAI v1→v2 是用发音换重复）；
F5 的 speed/总时长参数（NAR 显式时长，VoxCPM2 无对应）；XTTS repetition_penalty（离散 token）；
全量微调超参；NC 数据源；合成语音阶段（[2609.25951](https://arxiv.org/abs/2609.25951)、[Wayu-Paxa 2609.03502](https://arxiv.org/abs/2609.03502)，仅核摘要）。

## 2. 停止 / 幻觉 / 重复的对齐方法

| 方法 | 需要 | 报告效果（来源） | 对 VoxCPM2+LoRA |
|---|---|---|---|
| **LoCA** | ASR 奖励 + 对齐 | CV3 内容错误 −20.5%（[2610.28035](https://arxiv.org/abs/2610.28035)，全文已核，见下） | **已在 VoxCPM2 上做过**；冻结 stop 头，改善内容不直接修停止 |
| **GROW** | ASR/SIM 奖励 | WER 2.016→1.558（[2608.03215](https://arxiv.org/abs/2608.03215)） | 适配连续 latent，可 LoRA 小实验 |
| FlowTTS-GRPO | ODE→SDE | F5 hard CER 9.00→7.86，LoRA r32（[2606.23190](https://arxiv.org/html/2606.23190v1)，未核） | 成本高；指出只 RL 声学侧可懂度不升 ⇒ 须覆盖 LM |
| Koel-TTS 偏好对 | 多候选 + CER/SSIM Pareto 选对 | DPO unseen CER 2.56→0.62（[2502.05236](https://arxiv.org/html/2502.05236v1)，未核） | 选对规则可借（**chosen 用真实录音会退化**）；DPO 本身需离散似然 |
| Llasa verifier 重排 | 多候选 + ASR | test-hard WER 11.09→4.38（[2502.04128](https://arxiv.org/html/2502.04128)，未核） | 零训练；与 DIS 现有共享预算重试同类，不新增 |
| VALL-E 2 RAS | 离散分布 | 无单独消融（[2406.05370](https://arxiv.org/html/2406.05370v1)） | 仅借「重复检测」做触发器 |
| MELLE stop 正样本加权 | — | （[2407.08551](https://arxiv.org/html/2407.08551v2)） | 已试 stop 权重 1→2 无效（r41）；不再试 |
| Koel 注意力先验 / ELLA-V / RALL-E / F5R / DMOSpeech2 / SALAD | cross-attn、音素交错、时长预测器或语义 token | — | 需改架构，不做 |

**LoCA 全文核对**（Table 6 等）：冻结 AudioVAE、patch encoder 与 **stop head**；未说明 LoRA 还是全量、训练哪些模块；
数据为 Emilia 5 万条（zh/en/de/fr/ja/ko），组大小 8，lr 2e-6、warmup 50、wd 0、梯度裁剪 0.5，曲线至 2000 步；**单训练 seed**；
奖励 = exp(−2.5·Qwen3-ASR 错误率) + 0.5×声纹（组内标准化）；严重失败 SFR = 错误率>0.5 / 全静音 / 撞长度上限 / 生成错误 /
尾静音≥1.2s / 内部静音≥1.5s。分语种错误率 base→LoCA：zh 3.996→3.238、en 5.193→4.507、de 5.551→3.878、es 4.571→3.608、
fr 10.657→9.027、it 5.023→3.731、ru 6.219→4.723、hard-zh 9.952→7.186、hard-en 7.665→7.143。**无 th/id/tl/vi 结果，不报告时长/多读效应，
未发布代码**。⇒ 复现需自写 rollout + ASR 对齐 + 帧级 advantage 回归，工程量为「一个小项目」，不是改配置。

## 3. 上游 VoxCPM 进展（本地 `git fetch` 核对）

submodule 钉 `f772e49`，上游 main `300e426` 领先 13 提交，**全部是工程项，无新训练方法**：数据预处理提速
（`preprocessing_num_workers`、rank0 先建缓存）、相对音频路径按清单目录解析、HF Hub 自动下载、WebUI i18n。
bump 风险一条：新版 `_manifest_features` **按首行推断清单 schema**，若字段首行为 null 或跨行类型不一致可能加载失败；
本项目清单为绝对路径（`pipeline.py:904`），相对路径改动无影响。bump 前用现行 r50 清单跑一次加载冒烟。

## 4. 官方/其他模型微调配方

### 4.1 VoxCPM2 官方与第三方（最相关）

- 官方 [finetune 文档](https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html) / [FAQ](https://voxcpm.readthedocs.io/en/latest/finetuning/faq.html) /
  [openbmb.cn](https://openbmb.cn/docs/en/guides/voxcpm/voxcpm-2/finetune)：LoRA lr 1e-4、r32/64、alpha r 或 2r；单说话人 1–3 epoch、
  更多常变差；**新语言**才需 500h+ 全量并混 10–20% 中英。th/tl/id/vi/en 均在官方 30 语内 ⇒ 本项目属「风格/领域」档，与现行 LoRA 路线一致。
  FAQ 自认 val loss 不能代表听感，应以推理挑 checkpoint（与本项目结论一致）。
- 上游 issue 与本项目风险同形：[#357](https://github.com/OpenBMB/VoxCPM/issues/357) 基座单词句（"Tak."）幻读多余音节——
  **短 cue 多读是基座固有**，不是 LoRA 引入；[#352](https://github.com/OpenBMB/VoxCPM/issues/352) **越南语偶发读完停不下来、尾部胡言**——
  vi 回归目标语种后须进短句/句末回归集；[#169](https://github.com/OpenBMB/VoxCPM/issues/169) 阿拉伯语全量微调后「给 prompt 时无视文本」；
  [#306](https://github.com/OpenBMB/VoxCPM/issues/306) 加泰罗尼亚语 ref 100% 仍被西语口音覆盖，无结论。
- **[arXiv 2606.26618](https://arxiv.org/abs/2606.26618)（v2 2026-09-24，已核摘要）**：VoxCPM2 单 LoRA 联合训 Khmer+韩语 25.5h，
  Khmer（基座不支持）MOS 3.85→4.23（r64，p<.001）；**韩语（基座已支持）无显著收益，且摘要称「高 rank 甚至伤害质量」**。
  **全文已核（Table III/IV）**：韩语 MOS base 3.65 / r8 3.73 / r16 3.71 / r32 3.76（p=.49）/ **r64 3.48（p=.02 显著变差）** / r128 3.54；
  Khmer r32 4.03 / r64 4.23 / r128 4.08；韩语发音分 r32 最高。**但迁移要打折**：其配置为 α=2r（LoRA 缩放是本项目 α=r 的 2 倍）、
  10k 步 × batch 16 ≈ 8 epoch（本项目 3 epoch）、无 replay、评审一致性低（Krippendorff α .26/.31）——韩语 r64 退化与过训/缩放混杂，
  且 r32 对韩语也无显著收益。⇒ r32 vs r64 仍值得在新口径下测（旧 r32 那轮被已证伪的首例即停门判退，不构成证据），但先验强度只算中等。
  另：其 val loss 最低 rank 与 MOS 最佳不一致，再次说明不以 val loss 选。

### 4.2 其他模型

| 模型 | 官方微调 | 可借之处 |
|---|---|---|
| Fish Speech（[S2 beta 文档快照](https://github.com/fishaudio/fish-speech/blob/3578e4e7099ee85464756dab27a3af86b5a21331/docs/en/finetune.md)） | LoRA r8/α16、lr 1e-4、只训 LLAMA；main 已删文档 | **不推荐在 RL 后训练模型上再微调**（分布偏移）——若将来做 LoCA 式 RL，顺序应是 SFT→RL，RL 后不再 SFT |
| Orpheus（[config](https://github.com/canopyai/Orpheus-TTS/blob/main/finetune/config.yaml)） | 全参 lr 5e-5、1 epoch；每说话人约 300 条 | 遗忘多发生在早期 —— 与 replay 纪律一致，无新动作 |
| ZipVoice（[run_finetune.sh](https://github.com/k2-fsa/ZipVoice/blob/master/egs/zipvoice/run_finetune.sh)） | 全量 lr 1e-4、10k 步 | **训练样本时长上限取数据 99 分位** —— 见下「时长上限」臂 |
| Kani-TTS（[pipeline](https://github.com/nineninesix-ai/KaniTTS-Finetune-pipeline)） | LoRA r16、rsLoRA、`max_duration_sec` 12 | 同上时长上限思路 |
| UtterTune（[2508.09767](https://arxiv.org/html/2508.09767v1)） | **LoRA 只挂 LM 注意力**，日语重音 .472→.975，CER 略升 | 「只开 LM」臂（本项目试过 DiT-only 与 LM+DiT，未试 LM-only） |
| MiniMax-Speech（[2505.07916](https://arxiv.org/abs/2505.07916)，仅摘要） | 冻结基座，speaker embedding / 每情绪独立 LoRA | 「按语种挂载 LoRA」的零训练思路 |
| Step-Audio-EditX（[scripts](https://github.com/stepfun-ai/Step-Audio-EditX/tree/main/scripts)） | SFT/DPO/GRPO（TRL） | 离散 token，不直接适用 |
| NeuTTS（[TRAINING.md](https://github.com/neuphonic/neutts/blob/main/TRAINING.md)） | 全量 10h 约 1000–2000 步 | 无新信息 |
| Higgs v2/TTS3、VibeVoice（仅 ASR 微调）、Spark-TTS、Kokoro | 无官方 TTS 微调入口 | 无 |

### 4.3 由此得到的、未试过的单变量候选（按信息量排序）

本地核对后剔除：**cosine 调度**（官方脚本已是 `get_cosine_schedule_with_warmup`，`yaml_builder` warmup=10% 步数）、
α=2r/rsLoRA（等价于已扫过的 lr/强度）、最早 checkpoint（r44/u10 已测）、checkpoint 平均（soup 已测）、逐条响度归一（与身份纪律冲突）。

| 候选 | 依据 | 为什么值得测 / 风险 |
|---|---|---|
| A. **r32 vs r64**（新口径重测） | 2606.26618：基座已支持语种高 rank 伤质量 | 旧 r32 结论来自失效判退门；成本 = 一轮训练 |
| B. **训练时长上限**（如 ≤12s 或按线上 cue 99 分位） | ZipVoice/Kani；短 cue 出分布是首要失败 | 直接对准多读；须按语种配额补总时长，否则混入「少数据」变量 |
| C. **LM-only LoRA** | UtterTune；停止/发音在 LM | 可能减少 r50 的音色代价（ERes2NetV2 −0.047）；官方称 DiT 对音质关键，须带声学门 |
| D. **带 ref 比例剂量**（30%→上限） | 生产 100% reference-only；#306 用 100% | 只能在 th/id/vi 可信身份内做，不伪造；r10 旧结论方向不利 |
| E. `training_cfg_rate` .1→.2 | #169「给 prompt 时无视文本」；线上 cfg 1.8 | 探索性；该参数在基座 `dit_config.cfm_config`，需复制基座 config 改值，`yaml_builder` 有守卫不允许当顶层参数 |
| F. 按语种挂载/强度（零训练） | MiniMax/UtterTune | r50 目前无语种退化 ⇒ 暂不需要；某语种将来退化时作为兜底，需 DIS 传语种 |

以上每项都是独立单变量，**排在 r54（TH/ID 准确短片段）之后**，A 与 B 优先（成本低、与主失败模式直接相关）。

### 4.4 k2-fsa/OmniVoice 微调方式复查（2026-11-23，用户点名；补 11-20 文档 §3 未覆盖的部分）

> 仍是 k2-fsa 的 600+ 语模型，不是生产同名服务；权重 CC-BY-NC，**只借方法不借权重/输出**。

已核原文：[lora_finetuning.md](https://github.com/k2-fsa/OmniVoice/blob/main/docs/lora_finetuning.md)、
[training.md](https://github.com/k2-fsa/OmniVoice/blob/master/docs/training.md)、
[train_config_finetune.json](https://raw.githubusercontent.com/k2-fsa/OmniVoice/master/examples/config/train_config_finetune.json)、
[data_preparation.md](https://github.com/k2-fsa/OmniVoice/blob/master/docs/data_preparation.md)、
[data_preparation_advanced.md](https://github.com/k2-fsa/OmniVoice/blob/master/docs/data_preparation_advanced.md)。

| 项 | k2-fsa 做法（原文） | 对本项目 |
|---|---|---|
| LoRA 目标层 | `q/k/v/o` **+ `gate/up/down_proj`（MLP）**；r16/α32/dropout .05；lr 1e-4；约 3% 参数可训 | **可借，新单变量 G**：本项目各轮只挂 attention q/k/v/o。VoxCPM2 `LoRAConfig.target_modules_lm/_dit` 可直接配置（`voxcpm2.py:148-149`；MiniCPM4 MLP 名为 `gate_proj/up_proj/down_proj`，`modules/minicpm4/model.py:229-231`），**无需改 submodule**。QLoRA 等「全线性层」实践亦支持；须核对 merge 与 OmniVoice 推理读取 `lora_config.json` 时目标层一致 |
| 全量训练的 I/O 层 | `modules_to_save: audio_embeddings, audio_heads`（音频 token 进出层全量训） | 对应 VoxCPM2 的投影层/停止头；`enable_proj`（r40）曾被已失效判退门否定。若 p_stop 诊断证实停止失准，可与「只解冻 stop_proj/stop_head」合并设计，不单独重开 |
| 全量微调配置 | 实际 json：lr **1e-5**、5000 步、warmup 1%、wd .01、grad clip 1.0（README 表写 5e-5，与 json 不一致，以 json 为准） | 与官方 VoxCPM 全量 lr 1e-5 一致，本项目不做全量 |
| 条件丢弃 | `drop_cond_ratio 0.1`、`language_ratio 0.8`（20% 样本不给语种标签） | VoxCPM2 无语种 token，语种丢弃不适用；cfg 丢弃已是 `training_cfg_rate 0.1` |
| 训练 prompt | `prompt_ratio_range [0, 0.3]`：prompt 取自**同一条**音频前缀（NAR 掩码预测） | **不借**：同源前缀 = continuation 形态，生产是 reference-only；本项目禁止同 `origin_audio` 配 ref |
| 参考降质 | Sidon 降噪原音 + 对**少量** prompt 加噪声/RIR（比例、SNR 未公开） | 与 11-20 结论相同，沿用 `ref_robustness` 阶段门，不扩 profile |
| 语种平衡 | data config 每个数据集 `repeat` 次数 | 本项目按有效时长配额、3× 上限，更严格，不改 |
| 错误处理 | `--skip_errors` 默认 False，失败写 `errors.jsonl` | 与本项目「失败显式中止/隔离」一致 |
| 数字 TN | `normalize_text=True`：zh/en 用 WeTextProcessing，其他语种整数用 `num2words` | **陷阱实测**：`num2words(1250, lang='fil')` 输出**芬兰语**「tuhat kaksisataa…」，`lang='tl'` NotImplementedError；th/id/vi 输出正确。生产 fil 走自有 filipino normalizer 不受影响，但**任何 Tagalog 数字处理不得用 num2words**。th/id/vi 的 num2words 可作为数据侧数字 verbalize 候选（基座 TN 对这三语透传数字） |
| 跨语言克隆 | README：参考音口音会带入输出 | 与本项目 zh/en ref→目标语的口音风险一致，母语评审仍是唯一判据 |

**新增单变量候选 G：LoRA 扩到 MLP 层**（LM 与 DiT 的 `gate/up/down_proj`，其余 r50 配方不变）。
依据是 k2-fsa 默认与「全线性层 LoRA」通行做法；可训参数约增数倍，需同步看音色代价。排在 A/B 之后、C 之前。

### 4.5 CosyVoice3 深挖（2026-11-23，用户点名；不重复 11-20 已写的 DiffRO / 奖励投机 / CosyVoice2 GRPO）

来源：[论文全文](https://arxiv.org/html/2505.17589)、[官方 llm.py](https://raw.githubusercontent.com/FunAudioLLM/CosyVoice/main/cosyvoice/llm/llm.py)、
[SFT 配置](https://raw.githubusercontent.com/FunAudioLLM/CosyVoice/main/examples/libritts/cosyvoice3/conf/cosyvoice3.yaml)、
[CV3-Eval](https://github.com/FunAudioLLM/CV3-Eval)、[0.5B-2512 模型卡](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512)。
仓库已迁至 QwenAudio 组织（旧链接重定向）。下列加 ✔ 的数字本人已复核原文/源码，其余为子代理读取。

**数据管线（§3）**
- ✔ 多 ASR 过滤：Faster-Whisper large-v3 / Canary-1B / SeamlessM4T-v2 三家转写，**两两平均 WER <15%** 才收。
- ✔ **按时长/文本比剔除两端**：语音 token 数 / 文本 token 数，**丢最小 1% 与最大 5%**——专门去掉「短音长文」与「短文长音」错配。
- ✔ **按强制对齐停顿重写标点**（MFA）：停顿 ≥300ms 补逗号、≤50ms 删表示停顿的标点。
- ✔ 音量逐条 `raw/max×0.6`（**与本项目禁逐条峰值归一冲突，不借**）。
- 说话人分离 + VAD + 事件检测切 <30s 单人片段，MossFormer2 降噪，按首尾帧能量剔除首尾词不完整片段。
- TN 自训练与「rare case」稳定性数据均用 CosyVoice 合成音频（**违反合成语料红线，不借**）。

**停止与长度（✔ 源码 `llm.py:173-216`）**：`min_len = 文本 token × 2`、`max_len = 文本 token × 20`，未到 min_len 前屏蔽 EOS；
离散 token 另有 RAS 防重复采样。对照 VoxCPM2：上限 `文本 token × 6 + 10` patch **已比它紧**；但**下限固定 2 patch、与文本长度无关**
（`voxcpm2.py:474`）——若 p_stop 诊断发现「少读/提前停」也存在 p_stop 早升，可加「按文本比例的最小长度」作为推理侧单变量，生产默认不变。

**发音控制（§2.3，✔ 表 13）**：扩词表混入拼音/CMU 音素；只替换**单音字/词**并混排（RepMono+MixPhn）在测试集纠错 zh 15/15、en 9/9，
优于全替换（69.2%/72.7%）。VoxCPM2 需扩 embedding/lm_head，LoRA 训不到、submodule 只读 ⇒ **不借**；泰语音译人名、Tagalog「CEO」
仍走 DIS 读音表（推理侧改写），不在训练侧教模型读非规范拼写。

**SFT 配方**：官方 recipe 是**全量**、lr 1e-5、llm/flow/hifigan 分开训，维护者称暂无 LoRA 计划（[#1158](https://github.com/QwenAudio/CosyVoice/issues/1158)）；
单说话人至少 1 小时、「repeat data is not ok」（[#321](https://github.com/QwenAudio/CosyVoice/issues/321)）。社区报告加说话人名 prompt 后 WER 上升
（[#1514](https://github.com/QwenAudio/CosyVoice/issues/1514)，非官方）。不借配方；「不靠重复凑量」与本项目 3× 上限一致。

**规模**：0.5B 上数据 3k→170k 小时 test-hard CER 27.60→6.96，继续到百万小时收益趋平；模型 0.5B→1.5B 收益小且 en 反而变差。
这是预训练量级规律，不推翻本项目 r17/r27/r53「LoRA 加量无收益或变差」的实测。CV3-0.5B 在 to-ko（zh prompt）WER 41.0 差于 CosyVoice2 24.8——
换代也会在单个跨语言方向退化，佐证「任一语种退化即不通过」。

**CV3-Eval**：9 语（zh/en/ja/ko/de/fr/ru/it/es），**无 th/tl/id/vi**；跨语言子集按「每目标语 × 3 种 prompt 语种」各约 600 条，hard 子集单列。
数据不可用，但**矩阵设计可借**：新开发集按「zh/en/fil ref × th/tl/id/vi 目标」成矩阵，hard（句末专名、外文借词、缩写）单列。
许可：代码与 0.5B-2512 权重标 Apache-2.0，但 GitHub 页另有「academic purposes only」字样，商用前须再核（本项目不用其权重，仅记录）。

**新增单变量候选**
- **H. 训练集按「有声时长 / 文本长度」分语种剔除两端**（最小 1%、最大 5%，其余同 r50）：自动化版本的 `text_duration_review`，
  直接对准短文长音 ⇒ 多读/跑飞。th 按字符、tl/id/vi/en 按词（`rate` 量纲规则）。成本低，**与 B（时长上限）同属长度分布类，二者先做 H**
  （H 不减少短句、只去错配；B 会砍长句总时长）。
- **I. 按 MMS-FA 停顿重写训练文本标点**（音频不变）：可能改善句内停顿与句末收尾；须先确认泰文对齐（见 r54 泰语切分）可用，排在 H 之后。
- 新开发集按 CV3-Eval 矩阵设计（流程改动，非训练臂）。

### 4.6 Confucius4-TTS 复查（2026-11-23，用户点名；补 11-20 文档 §2.1）

来源：[repo](https://github.com/netease-youdao/Confucius4-TTS)、[train_t2s.yaml](https://raw.githubusercontent.com/netease-youdao/Confucius4-TTS/main/config/train_t2s.yaml)、
[论文](https://arxiv.org/html/2608.11650)、issues（`gh api` 全量列出 22 条）。

**微调方式**：两阶段**全量**——T2S（离散语义 token AR，AdamW lr 2e-4、wd .01、betas (.9,.95)、cosine、warmup 2000/100k 步、batch 2）
与 S2A（flow-matching，训练时冻结 T2S、speaker encoder w2v-bert、style encoder CAMPPlus）。无 LoRA 入口。数据 TSV：
`lang / wav / norm_text / semantic_ids / ref_audio_paths（可多条）`。**配方不借**（全量、离散 token、超参量级不同）。

**最有用的是第三方基线（论文 Table 5，MiniMax-MLS-Test，已核原文）**——首次拿到 VoxCPM2 在目标语种上的独立评测：

| 语种 | VoxCPM2 WER | VoxCPM2 SIM | Confucius4 WER | Confucius4 SIM |
|---|---|---|---|---|
| id | 1.17 | 0.795 | 1.12 | 0.765 |
| th | 2.19 | 0.841 | 1.56 | 0.773 |
| vi | **4.19** | 0.793 | 1.61 | 0.751 |

⇒ **vi 是 VoxCPM2 基座最弱的目标语种**（WER 约为 id 的 3.6 倍），与上游 [#352](https://github.com/OpenBMB/VoxCPM/issues/352)（越南语停不下来）一致，
说明 vi 数据轮的提升空间最大、也最该先建 base 基线。VoxCPM2 的 SIM 三语均更高——与本项目「内容改善伴随音色代价」需兼顾一致。
（跨语言 th→zh / vi→zh 方向与生产 zh/en→目标相反，不引用。）

**数据**：多 ASR 交叉错误率 **<2.5%** 才收（比 CosyVoice3 的两两 WER<15% 严得多，比本项目伪标注计划 CER≤0.05 更严）；
每说话人至少 2 条、ref/target 取同人不同录音（本项目已是此规则）；按语种重采样（无公式）；每语种约 1000h **合成语音**补极短句（不借）。
⇒ 双 ASR 一致性门槛的业界取值从 2.5% 到 15% 不等，本项目 0.05 处于中间偏严，**不改**；首跑记录各门槛下的产出率再定。

**issues 的两条教训**（非模型、属文本前端）：
- [#1](https://github.com/netease-youdao/Confucius4-TTS/issues/1)「固定位置吞字、换参考仍在同处」——维护者确认是**分句**导致，修复后字数正确。
  与本项目「先排上下游再怪模型」一致：同一文本、跨参考/seed 稳定复现的漏字，先查 DIS 分句/TN。
- [#19](https://github.com/netease-youdao/Confucius4-TTS/issues/19)：`wetext` 英文 TN 把 "Sun" 扩成 "Sunday"。**本机复现（wetext 0.2.1）**：
  `Sun Li is here.`→`Sunday Li is here.`、`Wed the bride now.`→`Wednesday the bride now.`、`Sat Nam`→`Saturday Nam`。
  **VoxCPM 的英文 TN 用的正是 wetext**（`text_normalize.py:167`，生产 OmniVoice vendored 副本 `:369`、`:420`）。
  读代码推断的生产链路：DIS `VOXCPM_NORMALIZE` 默认 true（`backends/voxcpm.py:106`），仅 tl/fil 设 `spoken_text_normalized=True` 跳过服务端 TN
  （`:1110`）⇒ **en 目标会经 wetext，中文姓「孙」(Sun) 等专名会被念成 Sunday**。en 已于 11-17 升为目标语种，属生产风险；
  修复在 DIS/OmniVoice（如 en 也走客户端 TN 或关闭 wetext 星期缩写展开），本仓库不改生产，仅登记。未在线上实际调用验证。

## 5. 建议顺序（不打断现行主线）

1. 现行不变：r54 → vi/en 数据轮；新开发集、按句聚类、2 训练 seed。**更正**：ID 的 MMS-FA 片段已在 r49/r50 中（629 行），
   r54 的真实增量只有 **TH**。原切分脚本只认 a–z（`norm_word`），泰文全被跳过；已扩展 `scripts/fleurs_segment_20261103.py`
   （`--sources fleurs_th --out <新目录>`，pythainlp newmm 分词 + uroman 罗马化喂 MMS_FA，段文本取原泰文子串；TL/ID 默认行为不变，
   测试 `tests/test_fleurs_segment.py`）。泰语 MMS_FA 对齐质量未实测，首跑先小样本看对齐分与 Whisper CER 产出率。
   之后依次测 H（时长/文本比剔两端，4.5）、A（r32 vs r64）、B（时长上限）、G（MLP LoRA），各自单变量。
2. **零训练 p_stop 诊断——已完成（2026-11-23），否定「停止失准」假设**：`scripts/stop_prob_probe.py`（forward hook，不改 submodule）
   重放 r50 冻结短句全部 56 条严重输出（56/56 时长复现）+ 44 条同句干净对照：严重 55 条 clean_stop、1 条 never_rises；
   严重与对照的停止行为几乎一致（中位 6 步；停前最大 p_stop p90 .427 vs .438），仅 1 条撞长度上限。⇒ 按冻结规则判 `not_stop_timing`，
   **阈值/长度先验/最小长度 A/B 均不做**。短句严重坏例主要是内容错（错读/错词），停止头本身工作正常，
   这也解释了 r41（stop 权重 ×2）为何无效。局限：短句约 6 步，模式标签分辨率低，但严重/对照对比不依赖标签。
3. **LoCA/GROW 式 RL 预研**：全文已核（无代码、单 seed、无目标语种）；仅在 r54 后、有新开发集和明确奖励
   （内容 + 长度比 + 声纹 + 尾部多读惩罚）时立项，按小项目估算工程量。
4. 数据入库加「人工抽检估转写错误率」一步。

所有方向仍遵守：分语种、≥5 seed、按句聚类、一次性留出、母语未评如实标注、不自动切生产。

## 6. VoxCPM2 预训练语种分布 vs 本项目微调配比（2026-11-23，用户点名）

**预训练（[技术报告](https://arxiv.org/html/2606.06928v1) §3.5–3.6、[模型卡](https://huggingface.co/openbmb/VoxCPM2)，全文已读）**：
总量 2M+ 小时、中英为主；其余 28 语「roughly 1K to 50K hours each, depending on data availability and annotation quality」；
**未公开 id/vi/th/tl 各自小时数**。Stage 3 退火 SFT 采用「balanced language-level sampling ratio」（比例未公开）。

基座分语种质量（官方）：

| 语种 | MiniMax-MLS WER（VoxCPM2 / MiniMax） | MLS SIM | 内部 30 语基准 |
|---|---|---|---|
| id | 1.08 / 1.24 | 80.0 | WER 1.36 |
| vi | **3.31 / 0.88** | 80.6 | WER 1.56 |
| th | 2.96 / 2.70 | 84.0 | CER 0.94 |
| tl | 不覆盖 | — | WER 2.63（四语最高） |

第三方 Confucius4 Table 5 同测试集另得 id 1.17 / th 2.19 / **vi 4.19**（§4.6）。

**r50 微调数据实测（14.47h）**：id 6.62h **45.7%** / tl 4.76h 32.9% / th 2.13h **14.7%** / zh 0.59h 4.1% / en 0.37h 2.5%
（等权设计各 28.3%、回放 15%）；≤4s 条数 id 788 / tl 708 / th 378。

**结论：调配比（再平衡），不加总量。**
1. 即便按每语种最少 1K 小时算，r50 的 TH 2.13h 也只占基座 TH 数据的 ≤0.2%——LoRA 不是在教语言，而是把分布推向短句/配音域；
   加总量已被 r17（69h）、r53（25h）否定。
2. **TH 欠配（14.7% vs 28.3%）且短句最差**；r51（同类 TH 加量 2.13→3.37h）平手，说明「同类加量」不是杠杆。
   **在跑的 r54 正是「准确短段提 TH 份额」的检验**（TH 约 2.1→4.4h，≈26%，接近等权）。
3. **ID 超配（45.7%）**，其中 `gigaspeech2_id` 伪标注 1779 行；ID 已是最佳语种（开发集严重 13→0），暂不动；
   TH/vi 补齐后可做「ID 降到等权」单变量，检验是否释放容量。
4. **vi 是基座最大缺口**（MLS 3.31 vs MiniMax 0.88），vi/en 数据轮给 vi 完整目标份额（准确转写源优先）。
5. **回放 6.6% 低于设计 15%**；en 已升为目标语种却只有 2.5%，vi/en 轮需给 en 独立目标份额，不与回放混算。

## 7. 下一阶段：情绪一致性（2026-11-23，用户要求纳入）

**口径**：生产不用控制前缀（60/60 归档 `control_instruction` 为空），情绪来自**参考音**（源演员同句切片）。
因此「情绪一致性」= ① 输出情绪跟随参考（参考愤怒→输出愤怒）；② 同角色跨 cue 情绪稳定、不忽强忽弱。
与 timbre_v1 的音色一致性是两件事：timbre_v1 测的是说话人相似度，其「情绪 high/medium」臂用的是控制前缀，不是生产路径。

**风险假设（未测）**：r50 训练数据几乎全是朗读（FLEURS/CV/GigaSpeech2，表演档 0），LoRA 可能把输出**压平**，
即内容改善的同时削弱对参考情绪的跟随。本项目从未自动测过情绪，现有只有盲听表单里的 `emotion_fit_1_5` 人工字段。

**阶段 0：先测量（不训练）**
- 工具：emotion2vec+ large（[HF](https://huggingface.co/emotion2vec/emotion2vec_plus_large)，约 300M，9 类：angry/disgusted/fearful/happy/
  neutral/other/sad/surprised/unknown，输出情绪表征可算相似度）；CV3-Eval 的情绪子集即用它算情绪准确率。
  许可为自定义「model-license」，仅作评测工具、不分发，用前核原文。官方未报告跨语种精度——
  th/tl/id/vi 上的分类可信度要先用 thai_ser（带人工情绪标签）抽样校准。
- 参考：UAT 生产参考（timbre_v1 的 8 条 + DIS `uat_replay` 其余可追溯参考，按 emotion2vec + 人工粗标情绪分层），
  补 thai_ser 各情绪的 th 参考（同语种对照）。不使用来源不明的爬取情绪集作参考。
- 目标文本：每语种中性文本（情绪只能来自参考）+ 情绪一致文本两组，短/中长度，生产口径（cfg 1.8、自适应步数、单次生成、≥5 seed）。
- 指标：参考↔输出的 emotion2vec 表征余弦与 top-1 一致率（主）；同参考跨句情绪表征离散度（一致性）；
  F0 范围/能量动态作辅助（不作门限）。统计按参考聚类 bootstrap。
- 闸门：r50 相对 base 的情绪跟随显著下降（参考簇 95% CI 全在 0 以下）⇒ 情绪一致性列入下一轮**验收门**（任一语种显著退化即不通过），
  并启动阶段 1；不显著 ⇒ 只把指标加进常规验收，不专门训练。
- 人工：情绪对错跨语种大体可感知，但按现行纪律「情绪」仍记未验证，需母语或至少用户声学盲听补充（是否加入用户盲听范围待用户确认）。

**阶段 1：训练杠杆（仅闸门触发时，单变量逐个）**
1. **同说话人 + 同情绪的 ref→target 配对**：教模型「照参考情绪说」，正对应生产形态。thai_ser（TH，41h、200 名演员、5 情绪、
   有说话人与情绪标签）可直接构造；不同录音、同情绪、同人，不伪造身份。注意与 IndexTTS2 的「中性 ref→情绪 target」相反——
   那是为解耦音色与情绪，我们要的是情绪跟随参考。
2. 表演语料小比例回注：thai_ser impro（TH）；Basis global-emotions（id/th/fil，gated，待申请）是 id/tl 唯一现货。
3. 降低朗读占比（与配比再平衡 §6 一起设计，避免同时改两件事）。
4. 推理侧不改：不启用控制前缀（生产不用）。

## 8. FireRedTTS3：语义表征和条件路径值得研究，不能直接变成下一轮 LoRA（2026-11-25）

来源：[技术报告](https://arxiv.org/html/2608.17492v2)、[官方仓库](https://github.com/FireRedTeam/FireRedTTS3)、
[Base 推理源码](https://github.com/FireRedTeam/FireRedTTS3/blob/main/fireredtts3/llm/fireredtts3_base.py)。
公开树是推理实现；[微调入口询问 #13](https://github.com/FireRedTeam/FireRedTTS3/issues/13)仍开放且零答复，
**没有可直接复用的 FireRedTTS3 官方微调脚本或完整数据配方**。以下为方法迁移分析，未运行其权重或开训练。

### 8.1 先还原其训练结构，避免把“1.7B backbone”误当整个方法

- **RedAE**：24kHz 波形先形成 50Hz 表征，再降到 25Hz continuous latent；训练时以冻结的
  FireRedAudio Audio Encoder 为语义教师，该教师经过 ASR、说话人验证等理解任务训练，
  用 MSE 让 RedAE latent 对齐教师特征，同时保留 GAN、Mel 重建与 feature-matching 损失。
  教师在 tokenizer 训练后移除，不参与 TTS 推理。RedAE 使用 **50 万小时音频、32×H800、55 万步**。
- **Base**：Qwen3-1.7B-Base 只是 backbone，另有 Aggregator、DiT、RedAE 和 CAM++。
  CAM++ 说话人向量同时注入 LLM 与 DiT，目标文本前加语言 tag，参考音仍经 RedAE 作为 prompt；
  训练是 flow loss＋stop loss。第一阶段用 **260 万小时中英、17 万步**，第二阶段再用
  **56 万小时、24 语＋21 方言**扩展。论文未给 Base 第二阶段步数和分语种数据量。
- **Instruct**：没有 Base 的显式 speaker embedding 与语言 tag，不能混写两种克隆路径。
  音色设计/编辑先把自由指令展开成文本计划；音色设计计划含 12 个声学属性，
  再用 33 万小时音色设计/编辑数据训练 4 万步。论文未公开完整 12 字段清单和可复现数据构造比例。
- CFG 训练时 backbone 条件丢弃率 0.1；使用 speaker 条件时其丢弃率也是 0.1，clean historical latents 始终保留。
  这与本项目的 `training_cfg_rate=0.1`、plain/带 ref 混合有理念重合，但条件张量和损失实现不同，
  **不能拿相同数值证明等价，也不因此把候选 E 提前**。
- 论文的 MiniMax/Seed 分数是短句自动指标，没有按生成长度报告音色/韵律漂移曲线，
  也没有单独消融语义蒸馏。[issue #10](https://github.com/FireRedTeam/FireRedTTS3/issues/10)正询问这两点，
  截至本次核对无官方答复，不能把平均分提升直接归因为“长程误差累积已解决”。

### 8.2 对当前项目真正可借的内容

| 方法 | 可借鉴部分 | 对 voxcpm_finetune 的处置 |
|---|---|---|
| RedAE 的冻结语义教师 | 让连续声学表征同时受语音内容与说话人信息约束，而非只优化波形重建 | **仅作独立 tokenizer 长期研究**。若未来自研/重训表征，可在同数据、同下游生成器下做有无语义损失消融；当前 LoRA 不动 AudioVAE，不能靠新增一条 loss 复刻 |
| CAM++ 同时注入 LLM/DiT | 给身份一条显式、可审计的条件路径，而非只依赖整段参考 latent | **仅作结构假设**，可解释其相似度为何值得研究；VoxCPM2 需新投影层、训练与推理链，非 YAML/LoRA 开关。不得以 `enable_proj=true` 冒充等价实现，r40 旧失败也不能被当成新结构证据 |
| 目标语言 tag＋多语续训 | 语言元数据须在训练、缓存和推理一致保留；多语能力后接专门阶段 | 本项目继续分语种数据/验收与回放，**不给无槽位的 VoxCPM2 临时加 token/自然语言前缀**。两阶段大规模训练不重演，r51/r54 已否定 TH 同类加量/短段翻倍是杠杆 |
| CFG/speaker dropout 与 clean history | 保留无条件能力、同时保护连续历史，是条件训练的合理约束 | 现行 cfg 丢弃、可信 plain/ref 混合与 continuation 纪律已经覆盖；不复制数值，不随机丢生产参考，不新增一轮相同 dropout 搜索 |
| flow＋stop 联合目标 | 内容与停止是不同学习目标，停止头要独立诊断 | 只支持现有“分开测量”的原则。r41 stop 权重 ×2 已失败，2026-11-23 p_stop 探针又否定停止失准，**不借 stop 权重、min 6 patches 或 max 400**；其时间轴、标签和 VoxCPM2 不同 |
| Instruct 先形成结构化声学计划 | 把自由风格描述变为可审计字段，比从 F0/能量猜表演更可靠 | 仅作情绪阶段 0/1 的标注 schema 参考；不虚构未公开 12 字段，不用自动声学统计伪造标签。生产情绪来自参考且不用控制前缀，**不上线额外 planner/LLM** |
| Base 的参考音＋参考文本、语言提示 | 应分别测参考文本有无、同语/跨语参考，而不是把 MLS 同语分数外推到生产 | 若未来做引擎 A/B，纳入现有 zh/en/fil ref × th/tl/id/vi target 矩阵，固定 ref、正文、seed、重试预算，并与当前 r50 比较；这是**评测设计，不是给 VoxCPM 新增 ASR 或训练数据** |

**落地结论：近期没有因 FireRedTTS3 新增的 LoRA 训练臂。**最有价值的新假设是底层语义表征和显式身份条件，
都属于自研底座/结构研究，不能插入 r50 的普通数据轮。当前先完成已中断的 r55 开发集、vi/en 备料、
情绪阶段 0 与母语评审；FireRedTTS3 只作为 th/vi/id 的局部外部对照，不改变现有计划。

### 8.3 明确不借的做法

1. **不换用其 RedAE 或超参。**RedAE 为 24kHz、25Hz latent；VoxCPM2 是 16kHz 编码器输入、FSQ/AudioVAE 与另一套 patch 条件，
   权重和表示不能直接互换。其 CFG 2.0、10 steps、停止阈值也不是当前生产 cfg 1.8/自适应步数的替代配方。
2. **不把 speaker embedding 当身份真值或情绪解耦证明。**CAM++ 仍从同一参考音提取，RedAE prompt 也保留参考风格；
   它没有自动解决短/噪参考、跨语言口音或身份/情绪解耦。身份配对继续遵守已验证同人、不同 origin_audio 与 split 隔离。
3. **不照搬预训练规模和课程。**50 万小时 tokenizer＋260 万/56 万小时 TTS 是另一量级的基础训练，
   与当前 14.47h 的领域 LoRA 不构成“加数据就会同样提升”的证据，也不能覆盖本项目多次加量无收益的实测。
4. **不使用其输出补 VoxCPM 语料。**项目合成语料红线不变；且其代码/HF 虽标 Apache-2.0，
   克隆 Usage Disclaimer 又限学术研究用途，[许可询问 #12](https://github.com/FireRedTeam/FireRedTTS3/issues/12)无官方答复，
   书面澄清前不用于生产或训练。
5. **不把 Instruct 编辑当作现有配音修复捷径。**语义编辑可以局部保留未编辑区，声学编辑则改变整段属性，
   两者都是另一模型和独立输入输出契约，不能自动保证字幕窗、角色身份或正文不变；
   若将来单独研究，编辑后仍须重做文本、身份和声学 QC，不能混入本轮 LoRA。
6. **不把公开自动分数当微调收益。**MiniMax-MLS 是同语参考且有参考转写，FireRed 表中对手也是 VoxCPM2 基座而非 r50；
   本项目继续同参考、跨语言正文、≥5 seed、按句聚类、母语盲听与任一语种退化即整轮不通过。

## 9. VibeVoice：冻结表征是有效佐证，长播客设计不是短 cue 配方（2026-11-25）

来源：[技术报告](https://arxiv.org/html/2508.19205)、[长文 1.5B 模型卡](https://huggingface.co/microsoft/VibeVoice-1.5B)、
[Realtime 模型卡与文档](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B)、[ASR 微调入口](https://github.com/microsoft/VibeVoice/blob/main/finetuning-asr/README.md)。
早期长文 TTS 代码已移除，当前公开的官方微调脚本属于 **ASR**，不是 TTS；ASR 的 LoRA rank、学习率和长音频标签格式
不能直接搬到 VoxCPM2 TTS。其 toy dataset 也明确是 TTS 合成音频，仅作演示，不构成可训练数据或配方证据。

### 9.1 公开训练结构与版本边界

- 长文版有独立的 acoustic/semantic 两类连续 tokenizer，均工作在 **7.5Hz**，把 24kHz 音频压缩 3200 倍。
  Semantic tokenizer 以 ASR proxy task 训练，文本 decoder 在 tokenizer 预训练后移除；生成目标仍是 acoustic latent。
- 两类 tokenizer 预训练后都冻结，**只训练 LLM 与 diffusion head**。长文上下文课程为 4k→16k→32k→64k，
  目标是 90 分钟多人对话；Realtime 则移除 semantic tokenizer、课程只到 8k，并以预嵌入音色换取低延迟和滥用防护。
  不能把长文版的任意声音 prompt、多人对话和 Realtime 的预设声音合并成同一能力。
- 其 diffusion head 是 DDPM 噪声预测＋DPM-Solver，论文给出 guidance 1.3、10 steps；
  VoxCPM2 是另一套 flow-matching/CFM 与 patch 生成路径，不能直接复制这些推理数值。
- 官方明确长文版跨语言迁移是未专门优化的 emergent ability，可能不稳定；Realtime 对三个词以内也提示稳定性下降。
  因而没有证据把 7.5Hz 或长上下文课程解释成短 cue 质量/停止稳定性的改进。

### 9.2 对当前项目的可迁移结论

| 方法/现象 | 可借鉴或应吸取的教训 | 对 voxcpm_finetune 的处置 |
|---|---|---|
| 冻结 acoustic/semantic tokenizer，只训 LLM＋diffusion | 预训练声学表征不一定要随领域数据微调，避免破坏通用重建 | **支持现行冻结 AudioVAE、只适配 LM/DiT 的路线**，是结构佐证而非新增实验；也不能据此证明 LoRA 一定优于所有全量方案 |
| Semantic tokenizer 的 ASR proxy task | 独立语义表征可帮助长序列内容建模，和 FireRed 的语义教师目标相呼应 | 仅作底层表征长期研究；VibeVoice 是额外 semantic 输入分支，FireRed 是把语义注入同一 RedAE，二者不等价，不能直接加到当前 LoRA |
| 7.5Hz＋逐步扩到 64K | 低帧率降低长上下文序列成本，课程解决的是长播客可扩展性 | **不降帧、不做 90 分钟训练、不改上下文长度**；当前主要失败是短 cue 出分布，Realtime 超短输入不稳反而要求保留短句回归 |
| 角色 ID＋声音特征＋分角色文本的混合输入 | 多角色任务需要显式角色—声音—正文绑定 | 若未来做长对话，可借鉴其数据组织原则；当前单 cue/reference-only 不添加 `Speaker 1` 等伪前缀，四说话人上限也不替代 DIS 全局角色映射 |
| 官方刻意不对训练数据降噪，接受随机 BGM | 不干净目标/参考会把配乐、环境或事件发声带给输出，且生成时不可控 | **作为反面教训**：继续音乐排除、参考/目标分别检查和派生音损伤审计，不为了涌现唱歌/BGM放松干净语料门 |
| 不做 TN，依赖 LLM 自行处理复杂文本 | 官方同时承认中文发音和特殊符号 corner cases | 不取消 `language_config`/分语种 TN 与数字、专名、Taglish 回归；训练/推理文本形态继续一致，不借“大模型自己会读”的假设 |
| 跨语言靠重复采样碰好结果 | 采样可能偶尔成功，但不证明跨语言条件训练有效 | 不增加默认生成预算；任何 A/B 固定相同预算并报告逐 seed，不能把多次挑选的最好一次当模型收益 |
| ASR LoRA 脚本与合成 toy 数据 | ASR 训练可关注长音频角色段、hotwords 和时间戳 | 只属独立 ASR 课题；**不复制其 ASR LoRA 超参，不使用合成 toy/输出补 VoxCPM 语料**，现行合成语料红线不变 |

### 9.3 最终行动

- **没有因 VibeVoice 新增的 LoRA 训练臂。**冻结表征继续；语义分支、7.5Hz、角色混合输入都不是当前短 cue 的直接修复。
- 若未来另立长播客/长对话项目，先证明确有长上下文需求，再研究其课程与多角色打包；
  不能用八组长对话的主观成绩或论文 tokenizer 重建分数替代 th/tl/id/vi/en 的生产验收。
- 当前仍执行既有数据主线、情绪阶段 0、分语种多 seed 与母语盲听；不切换引擎、不新增 ASR/TTS 调用、不启动 GPU。

## 10. Sophon-Realtime / tag-tts：可借后训练方法，不借思考器配方（2026-11-30）

来源：[Sophon 微调指南](https://github.com/adventists-ai/sophon-realtime/blob/main/finetune/README_CN.md)、
[tag-tts 模型卡](https://huggingface.co/adventists-ai/tag-tts)、[Tag NOTICE](https://github.com/adventists-ai/sophon-realtime/blob/main/tag/NOTICE)。
本次仅核对公开方法并映射到现有项目，未复现其训练、调用 DuplexJev、生成音频或修改 GPU/生产配置。

### 10.1 先分清训练对象

Sophon 官方微调入口只在思考器的 LLM 主干上训练 LoRA，冻结听觉编码器、投影器、说话头和发声部分；
改变的是回复内容、人设、知识和工具调用，**不是音色或发声质量**。其 rank16/alpha32、lr 5e-5、1–2 epoch、
ms-swift 配置和约 12GB 的 4B 思考器训练数据均不能搬到 VoxCPM2 TTS。官方从既有写标签 LoRA 续训是为了保留标签能力，
也不构成在 r50 上盲目叠加第二轮 LoRA 的依据。

真正与 TTS 后训练相关的是 Tag 发声组件 `tag-tts`：它以 Fun-CosyVoice3-0.5B 为基座，只更新 0.5B 语言模型，
保持 flow 与 vocoder 不变。Flash 则来自 Qwen3-TTS-1.7B-Base，不能把两者的语言、质量或训练证据混用。
公开树和模型卡提供了训练方法说明，但未找到独立的 tag-tts DPO/GRPO 训练实现，不能把模型卡当作开箱即用的复现代码。

### 10.2 可迁移的方法与边界

| tag-tts 方法/现象 | 对 VoxCPM2 的可借鉴点 | 必须保留的边界 |
|---|---|---|
| 在真实双流式、克隆参考音设置下对同一文本采样 8 个候选 | **on-policy rollout 必须复现生产条件**：reference-only 与真实参考预处理、cfg 1.8、按参考时长的步数、单次生成和相邻 seed；否则奖励优化的是另一分布 | 8 是 CosyVoice3 的实验设置，不是 VoxCPM 默认；这是离线训练预算，不增加 DIS 正常请求候选、ASR 或重试 |
| ASR 错误、音色或语速跑偏的候选直接排在最后 | **硬约束先于偏好**：空音频、错漏读、超读、跑飞、错语种、参考文本泄漏直接判负；身份、性别、时长和有声比例退化不得进入优选，再比较情绪/重音/自然度 | 不复制其 ASR>10% 阈值；泰语等 ASR 噪声和既有严重门必须分别校准，不能用平均分掩盖分语种退化 |
| 组内最好/最差构造 DPO，后续用组归一化 GRPO、KL 与 chosen-NLL | 可借**同 prompt、同 ref、同有效参数的组内比较与防漂移思路**，补充 §2 的 LoCA/GROW 预研 | VoxCPM2 是连续 latent＋LM/DiT，DPO 的离散似然和 β/lr 等参数不能直接照搬；优化目标优先研究已适配连续 latent 的 GROW/LoCA |
| 多次采样都没有重音正例时，用临时文本提示引导正例，再换回原句训练 | 对困难情绪、重音和短句可研究“引导采样找正例”，避免全组失败时没有学习信号 | 只在正文、身份和目标行为一致且重新判定时考虑；不伪造控制标签，不把修改后的提示冒充生产输入，不直接成为训练臂 |
| 无标签时“没有额外声音”从官方 100% 变为 88%；叹气/重音仍弱 | 增加**无控制、无标签、无额外发声回放**，监控 `output_vocalization`、BGM、尾音和参考泄漏；高唤醒控制已有相关风险 | 小样本差异不是普遍退化证明，但足以要求回归；不能为笑声/情绪命中牺牲正文和身份 |
| DuplexJev 提示词略变，重音准确率曾从 90% 降到 5% | 裁判模型须冻结 revision、完整提示、选项顺序、阈值和奖励版本；先按 th/tl/id/vi/en 校准误报/漏报 | 自动裁判不是语言质量真值，也不能同时充当训练和最终验收的唯一裁判；unknown 保持 unknown，最终仍靠分语种母语盲听 |
| 提示前缀多一个空格即可显著改变标签行为；拆标签会读出标签 | 强化训练/评测/生产的最终文本与条件快照、白名单和契约测试，防止不可见格式差异改变输出 | 当前生产不用 Sophon 标签，**不新增标签体系**；保留 VoxCPM 的最终文本构造、reference-only/combined 边界和有效参数回显 |

冻结 flow/vocoder 与现行冻结 AudioVAE 的方向一致，但这只是跨架构佐证，不证明 LM/DiT LoRA 能解决 AudioVAE
伪影，也不推翻已有“停止阈值/权重不再试”的实测。r50 冻结短句集中的严重坏例主要是内容错，故偏好构造应优先内容正确性，
而不是重新调停止头。

### 10.3 落地顺序与不做事项

1. **不新增即时训练轮，不改变 vi/en 数据主线。**先在现有 base/r50 同条件 WAV 和报告上离线验证“硬约束＋内容/身份/时长”
   排序是否能稳定分开好坏；可复用时只重算评分，不重新生成或重跑 ASR。该原型是 §5 LoCA/GROW 预研的补强，不是新训练臂。
2. 只有新开发集、逐语种裁判校准和明确奖励均就绪后，才估算 rollout＋ASR/声纹评分＋连续 latent 优化的独立小项目预算；
   仍须 ≥5 seed、按句聚类、2 训练种子、一次性留出与母语盲听。SFT→RL 的顺序不变，RL 后不再叠加普通 SFT。
3. 模型自生成音频只作 on-policy rollout 和评分对象，**不得转成真人 SFT 语料或独立验证集**；Sophon 的合成对话回放数据同样不导入。
4. 不复制 Sophon 思考器超参、不导入其数据集、不增加生产候选/重试、不改停止参数、不切换引擎、不自动部署。
   本轮结论只使现有 RL 预研更具体，r50 仍是生产与候选比较基线。

<!-- 原 docs/tts_finetune_deepdive_20261123.md（2026-12-03 并入） -->
## dots.tts 训练与微调方法对 VoxCPM2 的可迁移性（2026-11-20）

### 结论与边界

**可以借鉴训练目标和分阶段方法，不能直接搬训练脚本或超参。** 当前最佳仍是 r50，生产配置不变；
本次只完成官方论文、源码及本项目的静态对照，未运行 GPU、未训练、未生成音频，也未修改实验计划。
VoiceStudio 相关其他引擎的训练方法补充见
[tts_finetune_deepdive_20261123.md](tts_finetune_deepdive_20261123.md)。

对当前项目的候选优先级：

1. **EOS 停止头与 LM 解耦的小实验**：最贴近句末专名重复等已登记风险，但仍属待验证假设。
2. **SOAR 声学 DiT 自纠**：作为声学轨迹稳定性的独立研究分支，不解 EOS。
3. **MeanFlow 教师蒸馏**：仅在质量候选稳定后用于降步数，不作为当前质量修复。
4. 当前 vi/en 备料、准确转写、MMS-FA 切分和母语评审主线不变；不因本文重新扫描普通 LoRA 超参。

### 方法适配总表

| dots.tts 方法 | 与 VoxCPM2 的适配性 | 对当前项目的价值 | 处置 |
|---|---|---|---|
| 普通 SFT / Accelerate 训练循环 | 都是文本到 latent 的监督训练，但模型、模板和损失不同 | 增量有限；本项目已有训练、恢复和监控链 | 不搬代码 |
| SOAR 自纠 | 都有 flow-matching DiT 与干净 latent 监督，原理可迁移 | 可能降低声学轨迹累积误差；不直接修停止 | 先做无训练误差诊断，再决定是否立项 |
| CFG-aware MeanFlow 蒸馏 | VoxCPM2 已有 mean_mode、dt 通道及 JVP 目标，但实现不同 | 降步数、融合 CFG 分支，偏速度而非质量 | 质量稳定后单独立项 |
| 独立 EOS 头 | 两边均有停止头，但梯度路径和 LoRA 覆盖不同 | 可用于设计更聚焦的句末多读实验 | 只作为新假设，不宣称已验证 |
| 双 ASR / UTMOS / 带宽 / 声纹过滤 | 与模型结构无关 | 多数是现有能力或计划；不是新增收益证据 | 不重复建设，不新增未标定硬门 |
| AudioVAE 重训 / 全历史条件架构 | 需要改 codec 或主架构 | 超出 LoRA 微调范围 | 不混入当前项目 |

### SOAR：可迁移的是自纠目标，不是超参

官方论文 §2.6.3 / §3.2.3 的核心流程：

- 冻结 LLM、语义编码器、AudioVAE 和 speaker encoder，只更新声学 DiT。
- 保留普通 on-trajectory flow-matching loss。
- 用当前 CFG-guided DiT 做一次 **stop-gradient Euler rollout**，得到带自身推理误差的 off-trajectory 状态。
- 对这些状态重新加噪，并以干净 latent 终点构造辅助纠正目标。
- 目标是减少多步 ODE 推理时误差逐 patch 累积；不需要奖励模型、人类偏好或外部声学教师。

VoxCPM2 也通过 DiT 对 AudioVAE latent 做 flow matching，因此可以从冻结的 **base + r50** 出发，
冻结 LM、VAE、stop head，仅用新的 DiT LoRA 探索该目标。SOAR 本身不增加生产采样步数，但训练成本和质量收益均需实测。

不能直接复用的部分：

- dots 公式采用 noise→data；VoxCPM2 当前训练/推理的时间方向不同，还带 sway sampling 和 CFG-zero*。
  状态、速度符号、时间调度及 CFG rollout 必须按 VoxCPM 实际路径重写，不能复制公式代码。
- dots 的大池数据、50K 更新、全局音频 batch 和学习率不属于当前小数据 LoRA 配方，不能照搬。
- 本次官方开源树中找到普通 SFT 和 MeanFlow 训练入口，**未找到完整 SOAR 训练入口**；论文公式不是现成实现。
- SOAR 冻结 LM 和停止头，**不能直接解决句末专名重复或短 cue 不停**。即便官方 WER 有改善，也不能外推到当前病灶。

建议先做无训练诊断：在冻结 r50 上构造 off-trajectory 状态，比较其纠正误差与普通 on-trajectory 误差。
若没有可测差距，不开训练；若立项，冻结单变量、数据、训练 seed 和预算，按现行短句→开发集→一次性留出流程验收。

### MeanFlow：有现成基础，但不能只改配置

本项目 VoxCPM2 源码已包含：

- `mean_mode`；
- DiT 的 `dt` / `delta_time` 条件通道；
- 基于 JVP 的 MeanFlow 训练目标。

位置：

- `third_party/VoxCPM/src/voxcpm/modules/locdit/unified_cfm.py`（`sample_r_t`、`compute_loss`）；
- `third_party/VoxCPM/src/voxcpm/modules/locdit/local_dit_v2.py`（`delta_time_mlp`）。

但官方 VoxCPM2 配置未启用 mean mode，现有代码也是直接 MeanFlow 目标，**不是 dots 的冻结教师＋CFG 融合蒸馏**。
不能对现有 r50 只改配置就当作低步数模型使用。

dots 开源实现中可参考的工程点：

- 教师 frozen/eval/no-grad，学生从兼容权重初始化；
- 教师多步轨迹产生区间平均速度目标；
- CFG 融入教师目标，学生推理只需条件分支；
- anchor sample 用于稳定训练。

它适合将来的独立加速项目：以质量合格的 r50 或后续候选为教师，训练低步数学生，再测完整生成与 QC。
dots 自己的 MF4 相对 SOAR 已表现出一定相似度代价；r50 当前已有音色成本，因此不得把降步数与质量改动混成一轮，
也不得用厂商 RTF 代替 4090/3090 的完整链路测量。

dots 默认 YAML 是 LJSpeech smoke 配置，不是论文完整复现；其默认教师步数、预算等与论文设置并不完全一致。

### EOS：架构对照产生的新实验假设

dots 普通训练中对 EOS 使用 `eos_proj(llm_hidden.detach())`，停止头与 LM 表示在梯度上解耦。
VoxCPM2 当前 `third_party/VoxCPM/src/voxcpm/model/voxcpm2.py` 则由未 detach 的 `lm_hidden` 计算 `loss/stop`；
现有 LoRA 的 LM/DiT/proj 目标也不包含独立的 `stop_proj/stop_head`。

因此当前停止行为主要通过 LM 间接受影响。可针对句末专名续写设计一个独立小臂：

- 冻结声学 DiT；
- 使用准确文本、短句、句末专名及完整边界样本；
- 比较继续经 LM 反传 stop loss，与只训/解冻 stop_proj + stop_head、或 detach LM 表示的差异；
- 不再只增加 `loss/stop` 权重；
- 直接验收尾部多读、提前停止、正文完整性及多 seed 稳定性。

这是**待检验的新机制**，不是 dots 已证明的修复；dots 自己的公开短文本 issue 也存在 EOS/额外发声风险。
实验不能改生产 stopping 参数，也不能用改写台词或标点规避失败。

### 数据与训练工程：多数不是新增方向

dots 论文描述了双 ASR 一致性、UTMOS、有效带宽、片段内声纹变化、分离和说话人过滤。对照本项目：

- 双 ASR 一致性过滤已在当前计划中，伪标注源 CER≤0.05，继续执行即可。
- UTMOS 已有实现与使用记录，不因 dots 再新增全局硬门。
- 有效带宽、片段内声纹方差只能先作审计指标；短音频、跨语种和表演片段未标定前不得自动拒绝。
- dots 不做显式语种重加权的前提是大规模训练池，不能照搬到当前低资源联合 LoRA。
- AudioVAE 的 WavLM 语义教师及全历史条件属于 codec/架构项目，不是当前 LoRA 微调项。
- **不使用 dots 合成音频给 VoxCPM 补量。** Apache-2.0 许可层面没有本文所知的输出训练禁令，
  但合成音频仍不是经授权真人语料，且违反本项目现行数据纪律；不能以许可较宽松绕过身份、质量和来源审查。

### 建议的后续顺序

1. 不打断当前 vi/en 数据主线；先把 EOS 解耦和 SOAR 分别写成有明确假设、预算和停止条件的实验方案。
2. EOS 实验直接围绕已冻结的句末专名/短 cue 风险；SOAR 先做无训练 off-trajectory 误差诊断。
3. 任一训练臂均从固定基线出发，沿用现行分语种、≥5 seed、按句聚类、无语种退化及母语盲听要求；
   开发集反复择优问题仍须通过新开发集解决。
4. MeanFlow 只在质量候选稳定后单独立项；速度验收测完整 WAV + QC 的冷/暖启动、P50/P95 与峰值显存。
5. 所有新方向均不自动训练、不自动晋级、不切生产。

### 主要来源

- [dots.tts 官方仓库](https://github.com/studio-dots-ai/dots.tts)
- [dots.tts 技术报告](https://arxiv.org/html/2606.07080)（§2.6.3、§3.2.3、§3.2.4）
- [普通训练入口](https://github.com/studio-dots-ai/dots.tts/blob/main/scripts/train_dots_tts.py)
- [MeanFlow 蒸馏入口](https://github.com/studio-dots-ai/dots.tts/blob/main/scripts/train_dots_tts_meanflow.py)
- [dots EOS / 普通训练模型实现](https://github.com/studio-dots-ai/dots.tts/blob/main/src/dots_tts/models/dots_tts/core.py)
- [reference-only 短文本公开 issue #17](https://github.com/studio-dots-ai/dots.tts/issues/17)
- 本项目当前计划：`TODO.md`；音色边界：`docs/timbre_v1_20261119.md`。

<!-- 原 docs/tts_finetune_deepdive_20261123.md（2026-12-03 并入） -->
## VoiceStudio 相关及后续定向 TTS 训练方法对 VoxCPM2 的可迁移性（2026-11-20，2026-11-23 补充）

### 结论与本次边界

**有值得借鉴的内容，但主要是数据构造、条件训练和验收方法，不是直接搬训练脚本或超参。**
当前最佳仍是 r50；生产权重、五目标语种备料主线和普通 LoRA 配方均不变。本文只完成官方论文、公开源码与本项目的静态对照，**未训练、未生成音频、未启动 GPU，也未修改现行实验计划**。

dots.tts 的 SOAR、MeanFlow 和 EOS 详细分析已在
[tts_finetune_deepdive_20261123.md](tts_finetune_deepdive_20261123.md)，本文不重复推导，重点补齐
MOSS、IndexTTS、CosyVoice、Qwen3-TTS、Ming、Confucius4 与 k2-fsa/OmniVoice 等 VoiceStudio 相关引擎。
2026-11-23 另补不在原 VoiceStudio 清单内的 LongCat-AudioDiT，以及 MOSS v1.5 的语言标签和版本边界。

对当前项目最值得保留的新增结论：

1. **MOSS 的同说话人多时间窗参考构造与真人短词/短句补分布**，可直接映射到当前短 cue 和 ref 缺口；
   但声纹相似度只能在已验证身份内部做排序，不能拿来证明同人。
2. **MOSS 的纯文本扰动增强**是一个低成本、可与真人音频分开的候选臂；它不是合成语音补量，
   也不能通过删句末标点来规避 EOS 风险。
3. **k2-fsa/OmniVoice 的“降质 prompt → 干净 target”与本项目已有 ref 鲁棒性方向一致**，
   属于独立论文佐证，不是另开一套退化类型或立即开训的理由。
4. **Ming 的独立 `stop_head` 训练入口**说明停止头可以作为单独训练面管理，为 dots EOS 解耦假设补充了工程参照；
   其停止权重、标签屏蔽位置和模型模板不能直接复制。
5. **IndexTTS / CosyVoice / Qwen 的 RL、DPO、GSPO 只适合作为后期研究储备**。
   CosyVoice 已公开报告声纹、情绪和内容指标之间的奖励投机，不能用单一 ASR 奖励替代当前分语种验收。
6. **LongCat 的新增价值是训练/推理预处理一致性审计和采样器研究假设**。
   prompt 噪声轨迹修正与 APG 都发生在其整段非自回归 CFM 上；VoxCPM2 是 LM 逐 patch 生成加局部 DiT，
   且已有 CFG-zero-star，不能直接套公式、宣称存在同一缺陷或并入普通 LoRA 实验。

### 一览：哪些能借，哪些不能

| 来源与方法 | 对 VoxCPM2 的可迁移性 | 当前处置 |
|---|---|---|
| MOSS：真人短词/短句补充 | 与已证实的短 cue 出分布问题直接对应 | 继续现行准确转写、MMS-FA 短片段主线 |
| MOSS：同说话人随机时间窗参考对 | 可嵌入现有 `pair_references`，改善参考窗多样性 | 作为将来的单变量数据臂，先核身份与 split |
| MOSS：标点、空白等纯文本扰动 | 不改音频、不使用合成语料，可测试输入鲁棒性 | 仅在有真实失败形态后做小比例单变量实验 |
| k2-fsa/OmniVoice：降质 prompt、干净 target | 与现有 `ref_robustness` 的结构相同 | 复用已冻结阶段 0；不擅加噪声/混响档 |
| IndexTTS2：同人参考/目标、情绪阶段训练 | 可借“中性参考→情绪目标”的数据关系 | 与 timbre_v1 既有候选一致，须等可信表演语料 |
| Ming：LoRA 之外独立训练 stop/head 模块 | 给 EOS 解耦实验提供工程参照 | 与 dots EOS 假设合并设计，不另起重复训练轮 |
| IndexTTS2.5 / CosyVoice：GRPO / DiffRO | 有后训练思路，但模型表示、奖励和成本均不同 | 暂缓；先解决数据与可校准验收 |
| Qwen3-TTS：高质量 CPT、人类偏好 DPO、GSPO | 强化“干净核心优先”和偏好数据价值 | 不在当前连续 latent 架构上直接套用 |
| MOSS/Index：token 数时长控制 | VoxCPM2 没有对应条件通道和推理契约 | 不属于当前 LoRA；不能靠改 YAML 获得 |
| LongCat：训练/推理音量预处理一致性 | 可审计本项目训练与服务的实际编码器输入是否一致 | 不照搬逐条 −6dBFS 峰值归一，保留按已验证说话人整体增益 |
| LongCat：prompt 噪声轨迹逐步重写 | 是其整段 NAR CFM 的特定失配修复；VoxCPM2 条件路径不同 | 只作审计假设，不无证据声称 VoxCPM 存在同一 bug |
| LongCat：APG | 可作为高 CFG 伪影的独立采样器研究 | 不与 CFG-zero-star 直接叠加，不占普通 LoRA 数据臂 |
| Index：语种边界/token embedding | 需要新语种条件或逐 token 标音前端 | 不改当前无 language token 的 VoxCPM2 架构 |
| MOSS：RVQ channel loss；CosyVoice/Qwen：codec 训练 | VoxCPM2 使用连续 AudioVAE latent，监督形式不同 | 不移植，不借其数值调当前 loss |
| dots：SOAR / MeanFlow / EOS detach | 原理可研究，已有专篇 | 按专篇顺序，不因本文提前或扩预算 |

### 1. MOSS：最值得借的是数据构造，不是 8B 训练参数

#### 1.1 真人短词和短句覆盖

[MOSS-TTS 技术报告](https://arxiv.org/abs/2603.18090) §5.1.3 明确把 dictionary-style
单字、单词录音作为独立补充，指出自然网络语料缺少这些输入会导致超短输入不可靠。
这与本项目「长朗读训练在短 cue 上出分布」的历史实测方向一致。

可迁移边界：

- 当前仍优先使用**准确转写的真人 3–6s 片段**及 MMS-FA 停顿切分，这已在 r49/r50 路径上产生有效结果。
- MOSS 的“单字/单词”不等于可以直接给现有 VoxCPM2 塞入亚秒音频；本项目加工入口仍有 3s 下限。
  真要覆盖更短真人样本，必须另行验证 packer、patch、stop 监督和长度门，不能删除守卫后静默训练。
- Confucius4 也使用额外数据覆盖极短输入，但其中包含合成语音；本项目只接受其“覆盖缺口”的问题定义，
  **不接受用合成音频补量的做法**。

#### 1.2 同说话人、多时间窗参考构造

MOSS §5.1.3 对同一说话人的其他片段随机裁出多个参考窗，再用 WavLM 相似度选择候选。
它解决的是“参考长度与位置变化下仍能提取稳定音色”，不是身份发现。

本项目可借用的最小版本：

- 先完成现有身份/session/原音频隔离，只在 `speaker_verified=true` 的同一说话人内部选 ref；
- 继续使用不同 `origin_audio`，不把同条录音裁成 target/ref 伪装成独立条件；
- 在当前允许的 3–10s 范围内改变参考起点、长度和录音，不把 MOSS 的 30s 上限搬过来；
- 若要借鉴声纹排序，只能将它作为**已验证同人的候选质量排序**，并保留随机窗臂作对照。
  不得像通用聚类那样把高分当身份证据；本项目已有“名义异人也会高分”的反例。
- 还需防止“只挑与 target 声学条件最像的 ref”降低跨录音、跨语种鲁棒性；生产是中文/英文参考到目标语，
  不能只用同语种、同环境近邻训练。

这与当前 `src/voxft/data/pipeline.py:796-822` 的随机参考选择相比，新增价值是**参考窗覆盖策略**，
不是更换配对身份规则。只有形成明确假设后才做单变量数据实验；不同时调整 ref 比例、语种配比和普通超参。

#### 1.3 纯文本扰动：可以借，但不能伤正常标点和 EOS

MOSS 对已验证音频—文本对只做文本侧扰动：连续/混合标点、异常空白、标点缺失和少量脏字符，音频不变。
这属于输入鲁棒性增强，不属于合成语音。

对 VoxCPM2 可形成的假设是：少量这类样本可提高对真实异常输入的容忍度，同时正常文本仍由原干净核心保护。
但必须遵守：

- 先存在真实失败 case 再立项，不为“增强鲁棒性”泛泛扩数据；
- 保留原始准确文本、变换类型、随机种子和来源，clean/augmented 可分别审计；
- 不把句末标点随机删除当作修复句末专名重复；这会同时扰动韵律和停止条件；
- 不在推理侧改写用户文本，也不把训练增强解释成生产 normalizer 修复；
- 验收必须另含正常标点、短 cue、句末专名和多读/少读，而不只看平均 CER。

#### 1.4 原音质量评估与模板一致性比新增阈值更重要

MOSS 在**降噪前原音**上计算 DNSMOS / AudioBox PQ，以免增强器改变质量估计。
这与本项目“分离派生音可能受损、保留独立合格原音”的实测一致。可保留的原则是：

- 原音与派生音分别留存检查；不能因增强后指标更高就覆盖原音结果；
- 不直接复制 DNSMOS>2.8、PQ>6.5 或 Confucius4 的跨 ASR<2.5% 为本项目硬门，
  这些模型、语言和音频分布不同；现行双 ASR CER≤0.05 计划仍须先测产出率与误拒；
- 对 code-switch 和近亲语种，不把“ASR 语种=文本语种”当独立口音证明。

MOSS 的[公开 SFT 文档](https://github.com/OpenMOSS/MOSS-TTS/blob/main/moss_tts_delay/finetuning/README.md)
还给出两个有用警示：

- 模板/processor/训练打包与推理不一致时，**训练 loss 可以正常而推理仍崩成乱码**。
  本项目应继续把 reference-only 的 `[103 ref 104][text][101 target 102]`、loss mask、stop 标签和实际推理路径一起验收。
- 它支持预编码 target/ref audio codes、checkpoint 携带推理配置和代码。
  本项目已有严格 LoRA 配置与 merge 检查；编码缓存只属于提速工程，当前训练远短于评测，不应优先改写数据链。

MOSS v1.5 的[语言标签](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-v1.5)还提供了一个数据打包警示：
31 语仅属于 8B Delay v1.5 和 4B Local-Transformer v1.5，th/tl/vi 是续训新增，id 不在表中；
官方要求已知语言显式填写完整名称，省略标签可能让部分语种退化。它提示训练、缓存和推理必须保留同一语言元数据，
**不是给当前 VoxCPM2 临时增加 language token 的理由**。这些新增语种没有公开分语种质量数据，也不能据此批准引擎切换。
版本上仅 Local 4B v1.5 是 48kHz 双声道，8B v1.5 配置仍为 24kHz 单声道，不能混写 tokenizer 或输出规格。

MOSS 的 RVQ channel loss、8B 优化器设置、四阶段大规模预训练和显式 `tokens` 时长通道都不直接适用于当前 LoRA。
尤其其 P2 强化克隆、P3 恢复平衡、P4 扩长上下文是**百万小时级预训练课程**，不是对 r50 重排 epoch 的依据。

### 2. Confucius4 / IndexTTS：跨语言与情绪数据关系可参考

#### 2.1 Confucius4：同人不同录音与分语种平衡，现有纪律已覆盖

[Confucius4-TTS 报告](https://arxiv.org/html/2608.11650)采用同一说话人的不同录音作为 target/ref，
联合训练说话人编码器，再冻结 T2S 训练声学模块；同时进行多系统 ASR 过滤和按语种重采样。

对本项目有效的部分：

- 同人不同录音、参考条件训练、分语种采样都与现有路线一致，支持继续补可信 ref，而非伪造身份；
- 其参考克隆与 continuation 是两种不同质量路径，不能把 continuation 分数当本服务 reference-only 证据；
- 公开源码中的长参考随机裁窗可作为 MOSS 参考窗策略的另一处实现参照。

不能移植的部分：

- 可学习 speaker encoder、语义 codec、S2A prompt 及语言指令不是现有 VoxCPM2 的 LoRA 面；
- 论文使用每语种约 1000h 合成语音补短尾，本项目合成语料红线不变；
- 语种均衡不意味着复制新的重采样公式，现行五语种配比仍须单独冻结并记录实际时长份额；
- [T2S 数据集实现](https://github.com/netease-youdao/Confucius4-TTS/blob/main/confuciustts/dataset/t2s_dataset.py)
  对任意单条异常会随机换样继续，这不是本项目应借鉴的容错方式；现有原则是保留失败并显式中止/隔离。

#### 2.2 IndexTTS2：情绪/身份解耦需要数据关系，不只是标签

[IndexTTS2 报告](https://arxiv.org/html/2506.21619)的做法包括：

- 同一说话人至少两条录音，分作 prompt 与 target；
- 先用全量数据建立基础能力，再用高质量情绪数据训练情绪条件，最后冻结条件器做全量稳健化；
- 用 GRL 和说话人分类器让情绪 embedding 去掉说话人信息；
- 用独立情绪参考和自然语言情绪控制降低对目标语情绪数据的需求。

VoxCPM2 没有 IndexTTS2 的独立情绪 audio channel、speaker perceiver 或 GRL，因此不能直接复制其损失。
可借鉴的是更朴素的数据关系：**同一已验证说话人的中性参考 → 情绪目标**，并用 plain/control 与音色一致性共同验收。
这正是 timbre_v1 已列的候选之一，不是新增即时任务。Basis 等来源未获访问、文本与 steer 未核实前，不能伪造这种配对。

IndexTTS2 的随机变速增强只可作为低优先级研究项：它可能扩充语速覆盖，但不等于可强制满足任意字幕窗，
还可能改变自然度和音色。译文物理不可行仍由 DIS retranslation 解决，不开“变速数据→精确时长”的隐含承诺。

#### 2.3 IndexTTS2.5：多语对照方法值得学，语种槽位不值得硬搬

[IndexTTS2.5 报告](https://arxiv.org/html/2601.03888v5)在相同数据、优化器和 100K-step 预算下比较了
语种边界、逐 token 语种 embedding、自然语言语种指令三种策略。值得借鉴的是**同条件拆解语言建假设**，而不是某个赢家数值。

- 当前 VoxCPM2 已支持目标文本 tokenizer，且无现成 language token；不因这篇论文临时增加语种 embedding。
- TH 句内外文和 TL Taglish 应先由真实文本、TN/读音表和母语评审定位；逐 token 语种标注需要额外前端，
  不是普通 LoRA 的免费能力。
- 数据管线中的“只有检测到伴奏才做 Demucs 分离”与本项目派生损伤经验一致；不要恢复全量无差别分离。
  其“短段合并到最长 25s”服务长文目标，与当前短 cue 缺口相反，不能照搬。

### 3. k2-fsa/OmniVoice：参考降质和任务专属模块可借，许可仍不放开

> 这里的 OmniVoice 是 k2-fsa 的 600+ 语模型，不是生产服务同名仓库。

[论文](https://arxiv.org/html/2604.00688)和[训练/LoRA 文档](https://github.com/k2-fsa/OmniVoice/blob/main/docs/lora_finetuning.md)
提供两类参考：

1. **prompt denoising**：给参考注入噪声/混响，target 仍保持干净，让模型学习从差参考保留身份而不复制环境。
   这与本项目 `docs/ref_robustness.md` 的“降质 ref → 干净 target”完全同构。
   当前已冻结 profile 只有 babble/lowpass/combo，且明确排除背景噪声和混响；外部论文支持该方向，
   **不自动改写冻结矩阵**。先按现有阶段门判断基线是否有可测退化，再决定是否另立扩展计划。
2. **LoRA + 任务专属模块全量训练**：其 PEFT LoRA 除 attention/MLP 外还保留 audio embeddings/heads 可训练。
   对 VoxCPM2 的启发是“适配器与任务头可分开管理”，可辅助设计 stop head 实验；
   但它是离散多 codebook 的非自回归模型，audio head 与 VoxCPM 的 stop head 并不等价。

其 full-codebook random masking 依赖离散 NAR 结构，不能移植到 VoxCPM2。
语种 repetition 的 `beta=0.8` 也是其 581k 小时、600+ 语种的选择；当前项目已有按有效时长的显式配额，
不复制该数值，不靠超额重复解决少数语种真实音频不足。模型权重 CC-BY-NC 和合成/数据纪律不因方法可借鉴而改变。

### 4. RL / 偏好优化：保留为后训练方向，当前不开

#### 4.1 IndexTTS2.5 GRPO

IndexTTS2.5 §3.3 对每个输入采样 4 个候选，用冻结 ASR 的 WER 和说话人验证相似度构成奖励，
对 text-to-semantic 模块做 GRPO。其公开结果证明的是其五语种模型上的收益，不含本项目东南亚语种，也不是 r50 对照。

若将来研究 VoxCPM 后训练，至少要增加当前真正关心的**多读、少读、时长失控和身份回退**惩罚，
并按语种校准 ASR；不能只优化 WER+SIM。训练时的多候选成本也必须单独计量，不能把训练 rollout 与生产重试混为一谈。

#### 4.2 CosyVoice：奖励投机是公开实证，不是假设

[CosyVoice3 报告](https://arxiv.org/html/2505.17589)的 DiffRO 用 Token2Text、Gumbel-Softmax 和 token-level KL
直接优化离散语音 token。VoxCPM2 是连续 AudioVAE latent + DiT，不存在可直接替换的 Token2Text 离散目标。

更重要的是其 §5.4 明确报告：

- RL 改善内容指标时，部分声纹指标略降；
- 加入说话人奖励可能反过来提高 WER；
- 加入情绪奖励可能损害发音；
- 难例、 rare words、绕口令和重复词上的改善更弱。

这与本项目 r50 已有“内容改善伴随 ERes2NetV2 音色代价”的现实风险一致。
所以多奖励并非天然解决问题，任何后训练都必须保留固定 r50 基线、分语种无语种退化和母语盲听。

[CosyVoice2 公开 GRPO 配方](https://github.com/FunAudioLLM/CosyVoice/tree/main/examples/grpo/cosyvoice2)
是另一条实现：语音 token 经声学模型解码后用 SenseVoice 计算拼音级奖励。
它不是 CosyVoice3 DiffRO 的同一算法，也只提供中文结果，不能外推到 th/tl/id/vi/en。

#### 4.3 Qwen3-TTS：高质量 CPT 与人类偏好值得参考，DPO 不是现成开关

[Qwen3-TTS 报告](https://arxiv.org/html/2601.15621v1)采用通用预训练→高质量数据 CPT→长上下文扩展，
后训练再做人类偏好 DPO、规则奖励 GSPO 和轻量说话人微调。

对当前项目有支持作用的是：

- 先保住准确、干净核心，再谈偏好或规则优化；高质量 CPT 的结论与 r53 的“脏增量有害”方向一致；
- 若长期积累可靠的同输入人工胜负对，人类偏好数据比单一声纹/ASR 自动奖励更有价值；
- 但 VoxCPM2 连续 latent + 扩散生成的序列概率不等同 Qwen 离散 token 概率，DPO/GSPO 不能直接对现有 LoRA 开关启用。

当前不建设 RL/DPO 训练链，不用合成偏好伪造人工反馈，也不把历史“A/B 差不多”改写成有方向的偏好对。

### 5. Ming + dots：把停止头实验设计得更具体

[Ming 官方 SFT](https://github.com/inclusionAI/Ming-3.0-tts/tree/main/sft)同时支持 full/LoRA，
默认允许单独训练 `linear_proj_audio`、`flowloss`、`stop_head`、`spk_head`，并冻结音频 codec。
其[训练实现](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/sft/model.py)还分别记录 flow/stop loss。

对本项目的价值是证明“backbone 适配器之外，停止头可作为独立训练面”是工程上可行的。
VoxCPM2 当前实际结构仍是：

- `stop_proj + stop_head` 从未 detach 的 `lm_hidden` 计算停止 logits；
- 普通 r50 LoRA 不训练这些停止模块；
- reference-only packer 只在最后目标位置标停止正例，target 之外不算损失。

因此可将 dots 的 EOS detach 假设和 Ming 的模块选择合并为一个**后续独立小实验**：

- 冻结 AudioVAE 与声学 DiT，比较只解冻 `stop_proj/stop_head`、以及 detach 后训练停止头的差异；
- 使用准确文本、完整边界、短句和句末专名案例，保留正常长句与 plain/reference-only 回归；
- 首轮不改变停止标签定义；Ming 的末端三个位置 ignore、0.01 stop 权重等是其自身设计，
  若未来要改标签或权重，必须另设单变量，不能混进首个实验；
- 直接验收尾部多读、提前停止、正文完整性、多 seed 稳定性及音色回退，不以 stop loss 下降晋级。

Ming 的 `speaker_dropout=0.5` 是其全局说话人向量条件 dropout；VoxCPM2 使用音频前缀且已有 plain/带 ref 混合，
不能复制数值或声称同义。其 `min_duration=1.0`、LoRA rank、学习率等同样不是 VoxCPM 的推荐值。

SOAR、MeanFlow 和 dots 的 detach 证据边界继续以专篇为准：SOAR 先测 off-trajectory 误差，
MeanFlow 只做质量稳定后的独立加速项目；三者不能合并成一轮“全面修复”。

### 6. LongCat-AudioDiT：可借预处理审计与采样器假设，不是新 LoRA 配方

[LongCat-AudioDiT](https://github.com/meituan-longcat/LongCat-AudioDiT)是 Wav-VAE + 整段非自回归 DiT 的中英双语模型，
公开树只有模型定义、权重转换和推理；[论文](https://arxiv.org/html/2603.29339v1)的最终训练规模为 100 万小时中英文。
官方在 [issue #23](https://github.com/meituan-longcat/LongCat-AudioDiT/issues/23)只建议自行用 Flow Matching 单 loss 微调，
没有发布可直接复现其预训练的完整训练工程。因此本节保留方法边界，不搬其数据规模、学习率或模型结构。

#### 6.1 先审计训练/推理预处理是否一致，不复制其归一化数值

官方 2026-10-15 更新承认：训练数据全部做过 `load_audio` 的音量归一化，早期公开推理却漏掉该步骤，
由此产生训练/推理失配。对本项目可操作的不是照抄 −6dBFS，而是核对同一模型输入在训练与服务两端的：

- 重采样、单声道转换、裁边、VAD、padding 与归一化顺序；
- 训练打包缓存和实际服务编码器输入的采样率、PCM/增益指纹；
- 参考音与目标音分别经历了哪些处理，旧缓存是否仍对应同一有效预处理。

当前项目按**已验证说话人整体增益**保留条间强弱，禁止逐条峰值归一化抹掉表演动态；
LongCat 的 `normalize_volume(-6)` 还会 clip 到 [-1, 1]，不能直接替换现有数据链。
只有发现实际不一致才立项修复，不为“对齐别家配方”改变合格语料。

#### 6.2 prompt 噪声轨迹修正：有官方消融，但不能直接判定 VoxCPM 有同一问题

LongCat 训练只对 masked target 区计算 CFM 速度损失。推理时若让 prompt 区也随模型预测更新，
其速度没有训练约束，prompt 噪声轨迹会漂移；官方每步用理论值重写 prompt 区，
并在无条件分支同时去掉 clean/noisy prompt 条件，避免参考声学信息泄漏。

其 1B Seed-ZH 消融中，完整方案相对保留失配的版本为 CER 1.18 vs 1.21、SIM 0.812 vs 0.769、
UTMOS 3.16 vs 2.83、DNSMOS 3.40 vs 3.34。这支持“检查 prompt 区状态和无条件分支”的研究方向，
但数值仅属于 LongCat。

VoxCPM2 是 LM 逐 patch 生成后调用局部 DiT，`UnifiedCFM` 的 `mu`/`cond` 含义、时间方向和条件屏蔽均不同，
并已有 CFG-zero-star 的 `optimized_scale`。不能将 LongCat 的 prompt 区公式贴到现有求解器，
也不能仅凭两篇模型都使用 CFM 就宣称当前参考链存在漂移 bug。若未来有固定输入的可复现异常，
先做条件张量与求解轨迹审计，再决定是否需要独立采样实验。

#### 6.3 APG 只做独立推理研究，不与现有 CFG 机制混成一轮

LongCat 的 APG 将 guidance residual 分成平行/正交分量并压低平行项。
其官方消融里，相对普通 CFG 的 CER/SIM 均保持 1.18/0.812，UTMOS 3.06→3.16、DNSMOS 3.38→3.40；
这是自动声学指标的有限改善，不是本服务听感或金属音修复证据。

对 VoxCPM2 只能形成后续**无训练、固定输入、多 seed 的独立采样器假设**：

- 不与 CFG-zero-star 默认叠加，不同时改变 CFG、步数、LoRA 或参考预处理；
- 若进入服务实验，必须有请求级开关、有效参数回显和缓存键覆盖，默认生产不变；
- 验收保留正文完整、身份、声学异常、时长和完整请求延迟，不能只看 UTMOS/DNSMOS；
- 当前 EOS、SOAR、MeanFlow 和普通 LoRA 数据臂不因此提前、合并或扩预算。

#### 6.4 其余结构不直接迁移

UMT5 last hidden + raw word embedding、ConvNeXt 文本细化、mHuBERT REPA、Wav-VAE 维度/帧率联合重训，
都属于 LongCat 的新底座设计。论文明确 REPA 主要加速收敛而未提升生成质量；
Wav-VAE 重建更好也不保证 TTS 更好。这些结论可避免“只优化重建指标”的误判，
但不要求修改 VoxCPM2 的 MiniCPM 文本条件、连续 AudioVAE 或冻结 codec 策略。

### 7. 没有新增可复现训练方法的条目

| 模型/引擎 | 本次核到的边界 | 对 voxcpm_finetune 的处置 |
|---|---|---|
| Chatterbox V3 / Turbo / Nano | 官方公开树以推理代码为主，未找到官方训练入口；单语种包和 10→1 步蒸馏只有结果描述，且项目已停止维护 | 不从第三方补丁反推官方配方；只保留“单语种精调/低步数解码”研究方向 |
| Dia-1.6B | 官方公开树未找到训练入口，模型卡只有推理与克隆示例；英文对话和非语言标签不构成多语训练配方 | 不借鉴超参；非语言标签须另有真实、准确标注才可研究 |
| CSM-1B | HF 卡有通用 Trainer 示例，但明确非英语能力有限，没有目标语种的完整训练数据配方 | 不新增路线 |
| OuteTTS | 模型卡列出 Llama 训练参数与 10K 微调样例，但新增组件为 CC-BY-NC-SA，且无目标东南亚语种覆盖 | 不搬训练参数，不使用其输出补量 |
| MOSS-TTS-Nano | 有完整 SFT 入口，但基本沿用 MOSS 的编码、teacher forcing 与字段打包，没有新的目标语种证据 | 只作同族工程参考，不重复建文档或实验 |
| Breeze / 其他预设音或运行时封装 | 没有可改变 VoxCPM 训练的新公开方法；原许可和语种限制不变 | 不进入训练计划 |

### 8. 建议顺序：新增方法不得打断已确认主线

1. **当前不变**：vi/en 备料、五语种新配比、准确转写、MMS-FA 短片段、Basis 申请与母语评审优先。
2. **数据候选仍须逐个单变量**：
   - 已有主线的准确短句继续；
   - 有可信同人覆盖后，再评估多时间窗/跨录音参考；
   - 有真实异常输入证据后，再评估纯文本扰动；
   - 有可信中性/情绪同人录音后，再评估中性 ref→情绪 target。
   每项都不得同时改变 r50 普通超参或其他数据维度。
3. **ref 鲁棒性沿用既有阶段门**：先证明降质参考造成可测退化，再决定是否训练；不因 k2-fsa 论文直接扩展 profile。
4. **结构研究保持独立**：EOS 停止头优先围绕已冻结的句末专名/短 cue 风险；SOAR 先做无训练诊断；
   MeanFlow 仅用于质量稳定后的降步数。LongCat 的 prompt 轨迹与 APG 只在独立采样问题有证据后排期，
   不与上述训练臂合并，也不默认修改生产采样器。
5. **RL/DPO/GSPO 暂缓**：只有可靠偏好/奖励、足够独立开发集和完整成本预算均具备时再立项。
6. 所有训练臂均沿用现行生产口径、分语种、≥5 seed、按句聚类和一次性留出要求；
   已反复使用的开发集不能继续冒充最终独立验证，母语未评项仍保持未知。

**本文的最终建议是“补充数据构造与实验假设”，不是重启超参搜索，更不是马上开一轮 RL 或全量训练。**

### 主要官方来源

- [MOSS-TTS 技术报告](https://arxiv.org/abs/2603.18090)；[MOSS-TTS-v1.5 模型卡](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-v1.5)；[Local-Transformer-v1.5 模型卡](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5)；[MossTTSDelay SFT](https://github.com/OpenMOSS/MOSS-TTS/blob/main/moss_tts_delay/finetuning/README.md)；[训练打包实现](https://github.com/OpenMOSS/MOSS-TTS/blob/main/moss_tts_delay/finetuning/dataset.py)
- [LongCat-AudioDiT 技术报告](https://arxiv.org/html/2603.29339v1)；[官方推理实现](https://github.com/meituan-longcat/LongCat-AudioDiT)；[预处理更新说明](https://github.com/meituan-longcat/LongCat-AudioDiT#updates)；[微调边界](https://github.com/meituan-longcat/LongCat-AudioDiT/issues/23)
- [IndexTTS2 报告](https://arxiv.org/html/2506.21619)；[IndexTTS2.5 报告](https://arxiv.org/html/2601.03888v5)
- [CosyVoice3 报告](https://arxiv.org/html/2505.17589)；[CosyVoice2 GRPO 配方](https://github.com/FunAudioLLM/CosyVoice/tree/main/examples/grpo/cosyvoice2)
- [Qwen3-TTS 报告](https://arxiv.org/html/2601.15621v1)
- [Ming-3.0-TTS SFT](https://github.com/inclusionAI/Ming-3.0-tts/tree/main/sft)；[LoRA 配置](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/sft/configs/dense_lora.yaml)
- [Confucius4-TTS 报告](https://arxiv.org/html/2608.11650)；[官方训练/数据代码](https://github.com/netease-youdao/Confucius4-TTS)
- [k2-fsa/OmniVoice 报告](https://arxiv.org/html/2604.00688)；[训练与微调入口](https://github.com/k2-fsa/OmniVoice/tree/main/examples)；[LoRA 文档](https://github.com/k2-fsa/OmniVoice/blob/main/docs/lora_finetuning.md)
- [dots.tts 技术报告](https://arxiv.org/html/2606.07080)；本项目[专项分析](tts_finetune_deepdive_20261123.md)
- [Chatterbox 官方仓库](https://github.com/resemble-ai/chatterbox)；[Dia 官方仓库](https://github.com/nari-labs/dia)；[CSM 模型卡](https://huggingface.co/sesame/csm-1b)；[OuteTTS 模型卡](https://huggingface.co/OuteAI/Llama-OuteTTS-1.0-1B)
