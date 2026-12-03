# 差参考音鲁棒性：计划、基线与阶段 2

> 2026-12-03 由 3 份文档原文合并（标题各降一级，内容未改）；原文件名见各节注释。


<!-- 原 docs/ref_robustness_plan_20261012.md -->
## 差参考音鲁棒性：阶段 0 冻结口径（2026-10-12，2026-10-19 按语种收缩修订）

> **2026-10-19 修订**：vi/ms 退出目标语种（只剩 th/tl/id + zh/en 回放），本文的抽样口径、
> case 文件名与生成量已同步改写；**冻结的实现口径（profile 参数、SIR 定义、守卫、确定性）
> 一个字未动**。GPU 仍是暂停状态，阶段闸门原文保留。

### 目标与边界

线上参考音不总是干净的：已观测到多人声参考（T02 听评）与低 SNR 参考（`mtg2i2m` 首句
4.27dB）。**目标：传入质量较差的参考音时，生成音频仍保持较好的内容与音质。**
用户（2026-10-12）明确允许为此牺牲部分参考音一致性——speaker_sim 全量记录但放宽门禁，
只记录、不作否决。

- **只动模型侧**：训练数据增强（降质 ref 配对干净 target）。训练打包
  `[103 ref 104][text][101 target 102]` 的 loss 只算 target
  （`third_party/VoxCPM/src/voxcpm/training/packers.py:process_tts_data_with_ref`），
  给 ref 加噪不会把噪声教进输出目标，反而教模型「条件脏也要出干净音」。
- **不改** OmniVoice/DIS 推理链路，不引入 ZipEnhancer，不动 `third_party/VoxCPM`，
  不开 `enable_proj`。
- 分阶段：阶段 0 全部本地 CPU（本轮完成）；阶段 1（GPU 基线量化）与阶段 2/3
  （A/B 训练验收）进入前都要用户确认。

### 用户圈定的两类退化（不加第三类）

1. **多人声/串音（babble）**：他人语音低电平混入参考，按 SIR（信干比）分两档。
2. **发闷/频带受限（lowpass）**：零相位低通，按截止频率分两档。
3. 另加一个**组合档**（先串音再低通）——真实差参考常两者叠加。

明确不加背景噪声/混响退化；用户没圈的不做。

### 冻结 profile 矩阵（`src/voxft/data/ref_degrade.py: PROFILES`）

| profile | kind | 参数 | severity |
|---|---|---|---|
| `babble_sir15` | babble | SIR=15dB | moderate |
| `babble_sir8` | babble | SIR=8dB | severe |
| `lowpass4k` | lowpass | 截止 4000Hz | moderate |
| `lowpass3k` | lowpass | 截止 3000Hz | severe |
| `combo_babble8_lp3k` | combo | SIR=8dB + 截止 3000Hz | severe |

冻结实现口径（改动必须连同本文档一起改）：

- **SIR 定义**：`20*log10(rms(ref_voiced) / rms(interferer_scaled))`。ref 侧取**有声段**
  RMS——帧 RMS（`pipeline._frame_rms` 同口径：25ms 帧、hop=帧长/2）p40 以上帧覆盖的
  样本；干扰侧取拼到等长后的整段 RMS。按有声段定标是因为参考首尾静音会稀释整段 RMS，
  同一标称 SIR 下短参考的实际串音会更响。干扰源确定性选 1–2 条，随机起点循环/截断到
  等长后按目标 SIR 缩放相加。
- **身份守卫**：干扰源**拒绝** speaker 等于 ref_speaker 或 origin_audio 等于 ref_origin
  的条目（过滤后为空抛 ValueError，不静默降级成无干扰）。训练侧干扰池只取同一
  train split 内 `speaker_verified=true` 的行，val 行绝不入池。
- **低通**：`scipy.signal.butter(4, cutoff, fs=sr)` + `filtfilt` 零相位（scipy 是
  librosa 传递依赖，不新增依赖）。
- **电平**：所有 profile 末尾把整段 RMS 对齐回原始 ref（只改「质」不改电平，生产侧
  本就有电平对齐），峰值 >0.99 时整体回退到 0.99 防削波。长度不变，`ref_duration`
  不失效。
- **确定性**：同一 (wav 内容, profile, seed) 逐字节一致；随机性全部来自
  `np.random.RandomState(seed)`。批量入口的 per-(文件, profile) seed =
  `sha256(f"{seed}:{src_sha256}:{profile}")` 前 8 字节转 int（`derive_seed`），
  不依赖调用顺序与进程状态。
- **sidecar**：批量产物追加写 `<out>/degradations.jsonl`（读旧合并后原子写回，utf-8），
  记录 source sha256 / profile / seed / 实际参数（sir_db、cutoff_hz、
  interferer_origins、level_gain_db、clipped）/ dst。原文件不动。

### 阶段 1 评测集口径（已冻结，wav 待远端生成）

- 来源：`eval_cases/omnivoice_prod_v2.jsonl`（2026-10-19 过滤后 118 条），筛 lang ∈ {th,tl,id}，
  seeded(42) 每语种抽 6 条 = **18 case**；ref 沿用各 case 原 ref（zh/en/tl 分布不变，
  抽样后实际覆盖 **9 条唯一 ref**，ref_lang 分布 zh 5 / en 7 / tl 6）。
- 条件矩阵：clean（对照）+ 5 个 profile = 6 份
  `eval_cases/refrob_20261019_<condition>.jsonl`。case_id 与原 case 相同，跨条件靠
  报告间 (case_id, seed) 配对；非 clean 条件的 `ref_audio` 指向
  `refs_degraded/<condition>/<原 basename>`（相对路径），并加 `ref_audio_original` /
  `ref_degradation={profile,severity}`；clean 条件仅追加 `ref_audio_original` 与
  `ref_degradation=null`，其余逐字段一致。
- 降质 wav 只落远端（CPU 即可）：在远端对 9 条被引用 ref 跑
  `python -m voxft.data.ref_degrade --manifest <refs.jsonl> --out eval_cases/refs_degraded
  --pool <干扰池.jsonl> --seed 42`（sidecar 留 `degradations.jsonl`）。
- 规模：18 case × 6 条件 × 3 seed × 2 模型（base/r8）= **648 次生成**（原五语种口径是
  30 × 6 × 3 × 2 = 1080），**低于**历史轮次的 990–1500 区间——省下的 40% 正是 vi/ms 那两档，
  不是把预算摊薄到更少样本上（每语种仍是 6 条）。评测口径沿用生产参数：
  cfg 1.8 / 20 步 / 禁重试 / `--shard` 并行后 `--merge`。
- speaker_sim **对原始干净 ref 计算**（衡量「脏参考下还保住多少身份」）。

#### 旧 20261012 集已作废，且新集不是它的子集 ⚠️

- 旧 6 份 `eval_cases/refrob_20261012_*.jsonl`（30 case = th/tl/vi/id/ms 各 6）已删除，
  重建为 `refrob_20261019_*.jsonl`（18 case）。**阶段 1 从未跑过 GPU，旧集没生成过任何音频**
  ⇒ 没有对照损失；需要旧文件时从 git commit `b8a768e` 取回。
- **新 18 条不是旧 30 条的子集**：th 与 tl 的抽样与旧集完全相同（各 6/6 重合），但
  **id 只重合 2/6** —— `select_cases` 用同一个 `Random(42)` 顺序抽样，删掉 vi 那一档挪动了
  id 的随机流。⇒ **不能拿新旧两集互比**，任何跨版本对照都必须重新生成两侧音频。
- `scripts/build_degraded_ref_cases.py` 的 `LANGS` 已同步改为 `("th","tl","id")`。

### 阶段 2/3 训练侧单变量设计

- 数据：`scripts/degrade_train_refs.py` 基于 r8 同源配比生成 `<name>_refrob/`——
  train.jsonl 带 ref 的行按 seed 选 **50%** 把 ref 换成降质副本
  （profile 按行确定性分配，五档各约 20%），行内记 `ref_audio_original` /
  `ref_degradation`；**val.jsonl 逐字节复制**，mix.json 原样复制，统计写
  `refrob_stats.json`。行集、split、文本、target 音频、配比、曝光全部不变，
  原数据集目录一个字节都不改。
- 两组同预算训练（沿用 r10/r11 小预算口径：train_hours=12、1 epoch、从官方基座新训、
  r=64/alpha=64/dropout=0.05、enable_dit、proj 关闭、lr 1e-4、save/valid 250）：
  **A 组**干净 ref 控制组（同预算重跑 r8 配方）、**B 组** 50% ref 降质，r8 本身作
  额外参照。**不续训 r8。**
- 验收（全部同 case 集同 seed 组）：
  - **干净回归**：完整 v2（**118 case** × 5 seed）A/B/base/r8，分语种红线 ΔCER>0.05、
    盲听负−胜≥2 且负≥3；**红线只判 th/tl/id 三个目标语种**（zh/en 回放段照旧记录，
    用于防灾难性遗忘），任一语种退化即整轮不通过。⚠️ 过滤前是 182 case，旧报告里
    含 vi/ms 的**总体聚合**不可复现，只有 th/tl/id 的 `by_lang` 段可跨这次过滤对照。
  - **降质套件**：阶段 1 的 6 条件集上 B 相对 A/r8 的内容指标（CER/漏尾/多读）改善
    为主目标；配对抽样做声学盲听。
  - **一致性取舍**：speaker_sim 全量记录；干净条件下 B 相对 A 的 SIM 回退超过 run 间
    噪声（±0.009）要在结论里写明；降质条件下 SIM 下降属预期，只记录、不作否决。
    若 B 在降质条件下 SIM 反而优于 A 且内容指标改善，即是目标形态。

### 阶段闸门

- **基线无可测退化则不训练**：若阶段 1 实测降质 ref 下 base/r8 的内容/声学指标没有
  可测退化（相对 clean 条件的差异在噪声内），停止并向用户报告，不进入阶段 2/3。
- 每个 GPU 阶段进入前向用户确认；不通过则不晋级、保持 r8，产物与报告归档不改写。

### 明确不做

- 不改 `third_party/VoxCPM`；不动推理链路与生产参数；不开 `enable_proj`。
- 不加背景噪声/混响退化类型；不为凑比例伪造身份或用未验证说话人做干扰池。
- 不用合成成片 / `t_*` 测试数据做干扰源；不降质 target 音频；不动 val 集。


<!-- 原 docs/ref_robustness_baseline_20261020.md -->
## 差参考音鲁棒性：阶段 1 基线报告（2026-10-20）

> 冻结口径见 `docs/ref_robustness_plan_20261012.md`（2026-10-19 按三语种修订）。
> 本报告只回答一个问题：**降质 ref 对 base/r8 有没有可测退化**（阶段闸门），
> 不做任何训练质量结论。口音/自然度/情绪未验证。

### 执行事实

- 评测集：`eval_cases/refrob_20261019_<condition>.jsonl`，6 条件 × 18 case
  （th/tl/id 各 6，seed 42 抽样自 omnivoice_prod_v2 过滤后 118 条），
  case_id 跨条件相同，跨条件按 (case_id, seed) 配对。
- ref：9 条唯一 ref（ref_lang zh5/en7/tl6），全部按 SHA256 回溯到
  `fleurs_{zh,en,tl}_tc` **val** 行（origin_audio 已落 `refs_manifest.jsonl`）。
- 降质：远端 `python -m voxft.data.ref_degrade --seed 42`，5 profile × 9 ref = 45 条，
  干扰池 = `fleurs_{th,tl,id}_tc` **train** 6818 行（split 隔离，与 val 派生 ref 无重叠）；
  sidecar `eval_cases/refs_degraded/degradations.jsonl`（45 条，含实际 SIR/干扰源 origin）。
- 生成：base + r8（`/root/autodl-tmp/voxft_ckpt/lora_omni5_r8/latest`），
  cfg 1.8 / 20 步 / 禁重试 / seeds 42,43,44，共 **648 次生成全部完成**
  （2026-10-20 10:18–11:03，3 分片并行，驱动 `scripts/refrob_stage1_driver.sh`）。
- 代码：speaker_sim 本轮起对**原始干净 ref** 计算（commit `2b1ab8b`，含回归测试，
  本地/远端各 164 通过）。冒烟 2 条件 × 6 生成先行验证通过。
- 报告：12 份合并报告（各 54 条）在远端 `voxft_ckpt/eval/`，
  条件→报告映射 `refrob_20261020/report_map.jsonl`，配对统计 `paired_analysis.json`
  （bootstrap 10000 次、seed 42，case 内先对 3 seed 取均值再按 18 case 重采样）。
- 同一实例上本轮还按用户决定删除了 vi/ms 全部数据（raw 5 源 + processed 9 目录），
  autodl-tmp 可用空间 3.1G → 9.4G。

### 汇总表（每格 54 条 = 18 case × 3 seed）

| 条件 | base CER | r8 CER | base SIM | r8 SIM | base 尾静音 | r8 尾静音 |
|---|---|---|---|---|---|---|
| clean | 0.0746 | 0.0582 | 0.886 | 0.886 | 0.087 | 0.206 |
| babble_sir15 | 0.0924 | 0.0705 | 0.888 | 0.881 | 0.066 | 0.168 |
| babble_sir8 | 0.0943 | 0.0721 | 0.866 | 0.858 | 0.070 | 0.173 |
| lowpass4k | 0.0842 | 0.0700 | 0.859 | 0.859 | 0.096 | **0.460** |
| lowpass3k | 0.0852 | 0.0747 | 0.846 | 0.848 | 0.101 | 0.197 |
| combo | 0.0936 | 0.0861 | 0.846 | **0.836** | 0.098 | 0.204 |

漏尾率 0–0.056、多读率仅 combo/base 0.018，无量级差异。

### 配对差值（降质 − clean，case 内 3 seed 均值，18 case bootstrap 95% 区间）

**speaker_sim（对原始干净 ref）——最强信号：**

| 条件 | base ΔSIM | r8 ΔSIM |
|---|---|---|
| babble_sir15 | +0.0025 [−0.009,+0.015] | −0.0050 [−0.015,+0.006] |
| babble_sir8 | **−0.0199 [−0.031,−0.009]** | **−0.0281 [−0.039,−0.019]** |
| lowpass4k | **−0.0269 [−0.042,−0.014]** | **−0.0263 [−0.041,−0.013]** |
| lowpass3k | **−0.0401 [−0.058,−0.023]** | **−0.0381 [−0.053,−0.025]** |
| combo | **−0.0398 [−0.054,−0.025]** | **−0.0500 [−0.062,−0.039]** |

4/5 条件两模型均显著（区间不跨零）、随 severity 单调、幅度全面超过 run 间噪声 ±0.009；
中度串音（sir15）确实无感（区间跨零，符合 profile 设计预期）。

**CER**：5/5 条件两模型方向一致为正（+0.010 ~ +0.028），但 n=18 下区间全部跨零或贴零
（最差的 r8/combo +0.0279 [−0.0005,+0.0701]）——**方向一致、功效不足，记为弱信号**，
不作为闸门依据，留作阶段 2/3 改善幅度的对照基线。

**audio_sec（时长）**：串音类条件两模型一致**变短**（base sir8 −0.38s [−0.78,−0.04]、
combo −0.42s [−0.75,−0.12]；r8 combo −0.42s [−0.65,−0.21]）——差参考下模型倾向于少说话，
与 SIM 下降共同构成「脏条件 → 输出退缩」的形态。

**单点坏例**：r8 / lowpass4k / `id_nat_02` / seed42 → 17.92s 音频含 **15.16s 尾静音**
（clean 同条件 2.40s/0.00s），一句话带飞 r8 lp4k 整列尾静音均值（+0.254s、id 分语种
+0.812s）。属降质 ref 诱发的跑飞垫尾实例，正是阶段 2 想压的形态；已留在报告
（`lora_omni5_r8_latest_2dfa3cd35a014cfb91e0fdb70c09d2a7a…` 见 report_map）不删不改。

### 闸门结论：**有可测退化 → 满足进入阶段 2/3 的证据条件**

依据：SIM 在 4/5 降质条件下显著退化且随 severity 单调（两模型同形态）；
CER 方向一致但功效不足；时长退缩显著。「基线无可测退化则停止」的停止条件**未触发**。

### 阶段 2/3 待用户确认（含一处被迫的方案修订）

冻结计划写「基于 r8 同源配比生成训练集」，但 **r8 是五语种配比（含 ms/vi 各 17%），
且 vi/ms 数据本轮已按用户决定从远端删除**——r8 配方已无法原样重建，也不该重建。
建议修订为（其余按冻结计划不变）：

- A 组（对照）/B 组（50% ref 降质）都用**新三语种配比**（th/tl/id 各 28.3 分 +
  zh 10 + en 5，按有效时长），同预算（12h 目标音频、1 epoch、从官方基座新训、
  r=64/alpha=64/dropout 0.05、enable_dit、proj 关、lr 1e-4），唯一变量 = ref 降质；
  r8 作额外参照（它是五语种老配方，不在 A/B 配对内）。
- 验收：干净侧完整 v2（118 case × 3 seed 起）分语种红线 ΔCER>0.05（th/tl/id 任一
  退化即整轮不通过）+ 降质 6 条件套件看 SIM/时长退缩是否收窄；speaker_sim 全量记录。
- 训练伴随 wandb 桥接进程（连通性已实测通过，项目 liudunxu22-b/voxcpm-finetune）。
- 不通过则保持 r8、产物归档不改写。


<!-- 原 docs/ref_robustness_stage2_20261020.md -->
## refrob 阶段 2/3 结果：50% ref 降质训练（2026-10-20）——不晋级，保持 r8

### 2026-10-22 解释修正（不改历史产物与晋级决定）

原方案允许牺牲部分差参考一致性换输出质量，**降质侧主目标是内容/声学质量，不是 SIM 保持**。
下方当时的“主目标 SIM 未达成，所以不能改善”归因过强。现对原报告补做同 case/seed 的
直接 **B−A**，case 内先平均 3 seed，再按 case bootstrap；没有重生成、重评分或挑掉坏例。

重度 `combo_babble8_lp3k` 的 CER 差（负值更好）：

| 分组 | 独立文本数 | B−A | 探索性 95% 区间 |
|---|---|---|---|
| 总体 | 18 | −0.03205 | [−0.05610, −0.01287] |
| TH | 6 | −0.05633 | [−0.10227, −0.01871] |
| ID | 6 | −0.04135 | [−0.08046, −0.01413] |
| TL | 6 | +0.00154 | [−0.00306, +0.00587] |

总体差分中的差分 `(B降质−B干净)−(A降质−A干净)` 为 **−0.03641**
（[−0.05626, −0.01949]），与直接差分不同，不混用。**TH/ID 有局部内容信号，不是全路线阴性。**
但 TH 的六文本 clean 子集 B−A **+0.01404**、lowpass4k **+0.01561**，区间均为正；
ID lowpass3k **+0.02843**（区间跨零）。每语种仅 6 文本、区间未做多重比较校正，
不能外推普遍收益，也不能用总体均值抵消局部风险；声学盲听与母语质量均未验证。

因此保留历史“不晋级”，不按本次重分析自动换权重。后续先扩大独立验收与可信 ref 覆盖，
把 SIM 放回诊断位置，仍保留干净侧身份/换人风险检查。
独立产物 `/root/autodl-tmp/review_20261022/refrob_reanalysis.json` 含原报告/map SHA、
各语种内容/漏尾/多读/静音/语音占比/SIM 的配对结果；旧 `stage2_analysis.json` 未动。

### 以下为 2026-10-20 原始解释（保留用于追溯，以上修正优先）

> 前置：阶段 1 基线 `docs/ref_robustness_baseline_20261020.md`（闸门：有可测退化 ✓）。
> 本报告回答：「训练时把 50% ref 降质」能否让模型在脏参考下更稳。结论：**不能（在当前
> ref 覆盖下）**，B 组不晋级，生产保持 r8，全部产物归档不改写。

### 实验设置（唯一变量：B 臂 50% ref 降质）

- A=`lora_omni5_r12a_refrob_clean`（干净 ref 对照）、B=`lora_omni5_r12b_refrob_deg50`，
  同一份三语种混合（th/tl/id 各 28.3 分 + zh 10 + en 5，12h 预算，5705 行，
  ref 939 行全部来自 cv22 th/id 可信配对），同预算 357 步 1 epoch 从官方基座新训，
  r64/alpha64/dropout0.05/enable_dit/proj 关/lr 1e-4，val 逐字节相同。
  B 臂 470 行 ref 换成确定性降质副本（五档均布）。
- 配比修订说明：r8 五语种配方不可重建（vi/ms 数据已删、joint_omni8 实测 0 ref 行），
  经用户确认改用新三语种配比；r8 作组外参照。
- 训练各带 wandb 桥接（项目 liudunxu22-b/voxcpm-finetune）。val loss/total：A 0.9748 /
  B 0.9744（持平，符合预期——loss 只算 target，ref 降质本就不该显著改变它）。
- 验收：cfg 1.8/20 步/禁重试/seed 42-44；v2 全量 118 case × 4 模型（1416 次生成）+
  降质 6 条件 × {A,B}（648 次），base/r8 的降质数字复用阶段 1 同口径报告。

### 阶段 A：干净 v2 红线（相对 base，case 内 3 seed 均值 + bootstrap）

| 模型 | 总体 CER | th | tl | id | zh | en | SIM | 尾静音 |
|---|---|---|---|---|---|---|---|---|
| base | 0.0490 | 0.116 | 0.018 | 0.023 | 0.051 | 0.015 | 0.912 | 0.110 |
| r8 | 0.0440 | 0.095 | 0.015 | 0.018 | 0.074 | 0.020 | 0.918 | 0.188 |
| r12a | 0.0471 | 0.104 | 0.019 | 0.019 | 0.074 | 0.013 | 0.921 | 0.223 |
| r12b | 0.0455 | 0.101 | 0.019 | 0.021 | 0.061 | 0.015 | 0.920 | 0.228 |

分语种 ΔCER vs base 全部 ≤ +0.001 且区间上限远低于 +0.05 ⇒ **红线全过，无语种退化**。
r12a/r12b 干净侧 SIM（0.921/0.920）不低于 r8（0.918），**无一致性牺牲**（±0.009 噪声内）。
尾静音 0.22-0.23 略高于 r8 的 0.188（已知垫尾倾向延续，未恶化到量级差异）。

### 阶段 B：降质套件（Δ = 降质条件 − 同模型 clean；阶段 1 已证 base/r8 显著退缩）

**主目标 SIM 保持：未改善。**

| 条件 | base | r8 | r12a | r12b |
|---|---|---|---|---|
| combo ΔSIM | −0.040 | −0.050 | −0.056 | **−0.059** |
| lowpass3k ΔSIM | −0.040 | −0.038 | −0.038 | −0.035 |

B 在所有条件下与 A 同量级，combo 档反而略差 ⇒ 「脏条件教模型出干净音」在当前数据
形态下**没有发生**。

**内容指标的局部收益（真实但有限）**：
- combo 档 ΔCER：A **+0.045 [+0.016,+0.082]（显著爆发）** → B +0.009 [−0.011,+0.032]
  （回到噪声内）；babble_sir8：A +0.008 → B −0.018。
- combo 档时长退缩：base −0.418 / r8 −0.424 / A −0.311 / B −0.190（B 退缩最浅，
  区间仍重叠，弱信号）。

### 结论与边界

- **B 不晋级**：主目标（SIM 退缩收窄）未达成，内容收益仅限 2/5 条件且幅度小；
  干净侧相对 r8 也无优势（th 0.101 vs r8 0.095）。保持 r8 为生产权重。
- **诚实的阴性结果，且能归因范围有限**：ref 覆盖只有 16.5%（939/5705 行）且全部是
  cv22 th/id 说话人——「脏 ref → 干净输出」的训练信号可能太弱、语种覆盖不到 tl，
  不能据此判死整条 ref 降质路线；但按纪律不扩大预算重试，先记录。
- 若将来重试此方向的前置：把可信 ref 覆盖做上去（需要更多已验证同人语料，tl 是缺口），
  或先验证「ref 覆盖率」本身是杠杆。当前不做。
- 评测基线沉淀：base/r8 的 v2-118 × 3 seed 报告（本轮回流新跑的）已存档，
  **后续轮次验收只需跑新候选**，验收耗时减半。

产物索引：报告映射 `refrob_20261020/report_map_stage2.jsonl`、配对统计
`stage2_analysis.json`、降质 sidecar `r12b_refrob_deg50/degradations.jsonl`、
训练/验收日志 `refrob_20261020/logs/`（均在远端 autodl-tmp）。
