# TODO：配音质量改进（drama 非硬依赖）

> 只列本仓库的待办；2026-11-03 及更早的流水在 `docs/todo_history.md`。2026-12-15 清理：已结束的 r2–r55 实验脚本/测试已删
> （r53/r54/r55 的 build 脚本、driver、`stop_prob_probe`、`tl_tail_run.sh` 引用的旧入口等从 git 历史取），评测入口统一为 `python -m voxft.review`。

## 2026-11-19 推进排序（用户确认；细节见下方各节，不重复展开）

超参与规模已探完（配方固定 r50、加量/soup/Granary 加比重/换引擎均有否定证据，见作战手册 C 节与
AGENTS.md 2026-11-19 平替调研），剩余收益只在三处，按成本排序：

1. **零训练项先行（几乎零成本）**：
   - [x] timbre_v1 阶段 0 零训练杠杆（2026-11-19 完成，见 `docs/timbre_v1_20261119.md`）：cfg1.6/短参考/best_of=2 不上线；
     LoRA 强度 0.5 为候选（相似度 −0.017 vs 1.0 的 −0.047，CER 差异不显著），待 base vs r50 盲听包回填后再定。
2. **实例恢复后的数据主线**：vi/en 备料（下节命令）+ 五语种新配比设计冻结 + MMS-FA 停顿切分推广 TH/ID
   （TL 已实证短句严重 27→14）；只加准确转写小增量，伪标注源双 ASR 过滤 CER≤0.05。
3. **并行申请/闭环（不占 GPU）**：Basis global-emotions gated 访问（id/th/fil 真人表演 + 跨语言同人 ref，
   tl 可信 ref=0 的唯一现货出路）；Expresso en 访问核许可；母语评审包（ID/TH/TL）回传催办——
   不回传则任何语言质量结论都无法认证；UAT 新失败形态（句末专名重复）入评测集。

4. **[ ] VoxCPM submodule bump 冒烟（2026-12-03 核查，未执行）**：上游 `300e426` 仅预处理提速（`preprocessing_num_workers`）有用，
   但其按首行推断 schema；在 GPU 机用 r50 `train.jsonl`/`val.jsonl` 各跑一次旧/新 `load_audio_text_datasets`，
   行数、列、`duration`/`ref_audio` 一致才 bump，并在 `yaml_builder.DEFAULTS` 加 `preprocessing_num_workers: 8`。基座权重已是最新，无需更新。

5. **[ ] r56 三个单变量臂已备好、未训练（2026-12-03）**：`scripts/r56_single_var_run.py build|train rank32|maxdur12|mlp`（rank32/mlp 即 `yaml_builder.RECIPES`），训练后 `python -m voxft.review stage r56_<arm> <run_dir>`，
   各只改一处（r/alpha 64→32；剔 >12s 训练行；LoRA 加 gate/up/down_proj），其余 = r50。开机后按 r54/r55 流程：
   build → train → 短句筛 vs r50 → 新的未用开发集。maxdur12 会少总时长（plan.json 记各语种损失小时），结论须注明混杂。

明确不做：超参重扫、加量、同配方 soup、Granary 加比重、换引擎（无四条件全满足的开源平替）。

## ⏸ 2026-11-23 19:25 关机现场（下次开机先读这里）

**结论快照**：r50 仍是最佳（生产仍 r50，未改）。今日 r54（+TH 准确短段）短句/开发集均与 r50 平手；r55（剔时长/文本比极端行）
短句平手、开发集**未跑完**；p_stop 诊断否定停止失准；TH 短句约 13–19 条/模型是 ASR 拼写噪声（音形归一后各模型与 base 持平）。
本机备份：LoRA `checkpoints/r54_th_segments_20261123/`（`d7cdc92a…`）、`checkpoints/r55_ratio_trim_20261123/`（`f3de2f1f…`）；
远端结果/日志快照 `work/remote_snapshot_20261123/`（报告、plan、stage、TH 段清单、vi stats、driver 日志）。

**中断的远端任务与接续命令**（`/tmp/rsh` 封装见 AGENTS；代码同步用 AGENTS 的锚定排除 rsync）：
1. r55 开发集：dev_a 生成 448/450、dev_b 0/450。接续（生成按已有分片续跑，短句已完成会跳过）：
   `python -X utf8 -u -m voxft.review stage r55 /root/autodl-tmp/r55_ratio_trim_20261123`
2. TL 句末专名/Taglish 集（`/root/autodl-tmp/prod_review_20261103/tl_tail_cases.jsonl`，60 case×5 seed）未跑：
   `python -X utf8 -u -c "from voxft import review; review.run_cases(['tl_tail'], ['base', 'r50'])"`（生成+ASR+报告，可续跑）。
   分析：统计 name_final 子集尾部多读（over_read、末词重复）与 taglish 子集 CER。
3. cv22_en 加工中断（4350/6000 扫描、保留 2647）：先删 `processed/cv22_en_20261123` 再重跑
   `python -m voxft.data.pipeline --source cv22_en --out cv22_en_20261123`（在线模式，Whisper medium 已缓存）。
4. 情绪阶段 0（§7）：`scripts/emotion_eval.py` **已写、未运行未测试**；依赖新组 `uv sync --group qc --group emo`（funasr）。
   顺序：上传 UAT 参考 `work/timbre_v1_20261119/refs/` → `calibrate`（thai_ser 600 条子集已在远端 `raw/thai_ser/`，
   旧 manifest 移至 `raw/thai_ser_manifest_only_20261104/`）→ `build` 生成 `emo0_cases.jsonl`（放 prod_review ROOT）→
   `voxft.review.run_cases(['emo0'], ['base', 'r50'])` → `score`。
5. vi 轮准备：fleurs_vi 7.21h 做 MMS-FA 切分（`python -m voxft.data.segment --sources fleurs_vi`，语种取自清单行；已处理 đ）、
   gigaspeech2_vi 8.02h 双 ASR 过滤（CER≤0.05）、cv22_vi 隔离 CV test 切分与评测文本；en 待 cv22_en 完成。
6. 远端磁盘 8.7G 可用（83%）；可回收：`voxft_ckpt/auditions` 中今日前评测 WAV 8.3G（分数已在报告，删前确认不再听）。

## 2026-11-23 开源 TTS 微调方法深挖（结论见 `docs/tts_finetune_deepdive_20261123.md`）

静态调研 + 源码核对，未训练。不改上面的推进排序，以下按优先级插在数据主线之后：
- [ ] **r54 先行**：r50 配方 + **TH** MMS-FA 准确短片段（单变量；ID 片段已在 r49/r50 中），新开发集 + 按句聚类 + 2 训练 seed。
  切分脚本已支持泰语（pythainlp + uroman，`uv sync --group qc`）：
  `python -m voxft.data.segment align 0/1 --sources fleurs_th --src <input.jsonl> --out /root/autodl-tmp/seg_th_<日期>`，再 `qc` → `finalize`（同参数）。
  **2026-11-23 进行中**：输入 `scripts/r54_th_segment_input.py`（r53 排除规则 vs r50）fleurs_th 合格 1855 行/5.19h（flagged 69）；
  1/10 小样本：186 条→250 段（对齐分中位 .815、p10 .75；时长中位 4.0s），Whisper QC CER≤.10 保留 197（79%，CER 中位 .039）。
  已知偏差：Whisper 把泰文外来词写成拉丁字母（New South Wales/Hurricane/Atlanta），code-switch 段被 CER 门多拒；
  段边界偶尔落在引号/括号内留下不成对标点（TL 段同样存在）。全量预计约 1970 段/2.3h。
  远端全流程 `/root/autodl-tmp/r54_driver.sh`（对齐→QC→finalize→AST 音乐旁路→build→train→短句筛 vs r50→无退化才跑开发集），
  脚本 `scripts/r54_th_segments_run.py`、`scripts/r54_stage_20261123.py`；日志 `/root/autodl-tmp/r54_driver.log`。
  局限：单训练 seed、开发集已反复择优、compare 为输出级符号检验（按句聚类待补）。
- [x] **零训练 p_stop 诊断（2026-11-23 完成，结论：不是停止时机问题，阈值/长度先验 A/B 不做）**：
  r50 冻结短句全部 56 条严重输出重放 56/56 时长复现（与原评测 ±15% 内），**55 条 clean_stop、1 条 never_rises（TL，撞上限）**；
  严重与 44 条同句干净对照的停止行为几乎相同（步数中位均 6；停前最大 p_stop p90 .427 vs .438、最大 .459 vs .491），只 1 条撞上限 ⇒
  **r50 短句严重坏例以内容错误（错读/错词，CER>0.5）为主，不是跑飞或停止失准**；停止信号无法区分好坏输出。
  局限：短句仅约 6 步，「末 3 步内」规则分辨率低；base 列是 r50 的 case 由 base 重放，只作参考（28/56 时长与原评测吻合）。
  ⇒ 推理侧停止阈值、按文本比例最小长度两项均不做；优先级转向准确短句数据（r54 TH）与内容类（H 时长/文本比剔两端）。
  证据：远端 `/root/autodl-tmp/stop_prob_probe_20261123/`，本机 `work/stop_prob_probe_20261123/summary.json`。
- [ ] **单变量候选 A：r32 vs r64 新口径重测**——arXiv 2606.26618（VoxCPM2 LoRA，Khmer+韩语）全文：韩语 r64 显著变差（3.65→3.48，p=.02）、
  r32 3.76 无显著收益；但其 α=2r、约 8 epoch，与过训混杂，先验中等。旧 r32 结论来自已失效判退门。
- [ ] **单变量候选 B：训练时长上限**（≤12s 或线上 cue 99 分位，按语种配额补总时长）——ZipVoice/Kani 做法，直对短 cue 出分布。
- [ ] **单变量候选 G：LoRA 扩到 MLP**（LM+DiT 的 gate/up/down_proj，配置即可，不改 submodule）——k2-fsa OmniVoice 默认与全线性层 LoRA 通行做法；
  排在 A/B 之后；须核 merge 与线上读取 `lora_config.json` 目标层一致。
- [ ] ⚠️ 数字 TN 陷阱：`num2words(lang='fil')` 输出芬兰语、`tl` 未实现；Tagalog 数字不得用 num2words（th/id/vi 输出正确）。
- [ ] **r54 = r50 + TH MMS-FA 短段（2026-11-23 已训练，1850 步，LoRA `d7cdc92a…`，本机备份 `checkpoints/r54_th_segments_20261123/`）**：
  TH 段 2549→QC 保留 1975（77%）/2.27h、音乐旁路 0 命中；TH 2.13→4.40h、≤4s 378→1366。
  **短句筛 vs r50：未判差但方向不利**——严重 id 6→7（4/3）、th 36→41（新增 15/修好 10，p_worse .21）、tl 14→14（9/9）；
  CER th .231→.220。⇒ 「准确短段翻倍 TH」没有改善 TH 短句。
  **开发集 vs r50 平手、不晋级**：id 0→0、th 11→14（新增 7/修好 4，p_worse .27）、tl 0→0；CER th .0453→.0495。
  vs base：id 13→0（p=.0001）、th 19→14 n.s.、tl 1→0。TH 开发集严重在 r51/r52/soup/r54 均 14–17，r50 的 11 可能偏幸运。
  ⇒ **「提 TH 份额」（r51 同类加量、r54 准确短段翻倍）两路都不是杠杆**；TH 瓶颈不在数据量或片段长度，
  疑在具体词发音（อย่า/อย่าง 类）与 ASR 评测噪声，需母语核听定位。
  **vi 备料（2026-11-23）**：fleurs_vi 2960 条/7.21h（人工转写，长句）、cv22_vi 1265/1.36h（人工，短，真实身份；
  4049 中 2774 条裁静音后 <3s 被时长门剔除，属设计）、gigaspeech2_vi 5110/8.02h（伪标注，待双 ASR 过滤）；
  加工目录 `processed/*_vi_20261123`。cv22_vi 含 CV test 切分，训练前须与评测文本隔离。
- [ ] ⚠️ **TH 短句集统计功效很低，且混有 ASR 拼写噪声（2026-11-23 逐句分析）**：15 句里 `ไม่!` 在所有模型（含 base）都约 10/15 严重，
  Whisper 写成 `ม่าย/มัย/เม้ย์`（同音口语拼写），`จริงเหรอ→จริงหรอ` 同类——约 10–15 条/模型是固定 ASR 噪声。真实差异只落在 3–4 句：
  `อย่านะ!→อย่างนั้น/อย่างน้อย` base 2 vs r50/r54/r55 均 6–7（**所有微调轮共有的真实退化**，待查训练数据成因）；
  `รอเดี๋ยว→รอดิโอ` r54 6 vs r50 2；`พ่อ→เพราะ` r55 5。⇒ TH 短句判定须按句聚类，并对单音节词加同音拼写归一或人工/母语核听；
  TH 结论以开发集为主。
  **音形归一复评（`scripts/th_phonetic_rescore.py`，pythainlp royin 去声调罗马化，仅 TH，冻结报告不重生成）**：TH 严重
  正写→音形 base 38→24、r46u10 36→20、r50 36→23、**r54 41→22**、r55 35→25 ⇒ 每模型约 13–19 条是 ASR 拼写噪声；
  r54 的「36→41 变差」在音形口径下消失（22 vs 23）；所有模型 vs r50 输出级与按句符号检验均不显著 ⇒
  **TH 短句真实严重率约 10%，微调（含 r54 翻倍短段）没有移动它**。证据 `work/th_phonetic_20261123/`。
  `อย่านะ→อย่างนั้น` 线索：TH 训练文本 `อย่าง` 151 次 vs `อย่า`(非อย่าง) 9 次（约 17:1）、`อย่านะ` 0 次——前缀续写假设，未证实。
- [ ] **r55 = 候选 H（2026-11-23 已训练，LoRA SHA `f3de2f1f…`，本机备份 `checkpoints/r55_ratio_trim_20261123/`）**：r50 数据剔 469 行
  （id 226 / tl 141 / th 79 / zh 15 / en 8；其中 r49 自身切分段 tl_seg 105 + id_seg 69），1392 步。
  **短句筛 vs r50 平手**：严重 id 6→5（新增 2/修好 3）、th 36→35（11/12）、tl 14→13（7/8），p_worse 均 >.66、p_better .50；
  CER id .040→.030、th .231→.227、tl .081→.080；vs base 仍 id 15→5（p=.007）、tl 27→13（p=.005）、th 38→35 n.s.。
  ⇒ 剔比例极端行对短句无可测收益也无伤害；开发集在 r54 训完后自动跑（避免与训练争显存）。
- [ ] **单变量候选 H（CosyVoice3 §3）：按「有声时长/文本长度」分语种剔除最小 1%、最大 5%**，其余同 r50——自动去短文长音/短音长文错配，
  直对多读/跑飞；与 B 同类，先做 H（不砍短句）。th 按字符、其余按词。
  **r50 训练集实测（2026-11-23，只读）**：按语种剔最小 1%/最大 5% 共约 470 行（id 37+189、tl 23+118、th 13+66、zh 2+13、en 1+7）。
  高比例尾部样本明显可疑：`gigaspeech2_id`「Tunggu ojak」3.0s 两词、「Sampai bibu」4.6s 两词（伪标注漏词）、`gigaspeech2_th`
  「หากสยามยังอยู่ยั้งยืนยง」7.4s（比例约中位 4 倍，疑似唱/朗诵）、`fleurs_tl_seg`「Yayamang tapos」3.3s 两词。
  机制假设：音频比文本「说得多」的样本会教模型多读——与 p_stop 诊断「短句严重坏例是内容错而非停止失准」一致。
- [ ] 候选 I：按 MMS-FA 停顿重写训练文本标点（≥300ms 补逗号、≤50ms 删），音频不变；排 H 之后。
- [ ] 新开发集按 CV3-Eval 矩阵设计：zh/en/fil ref × th/tl/id/vi 目标，hard（句末专名、外文借词、缩写）单列。
- [ ] **情绪一致性（用户 2026-11-23 要求纳入下一阶段，方案见深挖文档 §7）**：生产情绪来自参考音（不用控制前缀），
  需测「输出情绪跟随参考」与「同角色跨 cue 情绪稳定」。风险假设：r50 训练几乎全是朗读，可能压平情绪（从未测过）。
  - [ ] 阶段 0 测量：emotion2vec+ large 情绪表征（参考↔输出余弦、top-1 一致、同参考跨句离散度），参考用 UAT 生产参考 + thai_ser 分情绪参考，
    中性/情绪一致两组文本，base vs r50（vs r54/r55），≥5 seed，按参考聚类 bootstrap；先用 thai_ser 人工情绪标签校准 emotion2vec 在 th 上的可信度。
  - [ ] 闸门：r50 情绪跟随显著低于 base ⇒ 情绪一致性列为下一轮验收门并启动阶段 1；否则只加入常规验收指标。
  - [ ] 阶段 1（触发才做）：thai_ser 同人同情绪 ref→target 配对（单变量）；表演语料小比例回注；Basis（id/th/fil）申请。
- [ ] **配比再平衡（不加总量，见深挖文档 §6）**：r50 实测 id 45.7% / tl 32.9% / th 14.7% / zh+en 6.6%（设计 28.3×3 + 15）。
  基座每语种约 1K–50K h（官方未公开分语种），微调数据只是分布适配。TH 欠配由 r54 检验；ID 超配（gigaspeech2_id 伪标注 1779 行）待 TH/vi 补齐后做「降到等权」单变量；
  vi/en 轮给 vi、en 各自完整目标份额，回放另计。
- [ ] **vi 基座最弱（第三方 Confucius4 论文 Table 5，MiniMax-MLS-Test）**：VoxCPM2 WER id 1.17 / th 2.19 / **vi 4.19**；vi 数据轮收益空间最大，
  先跑 vi base 基线并把停不下来（上游 #352）形态入回归集。
- [ ] 低优先候选：C LM-only LoRA（UtterTune）、D 带 ref 比例剂量（仅可信身份）、E `training_cfg_rate` .1→.2（需复制基座 config）。
- [ ] **RL 预研（不开训）**：LoCA（arXiv 2610.28035）已在 VoxCPM2 上做 RL，全文已核：冻结 stop 头、lr 2e-6、单 seed、无代码、无 th/id/tl/vi 结果；
  复现需自写 rollout + 帧级 advantage，奖励须含长度比与尾部多读惩罚；顺序 SFT→RL，RL 后不再 SFT（Fish 文档警示）。排在 r54 与新开发集之后。
- [ ] 数据入库加一步：双 ASR 过滤后**人工抽检约 1000 条估转写错误率**（viVoice 做法）；尾静音裁切不得裁到末词。
- [ ] vi 加回后把上游 #352（越南语读完停不下来）形态加入短句/句末回归集。
- [ ] submodule bump（上游领先 13 提交，均为工程项）：新版按清单首行推断 schema，bump 前用 r50 清单做加载冒烟。

## 2026-11-17 微调/评估流程审计修复（已完成，632 项测试通过）

整体 review 后修掉 9 个会实际造成事故的点（测试在 `tests/test_flow_audit_fixes.py`）：
- `stop_local` 原只杀 shell、训练子进程继续占 GPU → 改按进程组杀（`launcher.py`）。
- 独立 SwanLab 桥接 CLI 遇一次网络抖动就死 → 新增 `serve()` 捕获重试（现 `swanlab_bridge.py`）。
- LoRA merge 零/部分匹配只警告 → 不完整即 raise，禁止导出坏权重（`lora/merge.py`）。
- AISHELL-3 半截 tgz 被当完整包 → 下到 `.part`、校验 Content-Length、解压 `filter="data"`。
- 流式下载一条坏音频打死整批 → 与 parquet 同口径计数跳过、全坏才中止。
- 模型卡模板的 SA 禁令已废止 → 更新为 2026-10-20 现行口径 + GigaSpeech 风险记录。
- 响度对齐非原子覆盖 WAV → 临时文件 + `os.replace`。
- Whisper 每个评测 target 重复加载 → 进程内按 (模型名,尺寸) 缓存。
- **`evaluate()` 断点续跑**：逐条写 `<label>.partial.jsonl`，崩溃重跑同命令自动复用已完成
  (case_id, seed)；case 集/口径变化指纹不符则从头跑；完成后清理。同一 label+shard 勿并行两份。
- 刻意不改：`mix_manifests` 配额满后的空转（提前 break 会挪动共享 RNG 流，破坏冻结配方可复现性）。

## 音色一致性专项（2026-11-05，先测量后训练）

计划与闸门见 OmniVoice `docs/timbre_consistency_finetune_plan_20261105.md`。要点：UAT 音色不一致主因是 DIS 管线（已修，待部署重跑）；
r26–r53 从未测过音色，先建 `timbre_v1` 评测臂（生产角色参考、跨句一致性、音区比、性别翻转）并同批测零训练杠杆，
闸门通过才做一轮只改参考配对的数据轮（r50 配方）。
- [x] 阶段 0：`timbre_v1` 评测（2026-11-19 完成；r46u10 按用户决定去掉）。闸门机械判 enter_stage_1，但唯一触发（短句缺口）是
  声纹短窗上限造成的测量伪差 ⇒ **不开阶段 1**。详见 `docs/timbre_v1_20261119.md`。
- [ ] 阶段 1（闸门通过才做）：同人跨录音 ref 提比例、同人中性 ref→情绪目标、短 ref 裁剪、可信跨语言同人对；2 个训练 seed
- [ ] 阶段 2：短句→开发集→留出集 `reserved_r51_20261104` 一次性终验 + UAT 103 盲听 A/B

## VN / 英语语料扩充（用户 2026-11-17 决定，下一轮数据方向）

用户要求：**在现有微调（r50 配方、生产已切 r50）的基础上，继续添加 VN（vi）与英语的微调语料，并提前备好料**。
此决定覆盖 2026-10-19「vi 退出目标语种」（ms 仍退出）；配方仍按作战手册 C 节固定 r50、只改数据。

**已完成的本地准备（2026-11-17）**：
- vi 四源已按 `docs/vi_id_support.md` 存档恢复注册；`TARGET_LANGS=(th,tl,id,vi)`；eval 白名单
  （`SAMPLE_TEXTS`/`WER_LANGS`，vi 音节级）与 UI 文案同步；623 项测试通过。
- 英语候选已逐个核许可原文，结论表在 `docs/corpus_sourcing.md` 顶部新节；`cv22_en`（CC0，通路已核）已注册。
  许可干净可下的英语源全是朗读/会议/议会语体；表演英语现货基本 NC（EARS 已证实排除，Expresso gated 待核）。
- ⚠️ **GigaSpeech/GigaSpeech2 许可冲突（用户已决定暂继续用）**：gated 访问条款原文是「仅非商业研究/教育」，
  与 apache-2.0 标签冲突。用户 2026-11-17 决定接受风险继续用（含现行 r50 配方的 gigaspeech2_th/id
  与备料 gigaspeech2_vi），风险记录在 `docs/corpus_sourcing.md` 顶部；未改旧报告。
- **远端实例停机**（connect.bjb1.seetacloud.com:51348 refused）⇒ 下载未执行；需用户重启实例（端口可能变）。
  本机无 vi/en 现成音频；`work/for_train` 的 vi 登记行指向远端旧产物，恢复后先核是否还在盘上。

**远端恢复后的备料命令（先试跑再全量，一律 nohup 落日志；下载不开代理）**：
```bash
# vi：朗读锚点（FLEURS 整片 parquet 约 2GB，CV vi 约 6.34h）+ 自然口语（用户已接受许可风险）
uv run python -m voxft.data.download --source fleurs_vi --max-samples 50
uv run python -m voxft.data.download --source cv22_vi --max-samples 50
uv run python -m voxft.data.download --source gigaspeech2_vi --max-samples 50
# en：CV en 通路验证（量最大，全量前先看时长分布与噪音）
uv run python -m voxft.data.download --source cv22_en --max-samples 50
# 试跑通过后全量下载 + 加工（16k/裁静音/3-30s/质检/身份隔离），再按新配比混合
# yodas2_sidon vi000 / MLS en / LibriTTS-R / VCTK / AMI：形态有前置条件，见 corpus_sourcing 表
```

**用户已决定（2026-11-17）**：① GigaSpeech 系**暂继续用**——接受非商业条款风险，记录在案
（`docs/corpus_sourcing.md` 顶部），备料与训练不受阻，`gigaspeech2_vi` 可下载；
② **英语升为目标语种**——`TARGET_LANGS=(th,tl,id,vi,en)`，en 进入分语种验收，zh 仍为回放。

- [ ] **配比重新设计**：现行 th/tl/id 各 28.3 + zh 10 + en 5 已不适用（五目标语种）；
  新配比（th/tl/id/vi/en 目标份额 + zh 回放）定方案后冻结进 mix。缺口不重分配、按有效时长采样的纪律不变。
  en 现有源（fleurs_en/replay_en/cv22_en）role 仍是 antiforget，配比定稿时一并改。
- [ ] **远端恢复后核实旧产物**：旧五语种时期的 vi processed 池是否还在数据盘；在则按现行排除清单重新审计后才可复用，
  不在则按上面命令重新下载。继承远端 `exclusions_20261104/` 全部排除与旧 val 保护。
- [ ] **质量优先于数量（r53/r17 教训）**：只加准确转写的小增量；伪标注源（yodas vi000 等）必须双 ASR
  一致性过滤（CER≤0.05）；MMS-FA 停顿切分推广到 vi/en 的准确转写源，拉高 1–4s 占比。
- [ ] **表演语料缺口**：vi 只有自备 `drama_vi`；英语表演候选 Expresso 需申请访问并核许可原文；
  VN 短剧链接仅档案、授权未核验，不下载不入库。
- [ ] **验收**：vi/en 是新验收语种 ⇒ 先跑 `eval base` 拿分语种基线（新基线，不与旧三语种数字混比）；
  分语种验收含 vi/en，任一语种（含 th/tl/id）相对基座退化即整轮不通过；≥5 seed、按句聚类统计；
  开发集已反复择优，需新开发集；`reserved_r51_20261104` 仍留作一次性留出。母语自然度/口音未验证如实标注。

## 下一轮微调作战手册（2026-11-04 复盘 r26–r53 全过程后写定，下次直接照做）

**现状**：最佳 = **r50**（r30 清洗池 12h + MMS-FA TL/ID 3–6s 片段，14.5h × 3 epoch，r64 LM+DiT，lr 1e-4），已发布
`FrankLiuDundun/voxcpm-finetune-lora` rev `b6533d6c`；**生产已于 2026-11-11 切到 r50（用户确认）**。
OmniVoice 默认模型即本仓库（`model_config.py`，无 `VOXCPM_MODEL_ID` 覆盖）；旧生产权重 `voxcpm2-r46-u10` ≈base。
r51（TH 加量）/soup/r52（TH 夹外文）与 r50 平手；r53（25h 伪标注加量）显著更差。GPU 已关；r49–r52、soup 权重与全部报告在本机。

### A. 评测与决策（最大的浪费来源，先固定）
- [ ] **口径冻结不再改**：cfg 1.8、步数按参考时长（<2s 28 / 2–5s 24 / ≥5s 22）、单次生成禁重试、5 seed、Whisper large-v3 独立 GPU 进程；
  短句集 tl 强制语种、长句 tl auto。口径变化即旧数字作废，不跨口径比较（r26 历史口径教训）。
- [ ] **分级筛选**：训练完 → 短句 675 条（约 10 分钟，区分度最高：base 80 vs 最好 49）→ 显著优于当前最佳才跑开发集 900 条（约 45 分钟）
  → 再显著优于才用留出集一次，且只跑「当前最佳 + 候选」。现为 `python -m voxft.review stage|final`。
- [ ] **统计按句聚类**：同句 5 seed 不是独立样本（r50 vs r26 的 p=.004 实为 2 句）。给 `prod_review` 加按 sentence_id 的
  cluster bootstrap / 句级符号检验，与现有输出级检验并列报告；判定以句级为准。
- [ ] **「严重」定义复核**：短句 CER>0.5、长句 >0.3 + 多读/少读/时长失控均依赖 ASR；抽 30 条严重样本人工听一遍，校准误报率。
- [ ] **开发集已被反复择优（≥10 次）**：下次先换一份新开发集；`eval_cases/reserved_r51_20261104.jsonl`（FLEURS dev 90 句，sha e5987ea3）
  **仍未使用**，留作下次发布的一次性留出。FLEURS TH test 已耗尽（仅剩 20 句），新文本需另找来源。
- [ ] **训练随机性未测**：r50/r51/soup/r52 的差距可能在训练 seed 噪声内。下次对最佳配方跑 2 个训练 seed，先量出模型级方差，
  小于方差的「改进」不算数。
- [ ] **生产差距未覆盖**：评测参考是 FLEURS 说话人，未覆盖 DIS 分离人声参考与 ZipEnhancer 降噪；需拿真实请求参考做一个评测臂。
  母语自然度/口音/情绪仍未验证（母语评审包待回传）。

### B. 数据（唯一被证明有效的杠杆，但质量优先于数量）
- [ ] **保住 r50 的干净核心**，只加**准确转写**的小增量（FLEURS/CV/人工校对）。r53 证明：gigaspeech2/yodas（ASR 伪标注/自动字幕）
  加到 25h 后短句 ID 6→14、TH 36→48 显著变差；r17（69h）亦无收益。
- [ ] 若必须用伪标注源：先做**双 ASR 一致性过滤**（Whisper + 另一后端回转写，CER≤0.05 才收），不要沿用清洗阶段 max_cer 0.15。
- [ ] **MMS-FA 停顿切分有效**（TL 短句严重 27→14）：推广到 TH/ID 的准确转写源（FLEURS th/id、CV），继续拉高 1–4s 占比；
  切分需重新下载 torchaudio MMS_FA（约 1.2G，hf-mirror/直连约 8 分钟）。
- [ ] **TH 夹外文（code-switch）**：现有准确转写只有约 146 条（r52 用尽），不足以学会；需要新来源（真人短剧台词/人工录制）。
  诊断集 `prod_review_20261103/th_codeswitch_cases.jsonl`（40 句，开发用）已建，base/r50 诊断未跑完。
- [ ] **真实短剧/表演语料仍是最大缺口**：Basis global-emotions（gated，含 id/th/fil 真人与跨语言同说话人）待申请；
  四地区短剧链接见 `docs/corpus_sourcing.md`。有了跨语言同人 ref 才能贴近生产的 zh→th/tl/id 克隆形态。
- [ ] 排除清单已汇总在远端 `/root/autodl-tmp/exclusions_20261104/`（28 份）；新机器需先恢复该目录（或从本机 work/ 重建）再选料。
  音乐旁路已覆盖 r51–r53 采样行；扩池时对新行跑 AST（GPU 上 5000 文件约 2 分钟，可与训练并行）。

### C. 训练
- [ ] **配方固定为 r50**（r64/alpha64、dropout .05、LM+DiT、proj 关、lr 1e-4、batch 2×8、wd .01、3 epoch）。r35–r48 的超参结论因判退门失效
  不可信，但也无证据值得重扫；只改数据。
- [ ] 可零成本检查：r50 的 2-epoch 快照（step 987，本机/远端已删则需重训）是否不劣于 3 epoch，以决定预算。
- [ ] 权重平均（soup）无收益，不再尝试同配方 soup。

### D. 工程、速度与成本（GPU 按小时计费）
- [ ] **单一编排脚本 + 锁文件**，不再手写多个 seq*.sh 互相等待：本轮因「杀 bash 父进程再起新队列」出现 3 次竞态（重复训练 OOM、
  提前起训），以及 `pgrep -f` 命中自身 ssh 会话。用 pid/lock 文件判定阶段，不靠进程名匹配。
- [ ] 资源事实：容器 **20 核 / 90GiB**（cgroup，不是 nproc 的 224 核）；长句生成每进程约 7.8GB → 长句 5 worker、短句 6 worker + 1 个 GPU ASR；
  训练 26–32GB 时可并行 AST 音乐旁路或 2 个短句生成，不能并行长句评测。CPU ASR 不可用（20 核过载被 SIGKILL）。
- [ ] **数据准备与 GPU 并行**：选行/排除/CPU 音乐旁路在评测期间做完，训练一结束立即开下一轮。
- [ ] **训练完立即把 LoRA 备份到本机**（约 145MB，r26 因清理丢失不可复现）；每轮训练脚本已自动删冗余 step_* 与 optimizer。
- [ ] 磁盘留 ≥5GB：评测 WAV 定期清，旧实验目录直接删（已清理一次，余 22G）。
- [x] `scripts/prod_review_*.py` 已重构成 `voxft.review` 模块 + 单测，候选通过参数传入（2026-12-15；**GPU 上尚未实跑，首次用先 `--short-only` 冒烟**）。
- [ ] 本机 ssh-agent 无身份导致 push 失败：`ssh-add ~/.ssh/id_ed25519` 后再 push。

### E. 生产落地
- [x] 生产已切 r50（用户 2026-11-11 确认；默认模型即本仓库，无代码配置改动）。
- [ ] 按 UAT 口径观察短句失控/多读，把真实失败句写成新评测 case（闭环），优先于再训。
- [ ] UAT 新失败形态入评测：**句末专名重复**——tl「…Ikaw ba talaga ’yung dating aroganteng Zoe Sullivan?」念完后续写
  「Sullivan, Sullivan, Sullivan, Sullivan」（UAT 128/239，2026-11-06）。DIS 侧已改为不放行（发音核对只证明念了期望文本，
  不再抵消尾部多读证据），但根因在生成 EOS：评测集加「句末为人名/专名」的短句子集，统计尾部多读率，作为 r50 切换后观察与下一轮的必看指标。
