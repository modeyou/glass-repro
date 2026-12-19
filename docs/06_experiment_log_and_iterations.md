# 06 · 实验与迭代演进日志（v1 → 诊断定位 → v2 → v3）

本文档记录 `glass-repro` 在 **KuaiRec** 数据集上的完整实验推进、异常排查、代码修复与因果消融结果，便于复盘、撰写项目总结及准备推荐算法面试。

- **复现目标论文**：*Coarse-to-Fine Long-term Interest Modeling for Generative Recommendation*（ACM RecSys 2026，第一作者 Shiteng Cao 等）
- **参考源码**：`cst20/GLASS`（仅作算法基准，实际实现已修复多处潜在隐患，详见下方记录）
- **实验硬件**：Google Colab Pro，NVIDIA L4 GPU（`bf16` 混合精度）
- **测试基线**：本地 `.venv`（Python 3.13 + PyTorch CPU）全量单元测试 `128/128` 通过，`ruff check` 零告警

---

## 0. 关键 Commit 演进索引

| Commit | 阶段 | 核心变更 |
|---|---|---|
| `9370d1e` | Init | 初始化仓库与 `docs/00..05` 架构/模块讲解文档 |
| `a4860b0` | Stage 1 | KuaiRec 清洗、CSR 序列存储、零穿越 `8:1:1` 滑窗切分、`01_prepare_data.py` |
| `857fbb1` | Stage 2–3 | `SIDVocab`（无 384/BOS 冲突）、`bge-small-zh-v1.5` 嵌入、RQ-VAE、SID-Tier、SHS（含 SN 增强） |
| `9270d1e` / `92704b6` | Stage 4 | `GLASS`（双路 Cross-Attn + 自适应门控 + Step-0 零泄漏）、GPU Trie 约束解码、SID/Item 双口径评测 |
| `91b3fcb` | Stage 5 | 基线 `SASRec / HSTU / DualGR`、诊断脚本（CRP / Gate-vs-Length / 延迟）、Colab 8-Cell Notebook |
| `827e20b` | Ops | 细粒度 epoch 耗时/时间戳日志、Drive 实时 tee 日志、Colab `torch` 版本锁定、断点续跑 |
| `87b43ac` | Stage 1 对齐 | 探测确认 `min_user_seq_len: 500` 精确对齐论文 Table 1 |
| `4c7cdbd` | Stage 2 修复 | RQ-VAE 全库大 batch（16384）+ 三层 Sinkhorn 修复 Layer-0 码本坍塌 |
| `d48ec6f` | **v2 Phase 1** | 修复 T5 输出缩放、分层 CE、空桶 Gate 衰减；新增 `centered_fixed` SID-Tier、预加载提速、GPU 3D Trie、`08_diagnose_v1_bottlenecks.py` 与 Colab Cell 9 |
| `13059f2` | **v3 Stages A–E** | SID→Item 展开重排（`round_robin` / `joint_posterior`）、严格前缀零穿越 SVD CF + 居中文本融合 Tokenizer、验证集独占选型（`--skip-test`）、配对 Bootstrap 95% CI、Colab Cell 10 |

---

## 1. Stage 1：数据协议对齐与防泄漏设计

### 1.1 精确对齐论文 Table 1
通过 `01_prepare_data.py` 扫描不同 `min_user_seq_len` 阈值，确认 `watch_ratio >= 1.0` 且 `min_user_seq_len = 500` 时与论文 Table 1 逐项精确吻合：

| 指标 | 论文 Table 1 | 我们的 Stage 1 |
|---|---:|---:|
| `# Users` | 3,790 | **3,790** |
| `# Items` | 10,728 | **10,728** |
| `# Training samples` | 30,320 | **30,320**（每用户末尾 8 个滑窗 `T-10..T-3`，`stride=1`） |
| `# Validation samples` | 3,790 | **3,790**（`T-2`） |
| `# Test samples` | 3,790 | **3,790**（`T-1`） |
| `Avg historical seq len` | 884 | **892.98**（含测试前全历史；扣去 10 个目标后为 **883.98 ≈ 884**） |

### 1.2 相对原作者 `cst20/GLASS` 源码修复的关键问题
1. **严格样本级历史截断**：每个样本 `(u, target_pos)` 仅访问 `seq[:target_pos]`，短历史 `[-50:]`、长历史 `[:-50]`，杜绝多预测点聚合导致的未来穿越。
2. **词表零冲突**：`PAD=0`，三层连续偏移（`[64, 128, 128]` 对应 `1..64 / 65..192 / 193..320`），`BOS=321`，消除原代码 `384 == BOS` 冲突与 `[0,0,0]` 歧义。
3. **严格 3 步解码 + Trie 约束**：修复原代码多生成第 4 步影响累计概率排序的问题，并支持 `trie / layer / none` 三种解码约束消融。
4. **双口径评测**：同时输出 **SID 口径**（对照作者源码）与 **Item 口径**（用于和 ID 基线公平对比）。

---

## 2. Stage 2：RQ-VAE 码本坍塌排查与修复

输入为 `BAAI/bge-small-zh-v1.5` 编码的 384 维商品中文元数据（类目/标签/封面文案）向量。

### Attempt 1（失败：Layer-0 严重坍塌）
- 配置：`batch_size=1024`，`sk_epsilons=[0.0, 0.0, 0.003]`
- 现象：
  - `k0=64`：Layer-0 利用率仅 **53.1%**（34/64 活跃），碰撞率 `16.22%`，`eval` 空桶率 `47.5%`
  - `k0=128`：Layer-0 利用率仅 **21.9%**（28/128 活跃），碰撞率 `17.56%`，`eval` 空桶率 `78.2%`
- 根因：首层未开 Sinkhorn 且小 batch K-Means 初始化落入局部高密度区域。

### Attempt 2（修复：`4c7cdbd`）
- 配置：`batch_size=16384`（全库单 batch 初始化）、`epochs=2000`、`eval_step=50`、`sk_epsilons=[0.005, 0.005, 0.003]`
- 实测结果：
  - `k0=64 (64×128×128)`：三层利用率 **`1.0 / 1.0 / 1.0`**，碰撞率 **`10.99%`**，重建 MSE `0.000652`；SHS 平均检索长度 `train=15.74 / eval=12.23`（`SN=0`），空桶率降至 `0.52% / 1.56%`；开启 `SN=1` 后检索长度升至 `19.08 / 17.34`，空桶率 `~0%`。
  - `k0=128 (128×128×128)`：三层利用率 **`1.0 / 1.0 / 1.0`**，碰撞率 **`9.26%`**，重建 MSE `0.000568`；SHS 平均检索长度 `train=8.86 / eval=6.52`（`SN=0`），开启 `SN=1` 后升至 `14.38 / 13.08`。

---

## 3. v1 全量实验（10 组模型）与暴露出的反常现象

数据来源：`Google Drive / glass_repro / reports / summary.csv`（L4 `bf16`）。

| 模型 | `item_R@5` | `item_R@10` | `item_R@20` | `item_N@5` | `item_N@10` | `item_N@20` | `sid_R@10` | `sid_N@20` | `P_1` | `P_2\|1` | `best_ep` | `total_sec` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sasrec` (Full CE, L=50) | 0.0810 | 0.1203 | 0.1712 | 0.0515 | 0.0642 | 0.0769 | — | — | — | — | 22 | 131s |
| `hstu` (Full CE, L=200) | 0.0726 | 0.1063 | 0.1538 | 0.0451 | 0.0560 | 0.0680 | — | — | — | — | 16 | 640s |
| `dualgr` | 0.0499 | 0.0728 | 0.1008 | 0.0328 | 0.0401 | 0.0472 | 0.0937 | 0.0576 | 0.0354 | 0.4328 | 50 | 2142s |
| `tiger_vanilla` | 0.0557 | 0.0802 | 0.1106 | 0.0363 | 0.0442 | 0.0519 | 0.0887 | 0.0558 | 0.0338 | 0.4922 | 18 | 1439s |
| `glass_sidtier_only` | 0.0433 | 0.0765 | 0.1000 | 0.0294 | 0.0399 | 0.0458 | 0.0900 | 0.0538 | 0.0314 | 0.4790 | 30 | 1745s |
| `glass_shs_only` | 0.0573 | 0.0892 | 0.1156 | 0.0375 | 0.0476 | 0.0543 | 0.0995 | 0.0612 | 0.0306 | 0.5345 | 32 | 1862s |
| `glass_full` (64, SN=0) | 0.0451 | 0.0736 | 0.1158 | 0.0308 | 0.0398 | 0.0506 | 0.0902 | 0.0585 | 0.0414 | 0.3949 | 36 | 2001s |
| `glass_64_sn` | 0.0475 | 0.0778 | 0.1169 | 0.0316 | 0.0412 | 0.0511 | 0.0931 | 0.0580 | 0.0404 | 0.3791 | 36 | 2014s |
| `glass_128_none` | 0.0586 | 0.0815 | 0.1119 | 0.0396 | 0.0470 | 0.0547 | 0.0937 | 0.0601 | 0.0301 | 0.6579 | 48 | 2293s |
| `glass_128_sn` | 0.0578 | 0.0794 | 0.1150 | 0.0387 | 0.0456 | 0.0547 | 0.0937 | 0.0603 | 0.0274 | 0.6635 | 48 | 2292s |

### v1 暴露的 4 个核心异常
1. **SID-Tier 明显拖后腿**：`glass_sidtier_only (N@20=0.0458)` < `tiger_vanilla (0.0519)`，且 `glass_full (0.0506)` 显著低于 `glass_shs_only (0.0543)`。
2. **所有生成式模型明显落后于 ID 基线**：`GLASS (0.1158 / 0.0506)` 远低于 `SASRec (0.1712 / 0.0769)` 和 `HSTU (0.1538 / 0.0680)`。
3. **v1 `glass_full` 的 `P_2|1` 异常偏低**（`0.3949`，低于 `tiger_vanilla` 的 `0.4922`）。
4. **诊断数据（v1 `glass_full`）**：
   - 召回漏斗（3,790 测试样本）：Step 1 存活 2,021（53.3%）→ Step 2 存活 544（条件存活 26.9%）→ Step 3 存活 508（条件存活 93.4%）→ 碰撞展开后剩 439（11.58%）。
   - Gate 在 `len=0` 时仍高达 `0.665`，在 `len=10..30` 几乎持平（`~0.676`）。
   - 推理延迟：`trie = 1.49 ms/sample`（`invalid_sid_rate = 0.0`），几乎无额外开销。

---

## 4. 代码审计与离线瓶颈诊断（定位 v1 全部根因）

在修改训练之前，先通过代码静态审计 + 数值探针 + `scripts/08_diagnose_v1_bottlenecks.py`（产出 `runs_v2/v1_bottleneck_report.json`）逐一定位根因：

1. **【P0 代码 Bug】Tied `lm_head` 缺少 T5 `d_model ** -0.5` 输出缩放 + 全词表 Cross-Entropy**
   - 数值探针证实：v1 初始 CE 高达 `67–70`（均匀分布应为 `5.78`），初始梯度范数 `84–101` 被 `clip=1.0` 压平，且存在 100% 输入拷贝偏置（`BOS→BOS, c0→c0, c1→c1`）。
   - 修复为 `scale_logits (1/√96)` + `layer_wise_ce`（每步仅在当前层合法码本区间计算 CE）后，初始 CE 立即降至 `4.87–5.23`，初始梯度范数降至 `4.6–5.3`。
2. **【P1 代码 Bug】空检索桶未屏蔽 `final_gate`**
   - `t5_blocks.py` 在空桶时仅把 `out_sim` 置零，未把 `final_gate` 置零，导致 `(1 - 0.665) * hist + 0.665 * 0` 将短序列交叉注意力直接衰减 66.5%。
   - 修复：`active_mask = step_mask * has_sim` 同时控制 `out_sim` 与 `final_gate`。
3. **【P1 特征退化，100% 实证】中文 BGE 各向异性导致 SID-Tier 退化为全常数向量**
   - `sidtier_check` 实测余弦分位数：`p01 = 0.4882`，`p50 = 0.6819`，`p99 = 0.8814`。
   - 固定分桶 `[-1, -0.1, 0, 0.1, 1]` 占用率 **`[0.0, 0.0, 0.0, 1.0]`**，`low_std_fraction = 1.0`，**`effective_rank = 0.0`**。
   - `glass_intervention_check`（512 验证样本）证实：`original`、`shuffled_tier`、`mean_tier` 三者 `nll_0 / nll_1 / nll_2` 小数点后 15 位完全相同（`4.0061 / 2.9767 / 0.7502`）；而 `empty_shs` 下 `nll_0` 精确不变（证明 Step-0 零泄漏），`nll_1` 从 `2.9767 → 8.2992`、`nll_2` 从 `0.7502 → 9.4254`。
4. **【P1 上游特征上限】`sasrec_projection_check` 与 `codebook_check`**
   - 三层有效码率 `exp(H)/K = 98.4% / 95.0% / 89.0%`（无坍塌），但全库冲突率 `10.99%`（测试目标冲突率 `8.71%`，歧义商品占比 `14.88%`）。
   - 将验证集 `item_R@20 = 0.1813` 的 `SASRec` 投影到当前 64×128×128 纯文本 SID 上：`c0_R@1 = 0.0462`，`c0_R@20 = 0.5726`，`c01_R@20 = 0.1860`。说明纯文本 BGE 构造的 L0 空间对下一个交互物品的集中度本身偏低。

---

## 5. v2 Phase 1：因果修复与 7 组受控消融（冻结 64×128×128 SID）

数据来源：`Google Drive / glass_repro / runs_v2 / summary.csv`（commit `d48ec6f`，7 组共耗时 ~2.5 小时，L4 `bf16`）。

| 实验 | 关键配置 | `item_R@5` | `item_R@10` | `item_R@20` | `item_N@5` | `item_N@10` | `item_N@20` | `sid_R@10` | `sid_N@20` | `P_1` | `P_2\|1` | `best_ep` | `total_sec` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_tiger_raw` | `scale=0, layerCE=0`（v1 基线复现） | 0.0551 | 0.0797 | 0.1095 | 0.0356 | 0.0435 | 0.0510 | 0.0889 | 0.0553 | 0.0332 | 0.4603 | 18 | 916s |
| `v2_tiger_scaled` | `scale=1, layerCE=0` | 0.0546 | 0.0831 | 0.1111 | 0.0358 | 0.0449 | 0.0520 | 0.1024 | 0.0625 | 0.0330 | 0.4640 | 44 | 1451s |
| `v2_tiger_layerce` | `scale=0, layerCE=1` | 0.0562 | 0.0842 | 0.1124 | 0.0368 | 0.0457 | 0.0529 | 0.0976 | 0.0597 | 0.0393 | 0.4295 | 36 | 1287s |
| `v2_tiger_both` | `scale=1, layerCE=1`（新 TIGER） | 0.0570 | 0.0842 | 0.1150 | 0.0385 | 0.0472 | 0.0551 | 0.0984 | 0.0620 | 0.0409 | 0.4774 | 40 | 1368s |
| `v2_glass_shs_only` | `both + SHS`（空桶门控修复） | 0.0607 | 0.0829 | 0.1119 | 0.0422 | 0.0492 | 0.0566 | **0.1069** | **0.0692** | 0.0383 | 0.5517 | 32 | 1292s |
| `v2_glass_full` | `both + SHS + 旧固定 Tier` | 0.0565 | 0.0834 | 0.1150 | 0.0398 | 0.0484 | 0.0565 | 0.1029 | 0.0664 | **0.0425** | 0.5031 | 42 | 1558s |
| **`v2_glass_full_centered_tier`** | **`both + SHS + 去均值 Tier`** | **0.0610** | **0.0850** | **0.1174** | **0.0438** | **0.0512** | **0.0596** | 0.1053 | 0.0686 | 0.0420 | **0.5849** | 34 | 1377s |

### v2 核心收获
1. **P0 因果增益单调可加**：`ep1 train_loss` 从 `15.93` 降至 `4.31`；`v2_tiger_raw → v2_tiger_both`：`item_N@20 +8.0%`、`sid_N@20 +12.2%`、`P_1 +23.0%`。
2. **SHS + 空桶门控修复有效**：相对 `v2_tiger_both`，`P_2|1` `+7.43 pp`，`item_N@5 +9.4%`，`sid_N@20 +11.6%`。
3. **去均值 SID-Tier 彻底反转退化**：对比 v1 `glass_full`，`v2_glass_full_centered_tier` 的 `item_N@5` 从 `0.0308 → 0.0438`（**+42.5%**），`item_N@20` 从 `0.0506 → 0.0596`（**+17.7%**），`P_2|1` 从 `0.3949 → 0.5849`（**+19.0 pp**）；完整消融序成立：`TIGER (0.0551) < GLASS-SHS (0.0566) < GLASS-Full centered (0.0596)`。
4. **推理提速**：GPU 3D 查表 Trie 将 `test_eval_sec` 降至 `3.88s`（TIGER）/ `5.64s`（GLASS）。

---

## 6. v2 与论文 Table 2 差距深度归因（为什么还要做 v3）

对比论文 Table 2（KuaiRec：`TIGER R@20=0.1530 / N@20=0.0834`，`GLASS R@20=0.1742 / N@20=0.0946`）与我们的本地基线（`SASRec R@20=0.1712 / N@20=0.0769`）：

1. **论文表格本身口径与数值疑点**：
   - 原作者源码评测的是 **SID 三元组匹配**（未展开冲突商品），且 ID 基线仅使用 20 负采样（我们用了更强的全库 Softmax CE）。
   - 论文表 2 中 KuaiRec `SASRec R@20=0.1040 < R@10=0.1180` 为排版笔误；`GLASS N@5=0.0749` 超出单目标标准 NDCG 上界 `0.0659 + (0.0971 - 0.0778)/log2(5) = 0.07421`。因此论文绝对值仅作参考，应以严格配对的本地内部消融 + 本地 `SASRec / HSTU` 为硬验收基准。
2. **第一优先级差距：SID → Item 碰撞展开的“前桶挤占”损失（占对 SASRec 差距的 44%）**
   - `v2_glass_full_centered_tier` 测试集 **SID@20 命中 534 人（`0.1409`）**，但展开成 **Item@20 仅剩 445 人（`0.1174`）**，**流失 89 人**（`ΔR@20 = 0.0235`）。
   - 根因：原 `expand_sids_to_items` 按 beam 顺序逐桶**全量展开**，靠前的冲突桶直接挤掉排在后面多个正确的 SID（即便真实目标本身没有冲突）。验证集第 34→38 轮甚至出现 SID 命中从 559 涨到 607、但 Item 命中反从 472 跌到 469 的倒挂现象。
3. **第二优先级差距：Tokenizer 缺乏协同共现信号 + 碰撞率偏高（10.99%）**
   - 即使完全消除展开损失，`0.1409` 仍落后本地 `SASRec (0.1712)` 约 `0.0303`，且 `c1` 阶段 beam 条件存活率偏低。
   - 需验证在严格零穿越前提下注入协同向量（`TruncatedSVD`）能否显著降低碰撞并抬升 `c0 / c1` 可预测性。
4. **统计显著性不足**：
   - 在 3,790 名测试用户下，`R@20 = 0.1174` 的单模型标准误约 `0.0052`；v2 `GLASS` 相对 `TIGER` 的 `R@20` 增量 `0.00237` 仅相当于 ~9 个用户，需要通过 **逐用户配对 bootstrap 95% CI** 与 **多 seed 复核** 给出严谨结论。

---

## 7. v3 Stages A–E 实验方案（Colab Cell 10 运行中）

代码已于 commit `13059f2` 落地，所有选型阶段严格隔离 `test_samples.parquet`（仅用 `val`），产物独立写入 `Drive/glass_repro/artifacts_v3/` 与 `runs_v3/`，不改动任何 v1/v2 历史文件。

| 阶段 | 内容 | 预注册决策 / 验收规则 | 状态 |
|---|---|---|---|
| **Stage A** | 复用 v2 权重在 `val` 上对比 `A0 (bucket_all)`、`A1 (round_robin)`、`A2 (joint_posterior)` 及 `beam=20/40`，拆解 `lost_crowded_out` vs `lost_within_bucket` | 满足 `(ΔR@20 ≥ 0.005 且 ΔN@20 ≥ 0)` 或 `(ΔN@20 ≥ 0.002 且 ΔR@20 ≥ 0)` 中取最高 `N@20`，否则保留 `A0` | 运行中 |
| **Stage B** | 严格前缀（仅用每个用户 `pos < min(train.target_pos) = T-10`，单测逐 bit 证明零泄漏）IDF + 64 维 TruncatedSVD，构建等维对照 `B1 (centered_text + 64维零)` 与 `B2 (50% centered_text + 50% CF)`，等预算（1000 ep）训练 RQ-VAE + `centered_fixed` Tier + `--val-only` 诊断 | 记录碰撞率、最大桶、有效码率、SASRec `val` 投影上限 | 运行中 |
| **Stage C** | 在选定展开策略下，以 `--skip-test` 跑 `C1 (B1 + TIGER)` vs `C2 (B2 + TIGER)`（各 44 ep） | 若 `C2 - C1` 满足 `ΔN@20 ≥ 0.003` 且 `ΔR@20 ≥ 0.005` 选 `B2`，否则按 `val N@20` 择优 | 运行中 |
| **Stage D** | 在 Stage C 胜出 Tokenizer 上以 `--skip-test` 跑 `D (GLASS centered_tier, 46 ep)` | 与同 Tokenizer 的 `TIGER` 配对比较 | 运行中 |
| **Stage E** | 以 `seed=2026` 复核最优 `(tokenizer, model)`，最后**一次性**在 `test` 上评测全部 7 个模型（含 `SASRec` 逐用户对齐），输出配对 bootstrap 95% CI 与 CRP / Gate / 展开损失三张诊断图 | 输出 `runs_v3/final/v3_final_report.json`、`v3_final_summary.csv/.md` 及图表 | 运行中 |

### v3 实测结果回填区（待 Cell 10 跑完后填写）
- Stage A 选定策略与展开损失回收：`TODO`
- Stage B `B1` vs `B2` 碰撞率 / 最大桶 / SASRec 投影：`TODO`
- Stage C–E 最终 `test` 指标、配对 Bootstrap 95% CI 与多 seed 稳定性：`TODO`
