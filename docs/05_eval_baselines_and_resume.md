# 05. Stage 5：评测体系、基线实验矩阵与推荐算法实习面试指南

本文档统一所有模型（GLASS、消融变体、传统与生成式基线）的评测口径、核心诊断分析方法，并沉淀为**可直接写进简历和应对大厂推荐算法面试的复习清单**。

---

## 1. 双口径评测协议（`src/eval/metrics.py`）

为了同时做到“能和原论文/源码对齐”与“能和传统 ID 召回模型绝对公平对比”，我们对所有生成式模型同时汇报两套指标（$K \in \{1, 3, 5, 10, 20\}$）：

### 1.1 口径 A：SID-level 指标（对齐原论文与 `cst20/GLASS`）
- 直接比较预测的 Top-20 语义三元组 `preds[i, 0..19]` 与真值目标的三元组 `target_sid[i]` 是否精确相等。
- 若在第 `r` 位（1-indexed）命中：
  - `Recall@K = 1`（若 $r \le K$），否则 `0`
  - `NDCG@K = 1 / log2(r + 1)`（若 $r \le K$），否则 `0`

### 1.2 口径 B：Item-level 指标（公平对比 SASRec / HSTU 等 ID 模型）
- **为什么必须有 Item-level？**
  如果 RQ-VAE 发生冲突（比如 2 个不同视频共享同一个 SID `[6, 77, 281]`），SID-level 会直接算命中，但真实推荐场景下系统最终展示给用户的是**具体视频 ID**！
- **确定性映射展开规则（`sid_to_items.json`）**：
  - 将模型生成的 Top-20 个合法 SID 按 Beam 得分从高到低依次展开为物品列表；
  - 若某个 SID 对应多个冲突物品，**严格按训练集交互频次（流行度）从高到低排序展开**（并去重），截取前 20 个唯一 `item_idx`，与真值 `target_item_idx` 计算严格物品级 `Recall@K` 与 `NDCG@K`。
  - 这样 `GLASS`、`TIGER`、`DualGR` 和 `SASRec`、`HSTU` 站在**100% 同一条物品级起跑线上**！

---

## 2. 论文核心诊断指标（简历和面试的“杀手锏”！）

普通复现只放一张 Recall/NDCG 表格；把下面 **3 组深度诊断** 一起做出来，能瞬间拉开你和其他实习候选人的差距：

### 2.1 分层训练准确率 `acc_i` 与推理条件精度 `P_i`（复现论文 Figure 2）
- **`acc_1, acc_2, acc_3`**：Teacher-Forcing 下第 1、2、3 层的 token 预测准确率。
- **`P_1, P_2, P_3`**：Top-1 Beam Search 推理时，在**前面所有前缀都猜对的条件下**，第 $i$ 层的条件命中率：
  - `P_1 = count(pred1 == gt1) / N`
  - `P_2 = count(pred1==gt1 & pred2==gt2) / count(pred1==gt1)`
  - `P_3 = count(all 3 match) / count(pred1==gt1 & pred2==gt2)`
- **预期观察**：加 `SID-Tier` 主要拉高 `acc_1` 与 `P_1`；加 `SHS + Gate` 主要拉高 `acc_2 / acc_3` 与 `P_2 / P_3`（验证粗到细的互补协同效应！）。

### 2.2 CRP（Conditional Rank Progression，复现论文 Section 5.5）
- **核心问题**：生成式召回存在“排序退化（Rank Degradation）”——明明第 1 层猜中了真值大类，但随着第 2、3 层自回归生成，真值前缀在 20 条 Beam 里的排名反而往后掉。
- **定义**：在第 $d \in \{1, 2, 3\}$ 步解码时，只筛选“截至第 $d-1$ 步真值前缀仍存活在 Top-$K$ Beam 内”的样本集合 $\mathcal{E}_d$，计算真值第 $d$ 步前缀在 Beam 里的平均排名：
  $$\text{CRP}_d = \frac{1}{|\mathcal{E}_d|} \sum_{n \in \mathcal{E}_d} R_d^{(n)}$$
  *(越接近 1 说明排序置信度越高；对比 `CRP_2 - CRP_1` 与 `CRP_3 - CRP_2` 即可量化 SHS 对排序退化的抑制幅度！)*

### 2.3 Gate 值 vs 检索序列长度曲线（复现论文 Figure 4）
- 推理时记录每条测试样本在 Step 2/3 生成时的 **平均门控值 `mean(g)`** 以及该 Beam 对应的 **有效检索序列长度 `valid_ret_len ∈ [0..30]`**。
- 按长度分箱画折线图（对比 `[128,128,128]` 与 `[64,128,128]` 两条曲线）：
  - **预期趋势**：随着检索到的同桶历史越多（信噪比越高），模型学到的门控值 `g` **单调上升**；当检索历史很少时，`g` 自动压低以退回依赖短序列，直观证明门控真正学到了“动态去噪”！

### 2.4 推理延迟与复杂度实测（大厂工程必问）
- 实测单个 Batch（如 `B=1` 模拟线上单请求、`B=128` 模拟离线批量）的推理耗时（ms），并拆解各阶段耗时占比：Encoder（短序列 151 token） vs Decoder Step 1 vs `gather` 切桶 vs Step 2/3（含 Trie 约束开销）。

---

## 3. 完整实验矩阵（200 CU 下的高含金量版图）

### Phase 1：KuaiRec（短视频，主战场）

| 组别 | 实验名 | 验证的核心问题 |
| :--- | :--- | :--- |
| **G1 主对比（强基线）** | `SASRec`、`HSTU`、`TIGER`、`DualGR`、`GLASS (Full)` | 生成式长序列召回 vs 传统 ID 召回 & 长短序列竞品 |
| **G2 核心消融（Fig 2）** | `TIGER (Vanilla)` / `+SID-Tier` / `+SHS+Gate` / `GLASS Full` | 验证两个模块在粗/细粒度上的互补增益（附 `acc_i`, `P_i`） |
| **G3 稀疏增强（Fig 3）** | `[128,128,128]` 无增强 vs `+SN`；`[64,128,128] (CR)` vs `CR+SN` | 复现“大码本 SN 有效、小码本 CR+SN 引入噪声”的经典洞察 |
| **G4 工程与解码对照** | 无约束 vs Layer Mask vs **Trie 约束**；`Gate=[Z_short;Z_ret]` vs `[X;Z_ret]`；固定权重 `0.5` vs 动态门控 | 量化工程纠偏与解码约束的真实收益 |
| **G5 机制诊断（Fig 4 & CRP）** | CRP 排序退化对比 + Gate 随检索长度变化曲线 + 推理延迟评测 | 可解释性与工业落地意识 |

### Phase 2：TAOBAO-MM（电商多模态，冲刺加分项）
- 在 KuaiRec 全部跑通并出报告后，拉取 TAOBAO-MM 核心 Parquet 跑 `TIGER` / `DualGR` / `GLASS (Full)` 对比，复现论文中“高质多模态对比学习表征在 TAOBAO-MM 上带来更显著增益”的跨场景结论。

---

## 4. 推荐算法实习面试高频追问自测表（随时复习！）

项目做完后，你可以用下面 8 个大厂高频面试题自测，能流畅答出就是妥妥的 **SSP / 强 Offer 级项目深度**：

1. **为什么传统 SIM（GSU+ESU）不能直接照搬到生成式召回里？**
   - 精排阶段目标候选商品已知（Target Item 当 Query 去搜长期历史）；召回阶段生成前**没有目标商品（Query Vacancy）**。GLASS 抓住了 SID 由粗到细的层次特性：第 1 位前用 **SID-Tier** 把紧凑一级码本当“伪目标”提前算交互；第 1 位生成后，用生成的 `sid1` 当动态 Query 做 **Semantic Hard Search**！
2. **训练 GLASS 时，SHS 检索为什么会有标签泄露风险？怎么解决的？**
   - Teacher-forcing 一次算完 3 步，但训练检索序列是用真值 `sid1` 搜的。如果不把 Decoder 位置 0（预测 `sid1`）的 `out_sim` 和 `gate` 强制置 0，模型就会偷看同桶历史直接背出 `sid1`。我们在前向强制清零并写了专门的防泄露单元测试。
3. **推理时 Beam Search 和普通 TIGER/LLM 有什么本质区别？**
   - 普通 TIGER 整个解码期间 Cross-Attention 的 Key/Value 是静态不变的；GLASS 在 Step 1 猜出 Top-K 个不同的 `sid1` 后，必须用 `torch.gather` **给每条 Beam 动态切换各自对应的长历史桶 `H_ret`**，并在 Step 2 剪枝后按 `global_indices` **同步重排 `H_ret`**，否则候选路径会读错桶。
4. **为什么检索侧查共享词表要加 `torch.no_grad()`（雪花）再接 `sim_projector`？**
   - 防止高频重复的一级码梯度把主词表冲歪，同时用轻量线性层对齐底层词表向量与高层 Decoder Query 空间。
5. **你们对比官方开源源码 `cst20/GLASS` 发现了哪些坑？**
   - 如数家珍报出 5 条：train/test 合并建索引的时间穿越、Token 384 与 BOS 冲突及 `[0,0,0]` 误判 PAD、`max_length=4` 多解未训练的第 4 步、SID-Tier 未 L2 归一化算成点积、SN 未实现 + `set_detect_anomaly(True)` 与 64 列 Parquet OOM。
6. **RQ-VAE 如果多个商品撞到同一个 SID（冲突）怎么评测才公平？**
   - 保留 SID-level 对标原论文的同时，必须报告 Item-level 指标：将冲突 SID 按训练集流行度确定性展开为唯一物品 Top-K 榜单，确保与 SASRec/HSTU 完全公平可比。
7. **为什么代码里还要加一个前缀树 Trie 约束解码？**
   - 防止生成物品库里不存在的“幻觉 SID”浪费 Beam 槽位；Trie 在 1 万级商品库下内存极小、查表 $O(1)$，能把非法 SID 比例压到 0%。
8. **如果这套模型真要上大厂线上召回服务，延迟扛得住吗？怎么优化？**
   - SID-Tier 只依赖长期历史，可 **T+1 或近线异步预计算存入用户特征 KV（Redis）**；SHS 的一级码倒排桶按用户提前建好，Step 1 出 `sid1` 后只是 $O(1)$ 查桶；Encoder 只跑 50 短序列（复杂度 $O(50^2)$ 而非 $O(1000^2)$），Decoder 只有 3 步极短自回归，非常适合线上高并发低延迟召回！
