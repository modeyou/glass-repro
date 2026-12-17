# 03. Stage 3：离线长序列特征构造指南（SID-Tier + SHS + SN）

Stage 3 是连接“原始历史序列”和“GLASS 模型”的桥梁。它把每个样本长达数百条的 `long_history = seq[:target_pos - 50]`，离线转化成两份**极轻、极快、且零时间穿越**的长序列特征：
1. **SID-Tier（用于粗粒度 Step 1 预测 `sid1`）**：一个固定维度 `K0 × 4`（主配置 `64 × 4 = 256`）的全局兴趣分布向量。
2. **SHS 检索桶（用于细粒度 Step 2/3 预测 `sid2, sid3`）**：按一级码 `c0` 归类的近期同桶历史序列（附带可选 **SN 语义近邻稀疏增强**）。

---

## 1. 模块一：原型对齐与 SID-Tier 兴趣直方图（`src/features/sid_tier.py`）

### 1.1 原型向量对齐（Prototype Alignment，论文 Eq. 2）
- 离散一级码 $k \in \{0, \dots, K_0 - 1\}$ 本身没有连续向量含义，所以用该语义簇内所有物品向量的均值作为原型：
  $$\tilde{h}_k^{\text{raw}} = \frac{1}{|\mathcal{V}_k|} \sum_{v \in \mathcal{V}_k} h_v, \quad \mathcal{V}_k = \{v \in \mathcal{V} \mid c_0(v) = k\}$$
  *(若出现极端空簇，用全库物品均值兜底。)*
- **关键修复（修掉 `cst20/GLASS` 的 Bug！）**：
  多个单位向量求平均后，其 L2 模长必然 `< 1`。作者源码 `prepare_glass.py#L472` 未对 $\tilde{h}_k^{\text{raw}}$ 和 $h_v$ 做 L2 归一化就直接 `np.dot`，算出来的根本不是余弦相似度！
  我们的实现必须显式执行：
  $$\tilde{h}_k = \frac{\tilde{h}_k^{\text{raw}}}{\|\tilde{h}_k^{\text{raw}}\|_2 + \epsilon}$$
  加上 Stage 2 已对所有 $h_v$ 做了 L2 归一化，此时矩阵乘法 `cos_mat = item_emb @ prototypes.T` 的每一个元素都严格是余弦相似度，保证落在 `[-1.0, 1.0]` 内！

### 1.2 相似度分桶直方图（论文 Eq. 3 & Figure 1b）
- **4 档分箱边界**（来自作者源码 `BIN_BOUNDARIES`）：
  $$\text{bins} = [-1.0,\ -0.1,\ 0.0,\ 0.1,\ 1.0]$$
  即把余弦相似度分成 4 个强度档位（Tier）：强负相关 `[-1, -0.1)`、弱负相关 `[-0.1, 0)`、弱正相关 `[0, 0.1)`、强正相关 `[0.1, 1.0]`。
- 对任意样本的长期历史 $H_{\text{long}}$（长度 $L_{\text{long}}$）：
  - 先取出这 $L_{\text{long}}$ 个历史物品与 $K_0$ 个原型的相似度，统计每个原型 $k$ 在 4 个档位里的命中次数 `counts[k, 0..3]`。
  - **归一化（对齐论文 Figure 1b 的 `Norm` 与作者源码）**：除以 $L_{\text{long}}$ 得到频率分布 `t_k ∈ [0, 1]^4`（若 $L_{\text{long}} = 0$ 则全 0）。
  - 拼接所有 $K_0$ 个一级码得到向量 `x ∈ R^{K0 * 4}`（`K0=64` 时为 `256` 维，`K0=128` 时为 `512` 维）。

### 1.3 增量前缀和加速技巧（几秒算完 3.8 万条无穿越样本！）
- 如果笨办法对 3.8 万条样本每次重新做大矩阵乘法，不仅慢而且重复算了很多次。
- **高效做法**：
  1. 预先离线算好**全物品池**的分箱索引表 `item_bin_idx (M, K0)`（`uint8`，取值 `0, 1, 2, 3`，体积仅 `10728 × 64 ≈ 0.68 MB`！）。
  2. 对每个用户 `u` 的全部 10 条样本（8 train + 1 val + 1 test），它们的 `long_end = target_pos - 50` 是单调递增的！
  3. 沿着该用户序列从头扫一遍，边走边用 `hist_counts[np.arange(K0), item_bin_idx[item]] += 1` 增量累加，每走到一个样本的 `long_end` 就快照一次 `hist_counts / long_end`！
  4. **结果**：时间复杂度降到 $O(\text{TotalEvents} \times K_0)$，纯 CPU **3 秒内算完 KuaiRec 全部 37,900 条样本**，且 100% 严防时间穿越！

---

## 2. 模块二：语义近邻表（SN）与稀疏增强策略（`src/features/semantic_search.py`）

> `cst20/GLASS` 源码虽然保存了 `codebook_similarity_matrix`，但**完全漏写了 SN 检索逻辑**。我们按论文 Section 4.3.1 完整实现，并在 YAML 中做成可配置开关，用来复现论文 Figure 3！

### 2.1 静态语义近邻字典（离线只算一次）
1. 拿 $K_0$ 个一级码的向量（支持配置两种来源：默认使用归一化后的原型向量 `prototypes`，或直接使用 RQ-VAE 第 0 层码本权重 `rq.vq[0].embedding`，两者均可一键切换验证），计算两两余弦相似度矩阵 `code_sim (K0, K0)`。
2. 对每个一级码 $c \in \{0, \dots, K_0 - 1\}$，排除自身后按相似度从高到低排序，记录 Top-$k$ 最近语义近邻列表 `neighbor_table[c] = [n_1, n_2, ..., n_k]`（默认 `k = 3`）。

### 2.2 动态长度校验与近邻补齐（触发条件）
设单次检索最大保留长度为 $L_{\text{ret}} = 30$，稀疏触发阈值为 $\tau$（默认 `τ = 10`，可调）：
1. 给定样本的长期历史 $H_{\text{long}}$ 与查询一级码 $c_0$，先精确硬搜索所有满足 `item_c0 == c0` 的历史物品，按**时间从旧到新**排列，得到基础集合 $R(c_0)$。
2. **如果未开启 SN**，或 $|R(c_0)| \ge \tau$：
   - 直接截取最近的最多 $L_{\text{ret}} = 30$ 条：`R(c0)[-30:]`。
3. **如果开启 SN 且 $|R(c_0)| < \tau$**（触发稀疏补齐）：
   - 按 `neighbor_table[c0]` 顺序依次引入语义近邻码 $n_1, n_2, \dots$ 在 $H_{\text{long}}$ 中对应的历史物品，与原始 $R(c_0)$ 合并（保留各自原始交互时间戳排序，或原始命中置后更靠近近期），直到总数达到 $\tau$（或用完 Top-$k$ 近邻），最后截断至最多 $L_{\text{ret}} = 30$ 条。

> **为什么论文 Figure 3 会出现“大码本 `[128,128,128]` 开 SN 涨点，小码本 `[64,128,128]` 开 SN 反而略微掉点”？**
> - 当 `K0 = 128` 时，每个桶平均只有 `884 / 128 ≈ 6.9` 条历史，严重稀疏，借用近邻桶信息增益大；
> - 当 `K0 = 64` 时（CR 码本缩放），每个桶本来就有 `~13.8` 条较密集历史且聚类范围已很宽，再引入近邻等于把不相关的隔壁大类拉进来，引入噪声。我们的实现可以直接复现并验证这一经典结论！

---

## 3. 模块三：SHS 检索数据的“训/推分离”紧凑存储（彻底解决作者 OOM 坑！）

作者源码把验证/测试集的 64 个检索桶写成 64 列嵌套 Python List 放进 Parquet，加载时转成数亿个 Python 对象导致内存爆炸。我们改为**全连续 `int16` NumPy 矩阵存储**（单次顺序读盘，显存/内存极小）：

| 集合 | 存储张量 | 形状（以 KuaiRec `K0=64, L_ret=30` 为例） | 磁盘/内存占用 | 构造方式 |
| :--- | :--- | :--- | :--- | :--- |
| **Train** | `train_sim_tokens.npy` | `(30320, 90)` `int16` | **~5.2 MB** | 已知真值 `target_c0`，直接查该样本 `long_history` 对应桶（可选 SN）取最近 30 条，左侧补 `0 (PAD)` |
| **Valid** | `val_all_sim_tokens.npy` | `(3790, 64, 90)` `int16` | **~43 MB** | 对该样本 `long_history`，把全部 `0..63` 共 64 个桶全部算好（可选 SN）并左侧补 `0` |
| **Test** | `test_all_sim_tokens.npy` | `(3790, 64, 90)` `int16` | **~43 MB** | 同 Valid |

*(注：若在 Phase 2 跑 TAOBAO-MM 验证/测试集 3.1 万样本，`(31205, 64, 90)` `int16` 约 350 MB，可用 `np.memmap` 内存映射零拷贝按需读取，依然丝毫不卡内存！)*

---

## 4. Stage 3 落盘产物契约

```text
<artifact_dir>/stage3_<K0>_<K1>_<K2>_sn<0|1>/
├── prototypes.npy              # (K0, D) float32，L2 归一化后的一级簇原型
├── code_sim_matrix.npy         # (K0, K0) float32，一级码本两两余弦相似度
├── neighbor_table.npy          # (K0, top_k) int16，每个一级码的静态最近邻表
├── train_sidtier.npy           # (N_train, K0*4) float32
├── val_sidtier.npy             # (N_val, K0*4) float32
├── test_sidtier.npy            # (N_test, K0*4) float32
├── train_sim_tokens.npy        # (N_train, L_ret*3) int16
├── val_all_sim_tokens.npy      # (N_val, K0, L_ret*3) int16
├── test_all_sim_tokens.npy     # (N_test, K0, L_ret*3) int16
└── feature_stats.json          # 统计：平均检索命中长度、空桶率、SN 触发比例
```
