# 02. Stage 2：语义向量提取、RQ-VAE 量化与无冲突词表设计

Stage 2 的核心任务是把每个离散的原始物品（`item_idx ∈ [0, M-1]`），通过**多模态/文本语义表示 + 残差量化（RQ-VAE）**，压缩成 3 位由粗到细的层次化语义 ID（Semantic ID, SID），并建立一张**绝对不会发生编号冲突的 Token 词表**。

---

## 1. 先理清一个核心概念：项目里的两套 Embedding

复习时一定要把下面两套向量彻底分清，面试高频考到：

| 维度 | 第一套：离线物品语义向量 `item_emb` | 第二套：Transformer 词表 `model.shared` |
| :--- | :--- | :--- |
| **来源** | 预训练模型（KuaiRec 用 BGE 编码文本；TAOBAO-MM 用官方多模态对比学习向量） | 随机初始化的 `nn.Embedding(vocab_size, 96)` |
| **维度** | `512`（如 `bge-small-zh-v1.5`）或官方多模态维度 | `d_model = 96` |
| **用在哪里** | **仅用于 Stage 2 训 RQ-VAE + Stage 3 算 SID-Tier 相似度** | **用于 Stage 4 GLASS 的 Encoder / Decoder / SHS 查表与 `lm_head`** |
| **训 GLASS 时更新吗？** | 不进 GLASS，完全离线冻结 | 随 GLASS 端到端反向传播训练（SHS 侧除外，加 `no_grad`） |

---

## 2. Stage 2a：物品语义向量提取（`src/tokenizer/embedder.py`）

### KuaiRec 文本拼接与编码
1. 从 `item_meta.parquet`（对应 `kuairec_caption_category.csv` + `item_categories.csv`）把每个视频的多字段信息拼成规整中文描述：
   ```text
   类目：{first_level_category_name} - {second_level_category_name} - {third_level_category_name}；
   标签：{topic_tag}；封面：{manual_cover_text}；文案：{caption}
   ```
   *(缺失字段用空字符串跳过；若某视频全字段缺失，用兜底占位符 `"未知类别短视频"` 避免空串报错。)*
2. 使用开源中文句向量模型 **`BAAI/bge-small-zh-v1.5`**（512 维，轻量高质，10,728 条视频在 Colab L4 上 **< 30 秒** 编码完成；也可在 YAML 一键切换 `BAAI/bge-base-zh-v1.5`）。
3. **关键一步：强制 L2 归一化**（`emb = emb / np.linalg.norm(emb, axis=-1, keepdims=True)`），存为 `float32` 矩阵 `item_emb.npy (M, D)`。
   - **好处**：之后所有向量点积 `A @ B.T` 都严格等价于余弦相似度，范围严格落在 `[-1, 1]`！

### TAOBAO-MM 多模态向量还原
- 直接从 `scl_embedding_int8_p90.parquet` 按 `item_idx` 顺序提取 `205_c`，若为 `int8` 则 `/ 127.0` 转为 `float32`，同样执行 **L2 归一化** 存为 `item_emb.npy (M, D)`。

---

## 3. Stage 2b：3 层 RQ-VAE 语义量化（`src/tokenizer/rqvae.py`）

### 3.1 为什么要用残差量化（Residual Quantization）？
- 如果只做 1 层 K-Means 聚类（比如 1 万个物品分 64 类），粒度太粗，没法定位具体物品；如果直接分 1 万类，词表太大且没有层次结构。
- **3 层 RQ-VAE** 采用“剥洋葱”式的残差逼近：
  1. MLP Encoder 把物品语义向量 $h_v \in \mathbb{R}^D$ 压到隐向量 $z \in \mathbb{R}^{32}$。
  2. **第 0 层（粗粒度大类）**：在码本 $\mathcal{C}_0$（大小 $K_0 = 64$）里找最近码字 $e_{c_0}$，留下残差 $r_1 = z - e_{c_0}$。
  3. **第 1 层（中粒度子类）**：用残差 $r_1$ 在码本 $\mathcal{C}_1$（大小 $K_1 = 128$）里找最近码字 $e_{c_1}$，留下残差 $r_2 = r_1 - e_{c_1}$。
  4. **第 2 层（细粒度单品）**：用残差 $r_2$ 在码本 $\mathcal{C}_2$（大小 $K_2 = 128$）里找最近码字 $e_{c_2}$。
  5. 量化重建向量 $\hat{z} = e_{c_0} + e_{c_1} + e_{c_2}$，送进对称 MLP Decoder 重建 $\hat{h}_v$。
- **总损失**：
  $$\mathcal{L}_{\text{RQ-VAE}} = \|\hat{h}_v - h_v\|_2^2 + \sum_{j=0}^{2} \Big( \|\text{sg}[r_j] - e_{c_j}\|_2^2 + \beta \|r_j - \text{sg}[e_{c_j}]\|_2^2 \Big)$$
  其中 `sg[·]` 是 Straight-Through Estimator（直通梯度估计），默认 `β = 0.25`。

### 3.2 关键训练配置（对齐 `cst20/GLASS/rqvae/main.py`）
- **两套必训码本（用于论文 Figure 3/4 的稀疏增强消融！）**：
  1. **`[64, 128, 128]`**（主配置，即论文 CR 码本缩放策略：把第 0 层压缩到 64 个大桶，显著提升 SHS 检索桶内历史密度！）
  2. **`[128, 128, 128]`**（对照组，用来验证高粒度码本下 SHS 稀疏瓶颈以及 SN 语义近邻的补救效果）
- **结构与超参**：
  - `e_dim = 32`，MLP `layers = [512, 256, 128, 64]`（与输入维度自适应拼接）
  - **K-Means 初始化**（`kmeans_init = True, kmeans_iters = 100`）：首轮用 K-Means 质心初始化码本，避免随机初始化导致“死码（Dead Codes）”。
  - **Sinkhorn-Knopp 均衡约束**（`sk_epsilons = [0.0, 0.0, 0.003], sk_iters = 50`）：**仅在训练期启用**，在最细的第 2 层施加轻微最优传输约束把物品均匀推开，降低冲突率；**推理生成冻结 SID 时关闭（`use_sk = False`）**，严格按最近邻分配。
  - **数据全量进显存**：10,728 个物品仅占几 MB，全量放 GPU 上训 300 epoch 在 L4 上不到 **2 分钟**！

### 3.3 冲突率体检报告（Tokenizer 必须验收的 4 个指标）
生成冻结的 `item_to_sid.npy (M, 3)` 后，脚本自动输出 `rqvae_report.json`：
1. **重建 MSE 误差**（确保语义没丢）
2. **各层码本利用率**（比如 Layer 0 是否 64/64 = 100% 全部激活，无严重死码）
3. **冲突率（Collision Rate）**：`1 - unique_sids / num_items`（以及最大冲突深度，即同一个 3 位 SID 最多撞了几个视频）
4. **一级桶物品分布统计**：每个一级码包含物品数的均值/最小/最大/中位数（直观预判 SHS 的检索密度！）

> **关于第 4 位冲突消解码的策略说明**：
> 与论文和 `cst20/GLASS` 保持一致，GLASS 模型本身只生成 **3 位语义码 `[c0, c1, c2]`**（不额外预测无语义的第 4 位自增码，避免破坏纯语义生成）。而在 Stage 5 做 **Item-level 评测**时，我们用冻结的 `sid_to_items` 倒排映射表把撞到同一 SID 的物品按训练集流行度（或固定确定性顺序）展开成物品榜单——既忠实复现论文，又保证与 SASRec / HSTU 100% 公平可比！

---

## 4. 紧致无冲突词表设计（`src/tokenizer/vocab.py`）

### 为什么必须推翻作者源码的词表编号？
作者源码 `cst20/GLASS/glass/dataset.py` 写了固定步长 `128` 偏移：
- `Layer 0` → `1 ~ 64`
- `Layer 1` → `129 ~ 256`
- `Layer 2` → `257 ~ 384`（`127 + 2 * 128 + 1 = 384`！）
- **`BOS = 384`！直接和 Layer 2 最后一个合法码撞车！**
- 而且源码 `if all(x == 0): return [0, 0, 0]` 会把真正量化成 `[0, 0, 0]` 的物品错当成 `PAD`！

### 我们的紧致无冲突词表公式（对任意 `[K0, K1, K2]` 通用）

```python
PAD_ID = 0
L0_OFFSET = 1                       # Layer 0 (0..K0-1) -> [1, K0]
L1_OFFSET = 1 + K0                  # Layer 1 (0..K1-1) -> [1+K0, K0+K1]
L2_OFFSET = 1 + K0 + K1             # Layer 2 (0..K2-1) -> [1+K0+K1, K0+K1+K2]
BOS_ID    = 1 + K0 + K1 + K2        # 严格位于所有 SID 之后！
VOCAB_SIZE = BOS_ID + 1
```

以主配置 **`[64, 128, 128]`** 为例：
- `PAD = 0`
- Layer 0：`1 ~ 64`（共 64 个）
- Layer 1：`65 ~ 192`（共 128 个）
- Layer 2：`193 ~ 320`（共 128 个）
- **`BOS = 321`**，`VOCAB_SIZE = 322`
- 原始码 `[0, 0, 0]` 偏移后是 `[1, 65, 193]`，**永远不会误判为 `PAD ([0, 0, 0])`**！
- 并且 `vocab.py` 提供 `layer_token_range(depth)` 方法，推理期一步就能生成每一层的合法 Token Mask！

---

## 5. Stage 2 落盘产物契约

```text
<artifact_dir>/stage2_<K0>_<K1>_<K2>/
├── item_emb.npy              # (M, D) float32，L2 归一化后的物品语义向量（可共享于 stage2_emb/）
├── rqvae_best.pth            # RQ-VAE 最优权重（含每层 codebook embedding 权重）
├── item_to_sid_raw.npy       # (M, 3) int16，原始码，范围 [0..K0-1], [0..K1-1], [0..K2-1]
├── item_to_sid_tok.npy       # (M, 3) int16，偏移后的词表 token ID
├── sid_to_items.json         # 映射表："tok0-tok1-tok2" -> [item_idx_1, item_idx_2, ...]（用于 Trie 与 Item-level 评测）
├── vocab.json                # 词表元信息（codebook_sizes, offsets, pad_id, bos_id, vocab_size）
└── rqvae_report.json         # 重建误差、各层利用率、冲突率、最大冲突深度
```
