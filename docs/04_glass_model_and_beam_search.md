# 04. Stage 4：GLASS 模型架构、防泄露机制与 3 步动态 Beam Search 深度解析

本文档是整个代码库的核心复习资料，完整拆解：
1. GLASS 的 Encoder / Decoder 张量流与 **两个极容易踩坑的隐藏设计**（Step-0 防泄露、雪花 `no_grad` 词表 + `sim_projector`）
2. 3 步动态 Beam Search 的逐行张量 shape 变化（`torch.gather` 切桶 + `global_indices` 同步重排）
3. 前缀树 **Trie 约束解码** 的实现原理
4. **论文公式 vs 作者源码 `cst20/GLASS` 逐项差异对照表**

---

## 1. 一张图看懂 GLASS 完整张量流（主配置 `d=96, K0=64, short=50, ret=30`）

```text
=======================  训练期 (Teacher Forcing，一次并行前向)  =======================

[1. Encoder 分支]
  history_tokens: (B, 150) ──► self.shared ──► (B, 150, 96) ──┐
                                                              ├─ concat ──► (B, 151, 96)
  sidtier:        (B, 256) ──► sidtier_mlp ──► (B,   1, 96) ──┘                 │
                                                                         4 层 T5 Encoder
                                                                                ▼
                                                                    O_enc: (B, 151, 96)

[2. SHS 检索表征分支]
  sim_input_ids:  (B, 90) ──► no_grad(self.shared) ──► sim_projector ──► sim_hidden: (B, 90, 96)
                              (❄️ 断梯度防词表污染)    (🔥 可训练 96x96)

[3. Decoder 分支 (共 4 层 DualAwareT5Block)]
  decoder_input_ids = [BOS, sid1, sid2]: (B, 3) ──► self.shared ──► (B, 3, 96)
                                                                       │
                                                          Causal Self-Attn (下三角掩码)
                                                                       ▼
                                                                X: (B, 3, 96)
                                                       ┌───────────────┴───────────────┐
                                                       ▼                               ▼
                                     Z_short = CrossAttn_hist(X, O_enc)    Z_ret = CrossAttn_sim(X, sim_hidden)
                                                (B, 3, 96)                          (B, 3, 96)
                                                       └───────────────┬───────────────┘
                                                                       ▼
                                             g = sigmoid(W_g([Z_short ; Z_ret]))   ← (B, 3, 96)
                                             ⚠️ 关键防泄露：g[:, 0, :] = 0.0  且  Z_ret[:, 0, :] = 0.0
                                             Z_ctx = (1 - g) * Z_short + g * Z_ret
                                                                       ▼
                                                     Residual + LayerNorm + FFN (d_ff=1024)
                                                                       ▼
                                               lm_head (权重绑定 self.shared) ──► logits: (B, 3, 322)
                                               CrossEntropyLoss vs labels [sid1, sid2, sid3]
```

---

## 2. 核心设计细节逐项精讲（复习 & 面试重点）

### 2.1 为什么训练期必须写 `g[:, 0, :] = 0`？（Step-0 防泄露）
- Decoder 输入 `[BOS, sid1, sid2]` 对应三个预测位置：
  - **位置 0**：看到 `BOS`，预测 **`sid1`**
  - **位置 1**：看到 `BOS, sid1`，预测 **`sid2`**
  - **位置 2**：看到 `BOS, sid1, sid2`，预测 **`sid3`**
- 训练样本里的 `sim_input_ids` 是提前拿**真值 `sid1`** 搜出来的同桶历史（里面全是 `sid1` 开头的物品）。
- 如果位置 0 允许融合 `Z_ret`，模型只需偷看 `sim_input_ids` 里的第一个 token 就能几乎 100% 猜中 `sid1`——训练准确率虚高，一到推理期（Step 1 没有 `sim_input_ids`）立刻暴跌！
- 因此必须在每层 Decoder 里将位置 `0` 的 `Z_ret` 和 `g` 强制乘 `0`，并配套单元测试 `tests/test_glass_step0_leakage.py` 永久锁死该约束。

### 2.2 `no_grad` 共享词表 + `sim_projector` 是怎么配合的？
- **词表来源**：`self.shared = nn.Embedding(vocab_size, d_model)`（如 `(322, 96)`），随机初始化、随模型训练，与 `lm_head.weight` 共享权重。
- **检索侧查表**：
  ```python
  with torch.no_grad():
      sim_emb = self.shared(sim_input_ids)    # (B, 90, 96), ❄️ 不反向改写词表
  sim_hidden = self.sim_projector(sim_emb)    # (B, 90, 96), 🔥 线性对齐空间
  ```
- **原因**：① 同一条检索序列中 `sid1` 重复出现多达 30 次，截断梯度可防高频桶把主词表冲歪（对应论文 Fig 1c 雪花图标）；② `sim_emb` 是未过 Encoder 的底层词向量，加一层 `nn.Linear(96, 96)` 帮助它与高层 Decoder Query 对齐。

### 2.3 空检索序列（全 PAD）时的数值安全保护
- 实际数据中，某条 Beam 猜出的 `sid1` 可能在用户长期历史里**一条记录都没有**（`sim_attention_mask` 全为 0）。
- 如果直接把全 `-1e9` 的 mask 送进 `softmax`，在 `fp16` 下容易出现 `NaN`！
- **工程防呆写法**：在 `CrossAttn_sim` 中检测到全 mask 行时，强制将其 `Z_ret` 置 `0`（或用 `torch.where(has_valid_sim, out_sim, 0.0)`），确保无论开不开 AMP `bf16/fp16` 都绝不产出 `NaN`！

### 2.4 一键消融开关设计（`src/models/glass.py`）
通过 2 个布尔开关，同一个 `GLASS` 类就能无痛演变成全部 4 个核心消融变体：
- `use_sidtier=False, use_shs=False` → **TIGER (Vanilla)**
- `use_sidtier=True,  use_shs=False` → **+SID-Tier**
- `use_sidtier=False, use_shs=True`  → **+SHS + Gate**
- `use_sidtier=True,  use_shs=True`  → **GLASS Full**

---

## 3. 3 步动态 Beam Search 逐行张量推演（`src/inference/beam_search.py`）

设批量大小 `B`，Beam 宽度 `K = 20`，一级码本数 `N = K0 = 64`，单桶展平长度 `FlatLen = 90`：

### 准备阶段
- 跑 1 次 Encoder → `O_enc: (B, 151, 96)`，`enc_mask: (B, 1, 1, 151)`。
- 从 DataLoader 拿到全桶检索张量 `all_sim_ids: (B, 64, 90)`，`all_sim_mask: (B, 64, 90)`。

### Step 1：预测 `sid1`（粗粒度大类，**不开 SHS**）
1. `curr_ids = full((B, 1), BOS_ID)`。
2. 调 `forward_decoder(curr_ids, O_enc, enc_mask, sim_hidden=None)` → `logits: (B, 1, V)`，取末位 `(B, V)`。
3. **施加合法约束 Mask**：只保留 Layer 0 合法区间（`1 .. 64`，或 Trie 根节点存在的合法子节点），其余 token 的 logit 设为 `-inf`。
4. 取 `log_softmax` 后 `topk(K)`：
   - `beam_scores: (B, K)`
   - `topk_sid1: (B, K)`（值严格落在 `1 .. 64`）

### 【核心动态步骤】：为每条 Beam 独立切换检索抽屉（`torch.gather`）
1. 把词表 token 转回 0-based 桶下标：`bucket_idx = topk_sid1 - L0_OFFSET` → `(B, K)`，严格在 `[0, 63]`。
2. 展开索引并在桶维度 `dim=1` 抓取：
   ```python
   gather_idx = bucket_idx.unsqueeze(-1).expand(B, K, FlatLen)        # (B, K, 90)
   sel_sim_ids  = torch.gather(all_sim_ids,  dim=1, index=gather_idx) # (B, K, 90)
   sel_sim_mask = torch.gather(all_sim_mask, dim=1, index=gather_idx) # (B, K, 90)
   ```
3. 合并 Batch 与 Beam 维，准备并行解码：
   - `real_sim_hidden`: `(B*K, 90, 96)`（经 `shared` + `sim_projector`）
   - `real_sim_mask`: `(B*K, 1, 1, 90)`
   - `O_enc`: `O_enc.repeat_interleave(K, dim=0)` → `(B*K, 151, 96)`
   - `curr_ids`: `[BOS, sid1]` → `(B*K, 2)`
   - `beam_scores`: 展平为 `(B*K,)`

### Step 2：预测 `sid2`（开启双路融合 + 门控 + 同步重排）
1. 调 `forward_decoder(curr_ids, O_enc, enc_mask, real_sim_hidden, real_sim_mask)` → 取末位 logits `(B*K, V)`（同时可记录当前步各层 `gate` 值用于 Figure 4 分析！）。
2. **施加合法约束 Mask**：
   - 基础版：仅放行 Layer 1 合法区间（`65 .. 192`）；
   - **Trie 增强版**：查前缀树，仅放行真实物品库中前缀 `(sid1, ?)` 存在的合法子节点！
3. 计算累计分：`cand_scores = beam_scores[:, None] + log_probs` → reshape 成 `(B, K * V)` → `topk(K)`：
   - `prev_beam = best_idx // V`（该新候选源自上一轮哪条 Beam）
   - `new_tok   = best_idx % V`（新选中的 `sid2`）
   - `global_idx = (arange(B)[:, None] * K + prev_beam).reshape(-1)` → `(B*K,)`
4. **同步重排所有绑定状态（绝对不能漏掉 `real_sim_hidden`！）**：
   ```python
   curr_ids        = torch.cat([curr_ids[global_idx], new_tok.reshape(-1, 1)], dim=1)  # (B*K, 3)
   O_enc           = O_enc[global_idx]
   enc_mask        = enc_mask[global_idx]
   real_sim_hidden = real_sim_hidden[global_idx]    # ⚠️ 必须重排，否则挂错抽屉！
   real_sim_mask   = real_sim_mask[global_idx]
   beam_scores     = best_scores.reshape(-1)
   ```

### Step 3：预测 `sid3`（同理扩展一次，**直接结束！**）
- 重复 Step 2 逻辑，只在 Layer 2 区间（`193 .. 320`）或 Trie 合法子节点 `(sid1, sid2, ?)` 中选 Top-K。
- 去掉开头的 `BOS`，输出最终结果 **`preds: (B, K, 3)`** 与 **`scores: (B, K)`**。
- **彻底修复作者源码多跑第 4 步再切片的 Bug！**

---

## 4. 前缀树 Trie 约束解码（`src/inference/trie.py`）

- **问题**：如果不加前缀树约束，即使限制了每层区间，模型仍可能拼出 `(6, 77, 300)` 这样**在物品库里根本不存在**的“幻觉 SID”，浪费 Beam 槽位。
- **实现**：离线把全库 10,728 个合法物品的 3 位 token `(t0, t1, t2)` 插入一棵深度为 3 的字典树：
  - `root -> {valid t0}`
  - `node(t0) -> {valid t1}`
  - `node(t0, t1) -> {valid t2}`
- 解码时把允许的 token 列表预建成布尔 Mask 缓存，Step 1/2/3 查表 $O(1)$ 屏蔽非法分支。
- **面试加分点**：YAML 里提供 `constraint_mode: "none" | "layer" | "trie"` 三档开关，专门做一组消融展示“非法 SID 比例从 X% 降到 0%”及对 Recall/NDCG 的提升！

---

## 5. 论文公式 vs 作者源码 `cst20/GLASS` 完整差异速查表

| 项 | 论文规定 | 作者源码 `cst20/GLASS` | 本项目默认采用 & 可配开关 |
| :--- | :--- | :--- | :--- |
| **Attention Heads** | `8`（Section 5.1.2） | 默认 `6` | 默认 `8`（YAML 可改） |
| **Early Stopping** | `50` | 默认 `100` | 默认 `50`（每 N 轮验证省算力） |
| **SID-Tier 拼接位置** | 短序列末尾 `[E_short; e_tier]`（Eq. 6） | 短序列开头 `[e_tier; E_short]` | 默认末尾，`sidtier_pos: "tail"\|"head"` 可对照 |
| **Gate 输入向量** | `[Z_short; Z_ret]`（Eq. 12） | `[normed_X; Z_ret]` | 默认论文 `[Z_short; Z_ret]`，`gate_input: "paper"\|"author"` 可对照 |
| **Token 词表 & BOS** | 3 层 `[64, 128, 128]` | 步长 128 导致 L2 末位 `384 == BOS` | **修复**：紧致无冲突偏移，`BOS = 321` |
| **Beam Search 步数** | 生成 3 位 SID | `max_length=4` 多解 1 步再切片 | **修复**：严格生成 3 步即止 |
| **SID-Tier 相似度** | 余弦相似度 `Cos ∈ [-1, 1]` | 未 L2 归一化直接 `np.dot` | **修复**：严格 L2 归一化余弦相似度 |
| **SN 语义近邻** | Section 4.3.1 完整定义 | 未实现（只存了相似度矩阵） | **补齐**：支持 `use_sn: true/false` 完整消融 |
| **工程性能** | — | 开启 `set_detect_anomaly(True)`、无 AMP、64 列 Parquet 易 OOM | **修复**：关闭异常检测、开 `bf16/fp16` AMP、紧凑 `int16` 张量 |
