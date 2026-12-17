# 00. 项目整体架构、精简目录设计与多端工作流

本文档定义 `glass-repro` 的总体工程架构、仓库目录职责、四端协同管理方式（本地 / GitHub / Google Drive / Colab）以及分阶段由 Codex 实施的路线图。

---

## 1. 设计原则（为什么这样设计仓库？）

1. **阶段强解耦（Stage-by-Stage Artifacts）**：
   - 将整条链路拆为 **Stage 1（数据切分）→ Stage 2（语义编码 + RQ-VAE）→ Stage 3（离线长序列特征）→ Stage 4（模型训练 + 动态推理）→ Stage 5（评测与诊断）**。
   - 每个阶段把产物落盘到指定目录（本地 `./artifacts/<dataset>/` 或 Colab Drive `/content/drive/MyDrive/glass_repro/artifacts/<dataset>/`），下游直接读盘，**绝不耦合在一起重跑**，也不怕 Colab 断连丢进度。
2. **极简清晰，拒绝过度抽象**：
   - 核心代码控制在 ~15 个职责单一的 `.py` 文件内，保证你面试前能把**每一个核心文件从头读到尾、张量 shape 了如指掌**。
3. **双口径 & 可配置开关**：
   - 论文公式与作者开源源码 `cst20/GLASS` 存在若干细节差异（如 `SID-Tier` 放序列开头 vs 末尾、Gate 输入 `[Z_short; Z_ret]` vs `[X; Z_ret]`、是否启用 Trie 约束）。
   - 我们默认采用**修复全部 Bug 后的论文严格口径**，同时在 YAML 中保留开关，支持一键做差异消融。
4. **本地 CPU 先单测，再上云烧 GPU**：
   - 每个 Stage 配套 `tests/` 下的极速 CPU 单元测试（用 16 条假样本 10 秒验证张量维度、防时间穿越、Beam Search 重排正确性），杜绝上 Colab 才发现低级报错。

---

## 2. 精简仓库目录设计（Codex 实现蓝图）

```text
glass-repro/
├── README.md
├── .gitignore
├── requirements.txt                     # 精简依赖：torch, numpy, pandas, pyarrow, pyyaml, tqdm, sentence-transformers, pytest
├── docs/                                # 讲解与工程契约文档（00 ~ 05）
│   ├── 00_architecture_and_workflow.md
│   ├── 01_data_pipeline.md
│   ├── 02_embedding_and_rqvae.md
│   ├── 03_long_term_features.md
│   ├── 04_glass_model_and_beam_search.md
│   └── 05_eval_baselines_and_resume.md
│
├── configs/                             # 纯 YAML 配置，所有路径可通过环境变量/CLI 覆盖
│   ├── kuairec.yaml                     # KuaiRec 主配置（codebook=[64,128,128], d_model=96, 8 heads...）
│   ├── taobao_mm.yaml                   # TAOBAO-MM Phase 2 配置
│   └── experiments/                     # 一键切换消融实验（按需叠加覆盖主配置）
│       ├── tiger_vanilla.yaml           # 关闭 SID-Tier & SHS
│       ├── glass_sidtier_only.yaml      # 仅开 SID-Tier
│       ├── glass_shs_only.yaml          # 仅开 SHS + Gate
│       ├── glass_full.yaml              # 完整 GLASS (CR=[64,128,128])
│       ├── glass_128_none.yaml          # 稀疏对比：[128,128,128] 无 SN
│       ├── glass_128_sn.yaml            # 稀疏对比：[128,128,128] + SN
│       └── glass_64_sn.yaml             # 稀疏对比：[64,128,128] + SN
│
├── src/
│   ├── __init__.py
│   ├── utils/
│   │   └── io.py                        # 统一加载 YAML、固定随机种子、路径解析、JSONL 日志
│   │
│   ├── data/                            # === Stage 1: 数据协议 ===
│   │   ├── kuairec.py                   # 读 big_matrix.csv + caption_category.csv -> 清洗/排序/8:1:1 无穿越切分
│   │   ├── taobao_mm.py                 # 读 TAOBAO-MM parquet -> 对齐微缩物品池/无穿越切分
│   │   └── dataset.py                   # 统一 PyTorch Dataset & Collate（同时兼容 Train 与 Eval 分桶格式）
│   │
│   ├── tokenizer/                       # === Stage 2: 语义量化 ===
│   │   ├── embedder.py                  # KuaiRec 中文文本 BGE 编码 / TAOBAO-MM int8 反量化 + L2 归一化
│   │   ├── rqvae.py                     # 3 层 RQ-VAE（MLP Encoder/Decoder + Residual VQ + K-Means + Sinkhorn）
│   │   └── vocab.py                     # 紧致无冲突 Token 词表映射（PAD=0, L0/L1/L2, BOS）& 冲突率统计
│   │
│   ├── features/                        # === Stage 3: 离线长序列特征 ===
│   │   ├── sid_tier.py                  # 一级簇原型向量（L2 归一化）+ 余弦相似度 4 档直方图（增量前缀和）
│   │   └── semantic_search.py           # 码本相似度矩阵、Top-k 语义近邻表（SN）、训/推紧凑 SHS 检索桶
│   │
│   ├── models/                          # === Stage 4: 模型与基线 ===
│   │   ├── t5_blocks.py                 # RMSNorm, RelativePositionBias, MultiHeadAttention, DualAwareT5Block
│   │   ├── glass.py                     # GLASS 主干（开关控制退化为 TIGER / +SID-Tier / +SHS / Full）
│   │   └── baselines/                   # 高含金量对比基线（共享同一套 Stage 1 数据与 Stage 5 评测）
│   │       ├── sasrec.py                # 传统 ID 序列召回基准
│   │       ├── hstu.py                  # Meta HSTU 长序列基线
│   │       └── dualgr.py                # DualGR 长短序列生成式竞品基线
│   │
│   ├── inference/                       # === Stage 4: 解码与约束 ===
│   │   ├── trie.py                      # 合法物品 SID 前缀树（O(1) 返回每步合法子节点 Mask）
│   │   └── beam_search.py               # 3 步动态 Beam Search（Step 1 后 gather 切桶 + 同步重排 + 可选 Trie）
│   │
│   └── eval/                            # === Stage 5: 评测与深度诊断 ===
│       ├── metrics.py                   # SID-level & Item-level Recall@K / NDCG@K + 分层 acc1/2 & P1/2
│       ├── diagnostics.py               # CRP（Conditional Rank Progression）+ Gate vs 检索长度统计 + 耗时测试
│       └── trainer.py                   # 通用训练循环（AMP bf16/fp16、梯度裁剪、每 N 轮验证、Early Stop）
│
├── scripts/                             # 命令行入口（本地与 Colab 完全同一套命令！）
│   ├── 01_prepare_data.py               # 执行 Stage 1
│   ├── 02_extract_embeddings.py         # 执行 Stage 2a（提取物品向量）
│   ├── 03_train_rqvae.py                # 执行 Stage 2b（训 RQ-VAE + 冻结 SID + 体检报告）
│   ├── 04_build_features.py             # 执行 Stage 3（生成 SID-Tier + SHS 桶 + SN 近邻）
│   ├── 05_train_glass.py                # 执行 Stage 4（训练 GLASS / TIGER / 消融变体）
│   ├── 06_train_baseline.py             # 执行基线（SASRec / HSTU / DualGR）
│   └── 07_evaluate_and_diagnose.py      # 执行 Stage 5（双口径指标 + CRP + Gate 曲线 + 延迟评测）
│
├── notebooks/
│   └── run_colab.ipynb                  # 极简 Colab 启动器（5 个 Cell：挂 Drive -> git pull -> 拷贝缓存 -> 跑脚本 -> 画图）
│
└── tests/                               # 本地 CPU 单元测试（每次提交前 pytest 10 秒全过）
    ├── test_data_leakage.py             # 严格断言：任何样本的 short/long 历史下标 < target_pos
    ├── test_vocab_and_rqvae.py          # 断言：无 Token/BOS 冲突、[0,0,0] 不变 PAD、编码输出合法
    ├── test_features.py                 # 断言：余弦相似度 ∈ [-1,1]、SID-Tier 和为 1、SN 补齐逻辑正确
    ├── test_glass_step0_leakage.py      # 关键单测！修改训练 sim_input_ids 时，Step 0 logits 必须完全不变！
    └── test_beam_search_and_trie.py     # 断言：输出严格 3 token、重排后 H_ret 归属正确、Trie 输出 100% 合法物品
```

> **特别亮点**：注意 `tests/test_glass_step0_leakage.py`！我们专门写一条自动化单元测试：在训练前向时把 `sim_input_ids` 替换成全随机噪声，**断言 Decoder 第 0 步（预测 `sid1`）的 logits 差异严格为 `0.0`**——用工程测试从根本上锁死“Step-0 防泄露”！

---

## 3. 四端协同工作流（方案 A：零配置、最稳妥、易换电脑）

| 角色 | 路径 / 地址 | 存什么 | 不存什么 |
| :--- | :--- | :--- | :--- |
| **本地临时电脑** | `C:\Users\tuqia\Desktop\glass-repro`（避开 WPS 同步） | 代码、配置、文档、跑 CPU 单测 | 大数据集、大权重 |
| **GitHub（代码真相源）** | 你的 Private/Public 仓库 | 全部源码、YAML、文档、最终结果汇总表 & 图表 | `data/`、`artifacts/`、`*.pth`、`*.parquet` |
| **Google Drive（云端硬盘）** | `/MyDrive/glass_repro/` | 原始数据集、Stage 1~3 产物、Checkpoint、训练日志 | 业务源码（避免和 Git 分叉） |
| **Google Colab（GPU 算力机）** | 浏览器打开 `notebooks/run_colab.ipynb` | 临时缓存 `/content/cache/`（SSD 加速读取） | 不在网页里手改 `.py` 代码 |

### 日常标准操作流（每次开发只需 3 步）
1. **本地开发与验证**：在本地修改代码（或由 Codex 编写），运行 `pytest -q` 确认本地单测全绿 → `git add/commit/push`。
2. **Colab 跑实验**：在 Colab 打开 `run_colab.ipynb`：
   - Cell 1：挂载 Google Drive
   - Cell 2：`git clone` 或 `git pull` 拉取最新代码
   - Cell 3：把 Drive 里的特征产物 `cp -r` 到 `/content/cache/`（解决 Drive 随机读慢的问题）
   - Cell 4：运行对应 `python scripts/05_train_glass.py --config ... --artifact-dir /content/cache --save-dir /content/drive/MyDrive/glass_repro/runs/...`
3. **未来换回常用电脑**：只需 `git clone <repo-url>`，一行命令无缝衔接全部代码，云端 Drive 里的特征和权重丝毫不受影响！

---

## 4. 200 CU 算力预算规划（Available: ~199.76 CU）

| 阶段 | 推荐 Colab 硬件 | 预估耗时 | 预估消耗 CU |
| :--- | :--- | :--- | :--- |
| Phase 1 数据下载 + Stage 1 清洗（KuaiRec） | CPU 运行时 | ~15 分钟 | ~0.1 CU |
| Phase 1 Stage 2（BGE 编码 + 2 套 RQ-VAE） | L4 (~2 CU/h) | ~15 分钟 | ~0.5 CU |
| Phase 1 Stage 3（SID-Tier + SHS + SN） | CPU 运行时 | ~5 分钟 | ~0.05 CU |
| Phase 1 Stage 4（GLASS 主模型 + 6 组消融 + 稀疏实验 + 多 Seed） | L4 或 A100 | ~3~5 小时 | ~15 ~ 30 CU |
| Phase 1 基线（SASRec + HSTU + TIGER + DualGR） | L4 / A100 | ~2~3 小时 | ~10 ~ 20 CU |
| Phase 2 扩展（TAOBAO-MM 拉取必要分片 + 全流程复现） | High-RAM CPU + A100 | ~4~6 小时 | ~30 ~ 45 CU |
| **总计（含调试富余）** | — | — | **~60 ~ 100 CU（仍余约 100 CU！）** |

---

## 5. 分阶段实施路线图（Gemini 设计验收 + Codex 实现）

我们采用**小步快跑、每步可验收**的节奏，绝不一次性生成几千行黑盒代码：

1. **Milestone 1（Stage 1）**：实现 KuaiRec 数据加载、无穿越 8:1:1 切分与 `test_data_leakage.py` → Colab CPU 跑通真实 KuaiRec，核对统计表与论文 Table 1。
2. **Milestone 2（Stage 2）**：实现 BGE 文本编码、3 层 RQ-VAE、紧致词表与冲突率报告 → Colab L4 跑出 `[64,128,128]` 与 `[128,128,128]` 两套冻结 SID。
3. **Milestone 3（Stage 3）**：实现 SID-Tier（严格余弦 + 增量前缀和）、SHS 紧凑检索桶与 SN 近邻增强 → Colab 产出全部离线特征。
4. **Milestone 4（Stage 4 核心）**：实现 GLASS 主干（含 Step-0 防泄露单测）、3 步动态 Beam Search 与 Trie 前缀树 → Colab 跑出 `TIGER -> +SID-Tier -> +SHS -> GLASS Full` 首轮完整消融！
5. **Milestone 5（Stage 5 深度诊断 & 基线）**：实现双口径指标、CRP、Gate 曲线，补齐 `SASRec / HSTU / DualGR` 与稀疏增强对照（CR vs SN）。
6. **Milestone 6（Phase 2 冲刺）**：扩展 `TAOBAO-MM` 数据集，形成双数据集（短视频 + 电商多模态）完整报告与简历展示看板。
