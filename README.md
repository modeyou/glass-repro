# GLASS-Repro: Coarse-to-Fine Long-term Interest Modeling for Generative Recommendation

基于纯 PyTorch 的 **GLASS**（*Coarse-to-Fine Long-term Interest Modeling for Generative Recommendation*, ACM RecSys 2026）工程化复现与深度实验项目。

本项目以论文公式与作者源码 [`cst20/GLASS`](https://github.com/cst20/GLASS) 为双重基准，系统性修复了开源初版代码中的多项工程与算法缺陷（时间穿越、Token 384/BOS 冲突、Beam Search 多解一步、SID-Tier 余弦未归一化、SN 稀疏增强缺失、`set_detect_anomaly` 性能拖慢与评估集 OOM 风险），并补齐 **Trie 前缀树约束解码**、**SID-level & Item-level 双口径评测**、**CRP 排序退化诊断**与 **Gate 可解释性分析**。

---

## 核心文档索引（复习 & 开发规范）

所有模块在编码前均有独立设计文档，既是个人复习材料，也是后续分阶段交给 Codex 实现的工程契约：

| 文档 | 内容概览 |
| :--- | :--- |
| [00_architecture_and_workflow.md](docs/00_architecture_and_workflow.md) | 精简仓库目录设计、模块职责、四端协同（本地/GitHub/Drive/Colab）、200 CU 算力分配与分阶段实施路线 |
| [01_data_pipeline.md](docs/01_data_pipeline.md) | KuaiRec 与 TAOBAO-MM 原始数据来源、下载命令、原始字段详解、无穿越时序切分协议与零冗余存储格式 |
| [02_embedding_and_rqvae.md](docs/02_embedding_and_rqvae.md) | 文本/多模态 Embedding 提取、3 层 RQ-VAE 训练与冲突率体检、紧致无冲突 Token 词表设计 |
| [03_long_term_features.md](docs/03_long_term_features.md) | 原型向量与 L2 归一化、SID-Tier 相似度直方图、SHS 训/推分离紧凑检索桶、语义近邻增强（SN） |
| [04_glass_model_and_beam_search.md](docs/04_glass_model_and_beam_search.md) | GLASS Encoder/Decoder、双路 Cross-Attention + 自适应门控、Step-0 防泄露、3 步动态 Beam Search、Trie 约束与源码差异表 |
| [05_eval_baselines_and_resume.md](docs/05_eval_baselines_and_resume.md) | 双口径评测、CRP & Gate 诊断、基线与消融实验矩阵、推荐算法实习面试高频追问清单 |

---

## 仓库目录设计（规划版）

```text
glass-repro/
├── README.md
├── .gitignore
├── requirements.txt
├── docs/                                # 分模块讲解与工程契约文档
│   ├── 00_architecture_and_workflow.md
│   ├── 01_data_pipeline.md
│   ├── 02_embedding_and_rqvae.md
│   ├── 03_long_term_features.md
│   ├── 04_glass_model_and_beam_search.md
│   └── 05_eval_baselines_and_resume.md
├── configs/                             # YAML 配置（数据集、模型、消融）
│   ├── kuairec.yaml
│   ├── taobao_mm.yaml
│   └── experiments/
├── src/                                 # 核心源码（约 15 个精简模块化 .py）
│   ├── data/                            # Stage 1: 清洗、切分、统一 Dataset
│   ├── tokenizer/                       # Stage 2: Embedding、RQ-VAE、词表映射
│   ├── features/                        # Stage 3: SID-Tier、SHS 检索桶、SN 近邻
│   ├── models/                          # Stage 4: GLASS、TIGER、DualGR、SASRec、HSTU
│   ├── inference/                       # Stage 4: 3 步动态 Beam Search & Trie 约束
│   └── eval/                            # Stage 5: 双口径指标、CRP、Gate 诊断
├── scripts/                             # Stage 1~5 命令行入口脚本
├── notebooks/                           # 极简 Colab 启动器 Notebook
└── tests/                               # 本地 CPU 1 分钟单元测试（防维度/穿越 Bug）
```

> **数据与产物存放原则**：代码与轻量配置走 GitHub；原始数据、特征矩阵、Checkpoint 与日志统一落盘到 Google Drive（`/MyDrive/glass_repro/`）或本地未追踪目录 `artifacts/`。
