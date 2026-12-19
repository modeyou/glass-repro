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
| [06_experiment_log_and_iterations.md](docs/06_experiment_log_and_iterations.md) | KuaiRec v1 → 离线瓶颈诊断 → v2 因果消融 → v3（展开重排 + 严格前缀 CF Tokenizer + Bootstrap 显著性）完整实验日志 |
| [07_session_handoff.md](docs/07_session_handoff.md) | 项目资产映射、Colab 流程与实验状态交接手册 |

---

## KuaiRec 核心实验演进（`test`, 3,790 users, `beam=20`）

| 阶段 / 模型 | 核心改动 | `item_R@5` | `item_N@5` | `item_R@20` | `item_N@20` | 相对 v1 (`N@20`) |
|---|---|---:|---:|---:|---:|---:|
| v1 `glass_full` | 原始实现复现 | 0.0451 | 0.0308 | 0.1158 | 0.0506 | baseline |
| v2 `v2_glass_full_centered_tier` (`bucket_all`) | 修复 T5 logit 缩放、分层 CE、空桶 Gate、去均值 SID-Tier | 0.0610 | 0.0438 | 0.1174 | 0.0596 | +17.7% |
| v3 Stage A `v2_glass_full_centered_tier` (`joint_posterior`) | 零重训联合后验展开重排（挽回 84/89 挤占流失） | 0.0752 | 0.0501 | 0.1396 | 0.0685 | +35.3% |
| v3 `c2_b2_tiger` (`joint_posterior`) | 严格前缀 50% SVD-CF + 50% 文本 Tokenizer（碰撞率 `12.03%→3.67%`）+ TIGER | 0.0784 | **0.0514** | 0.1446 | 0.0704 | +39.1% |
| v3 `d_glass_centered` (`seed=2025`, `joint_posterior`) | CF+文本 Tokenizer + GLASS (`centered_tier`) | **0.0789** | 0.0501 | 0.1456 | 0.0692 | +36.8% |
| **v3 `e_seed2026` (`seed=2026`, `joint_posterior`)** | **CF+文本 Tokenizer + GLASS (`centered_tier`, 复核)** | 0.0773 | 0.0503 | **0.1493** | **0.0707** | **+39.8%** |
| 本地强基线 `sasrec` (Full CE, L=50) | 全库 Softmax 交叉熵（无 beam 截断） | 0.0810 | 0.0515 | 0.1712 | 0.0769 | — |

- 完整实验日志、配对 Bootstrap 95% CI 与三张诊断图（CRP、Gate-vs-Length、展开损失）见 [docs/06_experiment_log_and_iterations.md](docs/06_experiment_log_and_iterations.md) 与 [reports/v3/](reports/v3/)。
- 本地测试基线：128/128 单元测试通过（`pytest -v tests/`），`ruff check` 零错误。

---

## 仓库目录结构

```text
glass-repro/
├── README.md
├── .gitignore
├── requirements.txt
├── docs/                                # 分模块讲解、实验日志与交接文档 (00..07)
├── configs/                             # YAML 配置（数据集、模型、v1/v2/v3 消融）
├── src/                                 # 核心源码（data / tokenizer / features / models / inference / eval）
├── scripts/                             # Stage 1~5、瓶颈诊断与 v3 评测脚本
├── reports/v3/                          # v3 最终测试报告、Bootstrap CI 与诊断图表
├── notebooks/                           # Colab 全流程启动器 Notebook (Cell 1..10)
└── tests/                               # 128 项本地 CPU 单元测试（覆盖维度、零泄漏与重排逻辑）
```

> **数据与产物存放原则**：代码与轻量配置走 GitHub；原始数据、特征矩阵、Checkpoint 与日志统一落盘到 Google Drive（`/MyDrive/glass_repro/`）或本地未追踪目录 `artifacts/`。
