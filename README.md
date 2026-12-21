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
| [06_experiment_log_and_iterations.md](docs/06_experiment_log_and_iterations.md) | KuaiRec v1 → v2 因果消融 → v3 CF 融合 → v4 搜索上界、商品级短历史与锁定 10 模型统一终测完整实验日志 |
| [07_session_handoff.md](docs/07_session_handoff.md) | 项目资产映射、Colab Cell 1–14 流程与最终实验状态交接手册 |
| [08_resume_and_interview_guide.md](docs/08_resume_and_interview_guide.md) | 简历表述草稿（待定稿）、口头介绍模板、核心背数卡、12 道高频深挖 Q&A 与红线自查表 |

---

## KuaiRec 最终统一测试集结果（`test`, 3,790 users, `joint_posterior`）

在锁定全部模型权重、固定同批 3,790 名测试用户与 `joint_posterior` 展开策略下，统一对比窄搜 `(20, 20, 20)` 与分阶段宽搜 `(64, 48, 40)`（在 `val` 上已由 Exact Branch-and-Bound 验证与精确全库排名误差 `< 4e-6`）：

| 模型 | 窄搜 `bucket_all` (`R@20 / N@20`) | 窄搜 `joint_posterior` (`R@20 / N@20`) | 宽搜 `64,48,40` (`R@20 / N@20`) | 宽搜 `ms/人` | 训练总耗时 (L4) |
|---|---:|---:|---:|---:|---:|
| v1 `glass_full`（历史基线） | 0.1158 / 0.0506 | — | — | — | — |
| `v4_p2_0_tiger_flat`（纯文本 `s2025`） | 0.1098 / 0.0532 | 0.1396 / 0.0672 | 0.1515 / 0.0702 | 2.75 | 1614s |
| `v4_p2_1_glass_flat`（纯文本 `s2025`） | 0.1074 / 0.0539 | 0.1430 / 0.0666 | 0.1528 / 0.0692 | 4.02 | 1874s |
| `v4_p2_3_tiger_item_short`（纯文本 `s2025/2026`） | 0.1042 / 0.0503 | 0.1317–0.1367 / 0.0610–0.0672 | 0.1478–0.1491 / 0.0661–0.0703 | **1.87–1.89** | **778–782s** |
| `v4_p2_4_glass_item_short`（纯文本 `s2025/2026`） | 0.1003–0.1024 | 0.1351–0.1377 / 0.0641–0.0665 | 0.1480–0.1512 / 0.0671–0.0709 | **2.46–2.47** | **991s** |
| `c2_b2_tiger`（v3 CF+文本 B2） | 0.1420 / 0.0686 | 0.1449 / 0.0705 | 0.1544 / **0.0733** | 2.72 | — |
| `d_glass_centered` / `e_seed2026`（v3 B2 `s2025/2026`） | 0.1433–0.1449 | 0.1459–0.1488 / 0.0693–0.0706 | **0.1538–0.1549** / 0.0715–0.0724 | 3.94–3.96 | — |
| 本地强基线 `sasrec`（Full-Catalog CE, L=50） | — | — | **0.1712 / 0.0769** | — | — |

- **三项最稳健发现**：
  1. **联合后验重排（零重训）**：9/9 检查点在窄搜下均获提升（纯文本 `P2-1`：`R@20 0.1074 → 0.1430`，`N@20 0.0539 → 0.0666`，净增 135 名命中用户）。
  2. **分阶段宽搜 `(64, 48, 40)`**：`test` 上 9/9 SID 模型的 `ΔR@20`（`+0.61 ~ +1.61 pp`）与 `ΔN@20`（相对 `+2.5% ~ +8.4%`）配对 Bootstrap 95% CI 全部严格大于 0（Holm 校正后 `p ≤ 0.034`），代价是离线批耗时增加 45%–130%。
  3. **50-item 商品级短历史编码**：双种子稳定将 TIGER / GLASS 的 60 轮训练总耗时降低 **51.6% / 47.1%**、宽搜批耗时降低 **31.8% / 38.5%**、峰值显存降低 **63.0% / 37.7%**（质量表现因种子而异，属效率与质量权衡）。
- **明确边界**：生成式模型在 `test` 整体指标上仍低于全库 Softmax CE 的 `SASRec`（`0.1712 / 0.0769`）；对齐协议后 GLASS 相对 TIGER 的 `test` 净差异配对 CI 跨零。
- 完整实验日志、配对 Bootstrap 95% CI 与诊断图见 [docs/06_experiment_log_and_iterations.md](docs/06_experiment_log_and_iterations.md)、[reports/v3/](reports/v3/) 与 [reports/v4/](reports/v4/)。
- 本地测试基线：**205/205** 单元测试通过（`pytest -q`），`ruff check` 零错误。

---

## 仓库目录结构

```text
glass-repro/
├── README.md
├── .gitignore
├── requirements.txt
├── docs/                                # 分模块讲解、实验日志与交接文档 (00..07)
├── configs/                             # YAML 配置（数据集、模型、v1/v2/v3/v4 消融）
├── src/                                 # 核心源码（data / tokenizer / features / models / inference / eval）
├── scripts/                             # Stage 1~5、瓶颈诊断、v3 终测与 v4 架构/搜索探针脚本
├── reports/                             # v3 与 v4（Phase 0..2 + 最终 10 模型终测）归档报告与诊断图
├── notebooks/                           # Colab 全流程启动器 Notebook (Cell 1..14)
└── tests/                               # 205 项本地 CPU 单元测试
```

> **数据与产物存放原则**：代码与轻量配置走 GitHub；原始数据、特征矩阵、Checkpoint 与日志统一落盘到 Google Drive（`/MyDrive/glass_repro/`）或本地未追踪目录 `artifacts/`。
