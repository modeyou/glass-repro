# 07 · 新对话交接文档（Session Handoff）

本文档用于在新开 Antigravity 对话时快速恢复全部项目上下文、资产路径、实验状态、用户偏好与下一步行动清单。

---

## 1. 项目概览与核心路径

- **目标**：高质量复现 **GLASS**（*Coarse-to-Fine Long-term Interest Modeling for Generative Recommendation*, ACM RecSys 2026），用于**推荐算法实习简历**与面试深度探讨。
- **本地代码仓库**：`C:\Users\tuqia\Desktop\glass-repro`（放在桌面以避开 WPS 云盘锁冲突）
- **GitHub 远端**：`https://github.com/modeyou/glass-repro.git`（分支 `main`）
- **论文原文 PDF**：`c:\Users\tuqia\WPS Cloud\WPSDrive\1601767603\WPS企业云盘\北京师范大学\我的企业文档\work\glass\Coarse-to-Fine Long-term Interest Modeling for Generative.pdf`
- **本地虚拟环境与验证命令**：
  ```powershell
  cd C:\Users\tuqia\Desktop\glass-repro
  .\.venv\Scripts\python.exe -m pytest -v tests/
  uvx ruff check src scripts tests
  ```
- **当前最新代码状态**：
  - `main` 分支包含 v1、v2 Phase 1（`d48ec6f`）和 **v3 Stages A–E**（`13059f2`）完整实现，**128/128 单元测试通过**，`ruff` 零错误。
  - 用户已将 `13059f2` 推送至 GitHub，并在 **Google Colab L4 GPU** 上启动了 `notebooks/run_colab.ipynb` 的 **Cell 1 → Cell 2 → Cell 10**（预计耗时 ~90–115 分钟）。

---

## 2. Google Drive 资产映射（`gdrive` CLI）

用户已连接 Google Drive 插件（账号：`shuixin43@gmail.com`）。**注意**：共享 OAuth 项目偶尔触发 `403 rateLimitExceeded`，调用 `gdrive` 时请**串行执行并在请求间加 400–600ms 间隔**，避免并发刷接口。

| 目录名 | Drive Folder ID | 内容说明 | 修改原则 |
|---|---|---|---|
| `glass_repro`（根目录） | `1mHX7VnKhZZXjJ4v0IMNNikVqbldaY8kj` | 顶层根目录 | 只读优先 |
| `raw` | `11P_qCXD68M4IyuDGQeVqLEHYt_NEz9U4` | KuaiRec 原始数据 | **严禁改动** |
| `artifacts` | `1eE5-_nS1qaQ4Fad3pEubkzieRrJE17Vn` | v1 Stage 1–3 产物（3790用户对齐版） | **严禁改动** |
| `runs` | `1k-XLRJMHSsbqQbG93b02sGh35S_MnmV1` | v1 全部 10 组模型权重与日志（含 `sasrec`, `hstu`, `glass_full` 等） | **严禁改动** |
| `reports` | `1VuI1Ldal-rPmFdmUtcNeaYJyKa7VCRRi` | v1 `summary.csv/md` 与诊断图表 | **严禁改动** |
| `logs` | `1PvYggcW7j5Jv-Eil-fAqN6wIPPqhQ9o-` | v1 / v2 / v3 全部 Colab 实时运行日志 | 只读检查 |
| `runs_v2` | `1CiTqWfH9WpgxlxzDZ17YINSo_G8wxj4g` | v2 Phase 1 全部 7 组因果消融结果 + `v1_bottleneck_report.json` + `summary.csv` | **严禁改动** |
| `artifacts_v3` | *Cell 10 运行时自动创建在 `glass_repro/` 下* | v3 `b1_centered_text` 与 `b2_cf_text` 独立产物 | v3 专属 |
| `runs_v3` | *Cell 10 运行时自动创建在 `glass_repro/` 下* | v3 Stage A–E 全部结果、报告与诊断图 | v3 专属 |

---

## 3. Colab Notebook Cell 结构（`notebooks/run_colab.ipynb`）

| Cell | 职责 |
|---|---|
| Cell 1 | 挂载 Google Drive，配置 `DRIVE_ROOT`、`CACHE`、`FORCE_RERUN=False` |
| Cell 2 | `git clone / pull` 仓库，锁定 Colab 预装 CUDA `torch` 版本安装轻量依赖，定义 `run()`（带 Drive 实时日志） |
| Cell 3–8 | v1 全流程（Stage 1 准备、Stage 2–3、TIGER/GLASS 训练、Baselines、诊断汇总），均已跑完归档 |
| Cell 9 | v2 Phase 1（离线瓶颈诊断 `08_diagnose_v1_bottlenecks.py` + `centered_fixed` Tier + 7 组因果消融），已跑完归档 |
| **Cell 10** | **v3 Stages A–E（当前正在运行）**：Stage A 展开重排 → Stage B 零穿越 CF+文本融合 RQ-VAE → Stage C `B1/B2` TIGER 配对消融 → Stage D 胜出 Tokenizer 跑 GLASS → Stage E `seed=2026` 复核 + 统一 `test` 集 7 模型终测 + 配对 Bootstrap 95% CI + 三张诊断图 |

---

## 4. 关键历史数据速查（详见 `docs/06_experiment_log_and_iterations.md`）

- **KuaiRec Stage 1**：`3,790` 用户、`10,728` 商品、`30,320` 训练（末尾 8 滑窗 `T-10..T-3`）、`3,790` 验证（`T-2`）、`3,790` 测试（`T-1`），平均历史 `892.98`（扣目标 `883.98 ≈ 884`）。
- **v1 ID 基线（全库 Softmax CE）**：
  - `sasrec` (L=50)：`item_R@10=0.1203`, `item_R@20=0.1712`, `item_N@20=0.0769`
  - `hstu` (L=200)：`item_R@10=0.1063`, `item_R@20=0.1538`, `item_N@20=0.0680`
- **v2 关键结果（冻结 64×128×128 纯文本 BGE SID）**：
  - `v2_tiger_raw`（无缩放/全词表CE）：`item_R@20=0.1095`, `item_N@20=0.0510`
  - `v2_tiger_both`（`scale_logits + layer_wise_ce`）：`item_R@20=0.1150`, `item_N@20=0.0551`, `P_1=0.0409`, `P_2|1=0.4774`
  - `v2_glass_shs_only`（空桶门控修复）：`item_R@20=0.1119`, `item_N@20=0.0566`, `sid_N@20=0.0692`, `P_2|1=0.5517`
  - `v2_glass_full_centered_tier`（去均值 SID-Tier）：`item_R@5=0.0610`, `item_R@10=0.0850`, `item_R@20=0.1174`, `item_N@5=0.0438`, `item_N@20=0.0596`；**SID 口径** `sid_R@20=0.1409`, `sid_N@20=0.0686`, `P_1=0.0420`, `P_2|1=0.5849`（89 人命中在 SID→Item 展开阶段流失）。
- **已验证并解决的根因**：
  1. Tied `lm_head` 缺少 `1/√d_model` 缩放与全词表 CE 导致初始 CE=67–70；
  2. 空检索桶未屏蔽 `final_gate` 衰减短序列注意力 66.5%；
  3. 中文 BGE 余弦全 > 0.48 导致固定分桶 SID-Tier 100% 落第 4 桶（`effective_rank=0.0`）；
  4. 逐桶全展开造成 89 人 SID 命中被挤出 Top-20（v3 Stage A 解决）；
  5. 纯文本 SID 缺协同信号、`c0_R@1` 投影上限 4.62%、碰撞率 10.99%（v3 Stage B–D 验证）。

---

## 5. 用户偏好与协作约束（新对话请严格遵守）

1. **沟通风格**：用户明确要求**直接用标准技术语言表达，不要打比喻**；回复简洁、有量化数据支撑。
2. **Codex 协作规则（`codex-castor`）**：
   - 派发 Codex 时**必须使用 `model: "gpt-6.3-astra"`**（用户明确指定），`toolSummary` 以 `[gpt-6.3-astra·<effort>]` 开头。
   - 严格遵守零轮询原则；Codex 完成后必须**独立审查 diff 并亲自重跑 `pytest` 与 `ruff`** 再提交。
3. **数据与实验纪律**：
   - 绝不覆盖或修改 Drive 上已有的 `artifacts/`、`runs/`、`runs_v2/`。
   - 任何特征/协同向量必须保证严格前缀零泄漏（`pos < target_pos` / `pos < min(train.target_pos)`）。
   - 修改 Notebook 后若要用户去 Colab 跑，务必提醒用户**重新从 GitHub 打开最新 `run_colab.ipynb`**（浏览器旧标签页不会随 `git pull` 自动刷新 Cell）。

---

## 6. 新对话第一步待办清单（等用户告知 Cell 10 跑完）

1. **从 Drive 拉取 `runs_v3/` 全部核心报告**：
   - 先 `gdrive readonly ls 1mHX7VnKhZZXjJ4v0IMNNikVqbldaY8kj --json` 拿到 `runs_v3` 的 folder ID。
   - 依次（带间隔）下载并检查：
     - `runs_v3/stageA/stageA_expansion_report.json` & `stageA_expansion_summary.md`
     - `runs_v3/stageB_b1_centered_text.json` & `runs_v3/stageB_b2_cf_text.json`
     - `runs_v3/final/v3_final_report.json`、`v3_final_summary.csv`、`v3_final_summary.md`
     - `runs_v3/final/diagnostics_d_glass_centered/` 下的 `diagnostics.json` 与三张 PNG 图（CRP、Gate-vs-Length、展开损失）。
2. **深度复盘 v3 因果结果**：
   - 拆解 Stage A 展开重排实际回收了多少人（89 人中挽回多少、`beam=20 vs 40`）；
   - 拆解 Stage B+C 中严格前缀 CF 融合（`B2` vs `B1`）对碰撞率、`SASRec` 投影上限及 `TIGER` 指标的净收益；
   - 拆解 Stage D+E 中 `GLASS` 相对 `TIGER`、`v2_glass_full_centered_tier` 及 `SASRec` 的配对 Bootstrap 95% CI 与 `seed=2026` 复核稳定性；
   - 检查 `diagnostics_d_glass_centered` 中的 CRP 退化缓解和 Gate 随检索长度上升曲线（对齐论文 Figure 4 & Section 5.5）。
3. **沉淀归档与简历转化**：
   - 将 v3 最终数据回填到 `docs/06_experiment_log_and_iterations.md` 并更新仓库 `README.md`；
   - 如有需要，根据结果决定是否进入下一阶段（例如 `TAOBAO-MM` 扩展，或直接输出**推荐算法实习简历 Bullet Points + 高频面试深挖 Q&A 清单**）。

---

## 7. 开新对话时可直接复制的开场白

> 请先阅读 `C:\Users\tuqia\Desktop\glass-repro\docs\07_session_handoff.md` 和 `C:\Users\tuqia\Desktop\glass-repro\docs\06_experiment_log_and_iterations.md` 恢复上下文。我的 Colab Cell 10（v3 Stages A–E）已经跑完了，请你通过 `gdrive` 从 Google Drive 拉取 `runs_v3/` 的结果、报告和诊断图，帮我做完整复盘并更新实验日志。
