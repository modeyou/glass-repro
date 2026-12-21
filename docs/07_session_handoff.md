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
- **当前最新代码与实验状态（KuaiRec 已正式收尾）**：
  - `main` 分支包含 v1、v2、v3 及 **v4（Phase 0 → Phase 1 → Phase 2 → `seed=2026` 复核 + 锁定 10 模型统一 `test` 终测）** 完整实现，**205/205 单元测试通过**，`ruff` 零错误。
  - **Colab Cell 1–14 全部跑完并归档**：全部核心报告已同步至 `reports/v3/`、`reports/v4/{phase0_probe,phase1,phase2,phase2_s2026_val_probe,final_test}/`，并完整回填至 `docs/06_experiment_log_and_iterations.md` 与 `README.md`。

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
| `artifacts_v3` | `1_71VdNx-sw8AJrhy5ZdI0--uK-1RdyYa` | v3 `b1_centered_text` 与 `b2_cf_text` 独立产物 | **严禁改动** |
| `runs_v3` | `1-H01m2Ss3RxSvA7eaN8RIVcjO0KxbBmE` | v3 Stage A–E 全部结果、报告与诊断图 | **严禁改动** |
| `runs_v4` | `1b5jKiuTd6ls8vWQiS0cgdYQ3Y-1wNXDN` | v4 Phase 0–2、`phase2_s2026` 与 `final_test` 全部检查点与报告 | **严禁改动** |

---

## 3. Colab Notebook Cell 结构（`notebooks/run_colab.ipynb`）

| Cell | 职责 |
|---|---|
| Cell 1 | 挂载 Google Drive，配置 `DRIVE_ROOT`、`CACHE`、`FORCE_RERUN=False` |
| Cell 2 | `git clone / pull` 仓库，锁定 Colab 预装 CUDA `torch` 版本安装轻量依赖，定义 `run()`（带 Drive 实时日志） |
| Cell 3–8 | v1 全流程（Stage 1 准备、Stage 2–3、TIGER/GLASS 训练、Baselines、诊断汇总），均已跑完归档 |
| Cell 9 | v2 Phase 1（离线瓶颈诊断 `08_diagnose_v1_bottlenecks.py` + `centered_fixed` Tier + 7 组因果消融），已跑完归档 |
| Cell 10 | v3 Stages A–E（已跑完归档）：Stage A 展开重排 → Stage B 零穿越 CF+文本融合 RQ-VAE → Stage C `B1/B2` TIGER → Stage D/E `B2 + GLASS` 与终测 |
| Cell 11 | v4 Phase 0（已跑完归档）：零重训搜索宽度扫描、Exact BnB 精确全库排名与 Trie/SHS/SID-Tier 反事实探针（仅 `val`） |
| Cell 12 | v4 Phase 1（已跑完归档）：纯文本码本商品级 SHS 与整桶 Dropout 消融（仅 `val`） |
| Cell 13 | v4 Phase 2（已跑完归档）：对齐初始化 + 60 轮双宽度验证 6 组消融（`P2-0 ~ P2-5`，含 Exact BnB 校验，仅 `val`） |
| **Cell 14** | **v4 收尾（已跑完归档）**：`seed=2026` 复核 `P2-3 / P2-4`（仅 `val`）+ 锁定 10 模型统一 `test` 终测（`(20,20,20)` & `(64,48,40)` + 17 组配对 Bootstrap 95% CI） |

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
- **v3 关键结果（`test`, 3,790 users, `beam=20`, `joint_posterior`）**：
  - Stage A（零重训重排）：`v2_glass_full_centered_tier` 挽回 84/89 流失命中（`0.1174/0.0596 → 0.1396/0.0685`）；`val` 探针显示 `beam=40 + joint_posterior` 可进一步升至 `0.1641/0.0752`。
  - Stage B（严格前缀 50% SVD-CF + 50% 文本）：碰撞率 `12.03% → 3.67%`，最大桶 `78 → 15`，`SASRec` `c0_R@1` 投影 `4.96% → 8.71%`（+75.5%）；副作用为 `SN=0` 下 SHS `eval_empty_rate` 从 `2.11%` 升至 `11.01%`。
  - Stage C（Tokenizer 消融）：`c2_b2_tiger (0.1446/0.0704)` 显著优于 `c1_b1_tiger (0.1393/0.0639)`（`ΔN@20=+0.0065, p=0.007`; `ΔN@5=+0.0079, p=0.002`）。
  - Stage D–E（`B2 + GLASS` 与终测）：`d_glass_centered (seed=2025, 0.1456/0.0692)` 与 `e_seed2026 (seed=2026, 0.1493/0.0707)` 两颗 seed 均值 `0.1475/0.0700`；`e_seed2026` 较 v1 `glass_full` 提升 `item_N@5 +63.3% / item_R@20 +28.9% / item_N@20 +39.8%`；Top-5 统计上追平全库 `SASRec`（`p=0.534 / 0.497`）；Gate 曲线与长度呈正相关（`len=0` 精确为 `0.0`，`len=30` 达 `0.585`，`r=0.380`），CRP 单调改善（`8.23 → 7.50 → 6.69`）。
- **已验证并解决的根因**：
  1. Tied `lm_head` 缺少 `1/√d_model` 缩放与全词表 CE 导致初始 CE=67–70；
  2. 空检索桶未屏蔽 `final_gate` 衰减短序列注意力 66.5%；
  3. 中文 BGE 余弦全 > 0.48 导致固定分桶 SID-Tier 100% 落第 4 桶（`effective_rank=0.0`）；
  4. 逐桶全展开造成 89 人 SID 命中被挤出 Top-20（v3 Stage A `joint_posterior` 挽回 94.4%）；
  5. 纯文本 SID 缺协同信号、碰撞率 10.99%（v3 Stage B–C 严格前缀 CF 融合将碰撞压至 3.67%，显著抬升 TIGER 排序指标），同时暴露出 `B2 + SN=0` 下 SHS 空桶率升至 11.0% 限制了 GLASS 相对 TIGER 的边际增益。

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

## 6. 当前状态（KuaiRec 已正式收尾）

- KuaiRec 全部实验（v1 → v2 → v3 → v4 Phase 0–2 → `seed=2026` 复核 → 锁定 10 模型统一 `test` 终测）均已完成并归档至 `reports/v3/`、`reports/v4/` 与 `docs/06_experiment_log_and_iterations.md`。
- 不再对 KuaiRec 追加训练、调参或重复终测。后续如需扩展，仅建议在全新第二数据集（如 `TAOBAO-MM`）上验证泛化。

---

## 7. 开新对话时可直接复制的开场白

> 请先阅读 `C:\Users\tuqia\Desktop\glass-repro\docs\07_session_handoff.md` 和 `C:\Users\tuqia\Desktop\glass-repro\docs\06_experiment_log_and_iterations.md` 恢复上下文。KuaiRec 全部实验（至 v4 Cell 14 锁定 10 模型统一 `test` 终测）已完成归档，我接下来想讨论简历表述、面试深挖或第二数据集扩展。
