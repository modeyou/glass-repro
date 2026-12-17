# 01. 原始数据与 Stage 1 数据处理流水线指南

本文档专门讲清两个核心问题：
1. **原始数据从哪来、长什么样、有哪些字段？**（KuaiRec 与 TAOBAO-MM）
2. **Stage 1 怎么清洗、怎么切分才能做到“零时间穿越 + 零内存爆炸”？**

---

## 1. 数据集一：KuaiRec（Phase 1 主攻数据集）

### 1.1 来源与下载方式
- **出处**：中国科学技术大学 × 快手联合发布的真实短视频推荐数据集（CIKM 2022），官方仓库 [`chongminggao/KuaiRec`](https://github.com/chongminggao/KuaiRec)，托管于 Zenodo。
- **体积**：主包 `KuaiRec.zip` 约 **432 MB**（解压后约 1.5 GB），非常适合直接下载到 Google Drive。
- **Colab 直接下载命令**：
  ```bash
  mkdir -p /content/drive/MyDrive/glass_repro/raw/kuairec
  cd /content/drive/MyDrive/glass_repro/raw/kuairec

  # 1. 主包（含 big_matrix.csv, small_matrix.csv, item_categories.csv 等）
  wget https://zenodo.org/records/18164998/files/KuaiRec.zip
  unzip -q KuaiRec.zip

  # 2. 视频文本与类目表（用于提取中文文本语义向量！）
  wget https://zenodo.org/records/18164998/files/kuairec_caption_category.csv
  ```

### 1.2 原始文件与字段详解

KuaiRec 解压后有很多文件，但我们复现 GLASS **只需要核心 3 张 CSV 表**：

#### (1) `big_matrix.csv` — 用户交互流水表（约 12,530,806 行，7,176 用户，10,728 视频）
> 注意：我们用 **`big_matrix.csv`**（10,728 视频，正好对齐论文 Table 1 `# Items = 10,728`），**不用** `small_matrix.csv`（那只有 3,327 个视频）。

| 字段名 | 类型 | 含义 | 本项目用法 |
| :--- | :--- | :--- | :--- |
| `user_id` | int | 用户编号 (`0 ~ 7175`) | 按用户聚合历史序列 |
| `video_id` | int | 视频编号 (`0 ~ 10727`) | 物品原子 ID |
| `play_duration` | int | 实际观看时长（毫秒） | 参考 |
| `video_duration` | int | 视频总时长（毫秒） | 参考 |
| `time` / `timestamp` | str / float | 交互发生时间（Unix 秒级时间戳） | **严格按时间升序排序！** |
| `watch_ratio` | float | 完播率 `play_duration / video_duration` | **正样本过滤条件：`watch_ratio > 1.0`**（论文 5.1.1 节） |

**原始行样例**：
```csv
user_id,video_id,play_duration,video_duration,time,date,timestamp,watch_ratio
42,101,15200,12000,2020-07-07 14:20:01,20200707,1594102801.0,1.2667
42,305,3000,15000,2020-07-07 14:20:50,20200707,1594102850.0,0.2000
```

#### (2) `kuairec_caption_category.csv` — 视频文本与多级类目表（10,728 行）
| 字段名 | 类型 | 含义 | 样例 |
| :--- | :--- | :--- | :--- |
| `video_id` | int | 视频 ID | `777` |
| `manual_cover_text` | str | 封面文字 | `蓝猫踩奶太治愈了` |
| `caption` | str | 视频标题/文案 | `英短蓝猫晚上疯狂踩奶` |
| `topic_tag` | str | 话题标签 | `[萌宠, 猫咪]` |
| `first_level_category_name` | str | 一级类目名 | `宠物` |
| `second_level_category_name` | str | 二级类目名 | `猫咪` |
| `third_level_category_name` | str | 三级类目名 | `英短` |

> **工程坑提醒**：`kuairec_caption_category.csv` 含有超长中文文案与非常规引号，Pandas 默认 C 引擎有时会报 `ParserError`，代码里需支持自动回退 `engine="python", on_bad_lines="skip"` 并按 `video_id` 去重。

#### (3) `item_categories.csv` — 视频多标签 ID 表（10,728 行）
| 字段名 | 类型 | 含义 | 样例 |
| :--- | :--- | :--- | :--- |
| `video_id` | int | 视频 ID | `777` |
| `feat` | str(list) | 视频所属标签 ID 列表（共 31 类） | `[8, 15]` |

---

### 1.3 论文 Table 1 统计复盘与无穿越切分协议

论文 Section 5.1.1（Table 1）给出的 KuaiRec 预处理后统计如下：

| 统计项 | 论文数值 | 规律拆解 |
| :--- | :--- | :--- |
| `# Users` | `3,790` | 从 7,176 用户过滤完播序列过短的用户得到 |
| `# Items` | `10,728` | 全量 `big_matrix.csv` 视频库 |
| `# Training samples` | `30,320` | **`3,790 × 8`**（平均每用户 8 条训练目标！） |
| `# Validation samples` | `3,790` | **`3,790 × 1`**（每用户 1 条验证目标） |
| `# Test samples` | `3,790` | **`3,790 × 1`**（每用户 1 条测试目标） |
| `Avg historical seq len` | `884` | 典型超长行为序列 |

#### 我们的严格无穿越切分规则（`src/data/kuairec.py`）
1. **筛选正样本**：读取 `big_matrix.csv`，仅保留 `watch_ratio > 1.0`（且 `timestamp` 非空）的交互记录。
2. **时序排序与去重**：按 `(user_id, timestamp)` 升序排序；去除相邻重复刷到的同一视频（可配置开关 `dedup_consecutive: false/true`）。
3. **过滤序列过短用户**：按最小序列长度阈值 `min_user_seq_len`（默认试探对齐 Table 1，例如保留序列长度 `>= 60` 且有足够长期历史的用户；脚本会打印不同阈值下的用户数与平均长度，让我们精准对齐 `~3,790` 用户与 `~884` 平均长度）。
4. **每人构造 `8 : 1 : 1` 时序目标点（严格按时间下标 `target_pos` 截断）**：
   对于某用户长度 $N$ 的正样本序列 $[v_0, v_1, \dots, v_{N-1}]$：
   - **Test 样本（1 条）**：`target_pos = N - 1`（目标 $v_{N-1}$，历史 $v_0 \dots v_{N-2}$）
   - **Valid 样本（1 条）**：`target_pos = N - 2`（目标 $v_{N-2}$，历史 $v_0 \dots v_{N-3}$）
   - **Train 样本（8 条）**：默认取 `target_pos ∈ {N-10, N-9, ..., N-3}`（即验证点之前的最近 8 个交互点；同时在 YAML 中支持 `stride` 步长采样配置）。
   - 对**任意**一条样本 `(user_id, target_pos)`，严格规定：
     - **短期历史** = `seq[max(0, target_pos - 50) : target_pos]`（最多最近 50 条）
     - **长期历史** = `seq[0 : max(0, target_pos - 50)]`（更早的全部）
     - **铁律**：任何特征（SID-Tier、SHS 检索桶）都**严禁**接触下标 `>= target_pos` 的任何交互！

> **对比 `cst20/GLASS` 源码修复了什么？**
> 原作者 `prepare_glass.py` 把 train 和 test 分片合并建全局用户字典，导致同一用户的未来交互倒灌进早期样本；我们按 `(user_id, target_pos)` 物理隔离，100% 消除时间穿越。

---

## 2. 数据集二：TAOBAO-MM（Phase 2 扩展数据集）

### 2.1 来源与按需下载方式
- **出处**：淘宝多模态推荐数据集，托管于 Hugging Face [`TaoBao-MM/Taobao-MM`](https://huggingface.co/datasets/TaoBao-MM/Taobao-MM)（全仓约 139 GB，含图片原图等大文件）。
- **省空间策略**：我们**不需要下载 139 GB 全量**！只需按需拉取 `cst20/GLASS/data/process_TAOBAO.py` 实际用到的核心 Parquet 文件：
  - `train_samples.parquet`、`test_samples.parquet`
  - `train_user_features.parquet`、`test_user_features.parquet`
  - `scl_embedding_int8_p90.parquet`（官方预提好的监督对比学习多模态商品向量）
  - （可选）`item_features.parquet`

### 2.2 原始字段与处理逻辑（对齐论文 5.1.1 节）
| 文件 | 关键列 | 含义 | 处理规则 |
| :--- | :--- | :--- | :--- |
| `train/test_samples.parquet` | `label_0`, `129_1`, `205` | `label_0==0` 为点击；`129_1` 为用户 ID；`205` 为目标商品 ID | 过滤 `label_0 == 0`；训练集商品频次 `>= 5`；取 Train/Test 交集商品后随机采样 10,000 个目标商品（`seed=42`） |
| `train/test_user_features.parquet` | `129_1`, `150_2_180` | `150_2_180` 为该用户的历史点击商品 ID 序列（平均长度 ~987） | 按有效用户对齐；收集“目标商品 ∪ 历史序列商品”组成完整物品池 |
| `scl_embedding_int8_p90.parquet` | `205`, `205_c` | `205_c` 为 int8 量化多模态向量 | 按 `item_id` 排序，除以 `127.0` 反量化为 `float32` 再做 L2 归一化 |

> **关键防穿越修正**：在 TAOBAO-MM 中，每条 sample 对应其自身行上的 `150_2_180` 历史序列快照。我们**绝不**像作者 `prepare_glass.py` 那样把 train 和 test 的所有行拼成一个全局用户字典再重复追加，而是严格以**当前样本自身的历史序列**划分 `short = seq[-50:]` 与 `long = seq[:-50]`！

---

## 3. Stage 1 统一落盘格式（供下游 Stage 2~5 消费）

无论原始数据是 KuaiRec 还是 TAOBAO-MM，Stage 1 结束后都在 `<artifact_dir>/stage1/` 产出**完全统一、零冗余**的文件契约：

```text
<artifact_dir>/stage1/
├── item_meta.parquet          # 列: [item_idx (0..M-1 连续整数), raw_item_id, item_text (KuaiRec)]
├── user_sequences.npz         # 压缩 CSR 格式: offsets (U+1,), items (TotalEvents,) — 每个用户只存一条完整序！
├── train_samples.parquet      # 列: [sample_id, user_idx, target_pos, target_item_idx]
├── val_samples.parquet        # 列: [sample_id, user_idx, target_pos, target_item_idx]
├── test_samples.parquet       # 列: [sample_id, user_idx, target_pos, target_item_idx]
└── stats.json                 # 统计摘要：#Users, #Items, #Train/Val/Test, avg_seq_len, min/max_len
```

> **为什么用 CSR 格式 `user_sequences.npz` 存序列？**
> 相比在每一行 Parquet 里重复存 800 个整数，CSR 格式用两个一维 NumPy `int32` 数组（`offsets` + `items`）存完 3,790 个用户的全部序列只需要 **~12 MB**，加载耗时 **< 0.05 秒**，且通过 `items[offsets[u] : offsets[u] + target_pos]` 即可 $O(1)$ 零拷贝切片拿到该样本的严格历史！

---

## 4. Stage 1 验收标准（给 Codex 的测试契约）

1. `item_idx` 为连续 `0 .. num_items - 1`，且与 `item_meta.parquet` 行号严格一一对应。
2. `test_data_leakage.py` 全通过：
   - 对每个用户，验证 `train_pos < val_pos < test_pos` 严格单调递增；
   - 任意样本提取出的 `short_history` 与 `long_history` 均满足 `idx < target_pos`，且 `short_history` 与 `long_history` 无重叠、`len(short_history) <= 50`。
3. KuaiRec 的 `stats.json` 与论文 Table 1 数量级一致（`~3,790` 用户、`10,728` 物品、`8:1:1` 样本比例、平均历史长度 `~800+`）。
