# 焊接 X 光底片分割与去重项目

本项目包含两个核心算法子项目与一套 Flask 在线查重服务，所有参数统一由 `config.yaml` 管理：
- `seg/`：焊缝边缘（`weld_edge`）语义分割（二值 mask：`0=背景, 1=焊接边缘`）
- `dedup/`：重复/复拍焊缝底片检出（基于 `seg` 焊缝条带提取 + 自监督对比编码器 `WeldEmbedder` + `CSLS`）
- `service/`：基于 Flask + SQLite + 后台定时任务的底片库管理与批量查重 HTTP 服务

---

## 1. 目录结构

```text
.
├── config.yaml                # 推理与服务统一配置（路径、seg/dedup 推理参数、在线阈值、Flask 参数）
├── requirements.txt           # Python 依赖清单（核心推理、Flask 服务、Notebook 测试）
├── testapi.ipynb              # Flask 全部 5 个接口的端到端测试（12 张 external 底片，带实跑输出）
├── DATASETS/
│   ├── data/                  # 原始带标注底片（Ding / small / normal）
│   ├── data_clean/            # 清洗后的 1:1 整图分割数据集（1,089 对，全部 H < W）
│   │   ├── images/            # 平铺 RGB PNG（Ding_0..342, small_0..372, normal_0..372）
│   │   ├── masks/             # 平铺 uint8 PNG（0=background, 1=weld_edge）
│   │   ├── split.csv          # 原路径、处理后路径、宽高、split（0=train, 1=val）
│   │   └── label_map.json     # 像素映射与统计摘要
│   ├── data_duplicate/        # 去重评测底片（360 张 .jpg，177 组，191 对 GT）
│   ├── external/              # 外部验证集（西安石油大学 12 张底片，6 对重片，含 16-bit TIF）
│   └── scripts/
│       └── prepare_dataset.py # 原始 data -> data_clean 清洗脚本
├── seg/                       # 任务一：焊缝边缘分割
│   ├── data/                  # X 光 3 通道增强、保宽比缩放、随机裁剪与增广
│   ├── model/                 # ConvNeXt-Small FPN + stride=2 skip + 水平滑窗推理
│   ├── optimization/          # BCE+SoftDice loss、AdamW、cosine decay、EMA
│   ├── outputs/               # best.pt、eval_metrics.json
│   ├── train.py
│   └── eval.py
├── dedup/                     # 任务二：焊缝底片去重（纯视觉模型，无 MD5 分支）
│   ├── data/                  # data_duplicate 加载与 data_clean 自监督对比正样本构造
│   ├── model/                 # WeldEmbedder（ConvNeXt-Small + GeM + 水平序列头）
│   ├── optimization/          # Symmetric InfoNCE loss、对级 Precision/Recall/F1 计算
│   ├── outputs/               # best_embedder.pt、baseline.pt（26.6 MB）、eval_metrics.json
│   ├── train.py
│   ├── eval.py
│   ├── build_baseline.py      # 从 1,089 张干净分割图生成背景基准库 baseline.pt
│   ├── eval_pair.ipynb        # 批量/双图查重示例（上三角 sim / CSLS 矩阵，带输出）
│   └── onebyone.ipynb         # 在线逐张上传成组查重示例（配合 baseline.pt，带输出）
├── service/                   # Flask 查重服务（默认监听 0.0.0.0:8027）
│   ├── app.py                 # Flask 路由与后台定时任务线程
│   ├── engine.py              # 启动全模型预热、分割/提特征(.npz)、批量 CSLS 查重、3 点 SIFT 匹配
│   └── db.py                  # 底片库目录与 SQLite（retrieval.db）读写操作
└── ai_cache/                  # 过程日志、抽样可视化图与临时缓存
```

---

## 2. 环境依赖与统一配置

### 2.1 环境安装

已验证运行环境：Linux、Python `3.13`、PyTorch `2.11.0 (CUDA)`、`timm 0.9.2`、`opencv-python 4.13`、`Flask 3.1`。

```bash
# 1. 如需 GPU 加速，建议先按本机 CUDA 驱动安装对应版本的 torch / torchvision
# 2. 安装项目依赖
pip install -r requirements.txt
```

> - 下载 `timm` 预训练权重时若无法直连 HuggingFace，可设置 `HF_ENDPOINT=https://hf-mirror.com`；本地已有缓存后可设置 `HF_HUB_OFFLINE=1` 离线加载（推理阶段加载本地 `.pt` 权重时 `pretrained=False`，不触发联网下载）。

### 2.2 统一推理配置（`config.yaml`）

根目录 `config.yaml` 只维护**推理与服务部署**用到的参数（训练超参留在各 `train.py` 命令行参数中）。所有脚本（`seg/*.py`、`dedup/*.py`、`service/app.py`）与 Notebook 均默认读取该文件；相对路径均相对于 `config.yaml` 所在项目根目录解析。

**参数优先级**：`命令行显式传参` > `config.yaml` > `脚本内置默认值`（各脚本均支持 `--config <path>` 指定其他配置文件）。

| 分组 | 配置项 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| **`paths`** | `dup_data_dir` | `DATASETS/data_duplicate` | 内部去重评测底片目录 |
| | `external_dir` | `DATASETS/external` | 外部验证底片目录（含 16-bit TIF） |
| | `external_label_file` | `DATASETS/external/相同.txt` | 外部验证集 GT 重片对文件 |
| | `strip_cache_dir` | `ai_cache/dup_strips` | `dedup/eval.py` 裁切焊缝条带的磁盘缓存目录 |
| **`seg`** | `ckpt_path` | `seg/outputs/best.pt` | 焊缝分割模型权重路径 |
| | `backbone` | `convnext_small.fb_in22k_ft_in1k_384` | 分割模型 `timm` backbone 名称 |
| | `target_h` / `crop_w` | `512` / `1280` | 滑窗推理高度与窗口宽度（步长默认 `crop_w // 2`） |
| | `tta` | `true` | 是否开启 3 路 TTA（原图/水平翻转/垂直翻转） |
| | `threshold` | `0.50` | 分割评测输出二值 mask 的概率阈值 |
| **`dedup`** | `embedder_ckpt` | `dedup/outputs/best_embedder.pt` | 去重编码器 `WeldEmbedder` 权重路径 |
| | `baseline_pt` | `dedup/outputs/baseline.pt` | 在线逐张查重用的 1,089 张背景基准库特征文件 |
| | `backbone` | `convnext_small.fb_in22k_ft_in1k_384` | 编码器 `timm` backbone 名称 |
| | `seg_threshold` / `strip_pad_px` | `0.45` / `15` | 裁焊缝条带时的分割阈值与上下外扩像素 |
| | `out_h` / `out_w` / `seq_len` | `160` / `1024` / `48` | 焊缝条带编码尺寸与水平局部序列长度 |
| | `w_global` | `0.35` | 原始相似度中全局特征权重（序列权重 `1 - w_global = 0.65`） |
| | `min_overlap` | `0.30` | 水平局部序列滑移匹配的最小重叠比例 |
| | `csls_k` | `10` | `CSLS` 计算局部平均基准 $r_k$ 的近邻个数 |
| | `csls_thresh` / `min_sim` | `0.15` / `0.43` | 批量查重有效边阈值（同时满足 `CSLS >= 0.15` 且 `sim >= 0.43`） |
| | `clustering` | `complete_linkage` | 批量成组策略：`complete_linkage`（全链聚类，支持同组 `>= 2` 张重片）或 `mutual_top1` |
| **`dedup.online`** | `linkage` | `min` | 逐张查重成组匹配策略：`min`（全链，防滚雪球）或 `mean` |
| | `csls_thresh` | `0.30` | 配合 `baseline.pt` 在线逐张查重时的 `CSLS` 判重阈值 |
| | `include_gallery_in_rk` | `true` | 计算 $r_k$ 时是否纳入当前已入库底片特征 |
| **`service`** | `host` / `port` | `0.0.0.0` / `8027` | Flask 服务监听地址与端口 |
| | `db_root` | `service/dbs` | 各底片库文件夹与 SQLite（`retrieval.db`）的根目录 |
| | `poll_interval_sec` | `2.0` | 后台定时任务扫描未查重底片的间隔（秒） |
| | `batch_limit` | `100` | 单轮后台任务最多处理的未查重底片数 |
| | `keypoint_max_w` | `1600` | SIFT 3 点关键点提取时的缩放最大宽度（坐标自动映射回原图） |

---

## 3. 数据准备（`DATASETS/`）

清洗后的数据已就绪，无需重复运行；如需从 `DATASETS/data/` 重新生成 `DATASETS/data_clean/`：

```bash
python3 DATASETS/scripts/prepare_dataset.py
```

清洗规则摘要：
- 按文件 MD5 去重（移除 21 张重复图），恢复 `normal` 中 1 个错行 TSV，跳过 156 张无 `焊接边缘` 标注底片。
- 原始标注为左下角原点（Y 轴向上），脚本已转为图像坐标系 `y_img = H - y_ann`。
- 所有竖图（`H >= W`）原地逆时针旋转 90°，保证全集满足 `H < W`。
- 按 `(subset, is_qualified)` 80% / 20% 分层切分（`seed=42`），最终有效样本 **`1,089` 对**（`train=872` / `val=217`）。

---

## 4. 任务一：焊缝边缘分割（`seg/`）

### 核心设计
- **输入预处理**：原图灰度转为 3 通道 `[H, W, 3]`：`Ch0 = [1%, 99%]` 分位拉伸，`Ch1 = CLAHE(2.0, 8×8)`，`Ch2 = CLAHE(4.0, 16×16)`，再做 ImageNet 标准化。
- **尺寸与滑窗**：
  - 训练：保宽高比缩放到 `H = 512`，随机尺度抖动 `0.85~1.15` 后裁剪/右侧补 0 为 `[B, 3, 512, 1280]`（80% 偏向前景区域），叠加水平/垂直翻转、亮度/对比度/gamma、Gaussian blur/noise。
  - 验证/推理：保宽高比缩放到 `[1, 3, 512, W_new]`，按 `512×1280`、`stride=640`（50% 重叠）做水平滑窗（1D `sin` 权重融合）+ 3 路 TTA（原图/水平翻转/垂直翻转），插值回原图尺寸算全分辨率 Dice。
- **模型与训练**：`convnext_small.fb_in22k_ft_in1k_384` + 多尺度 `FPN` + `stride=2` 边缘 `skip connection` + `stride=8` 深监督；`0.5 * BCE + 0.5 * SoftDice + 0.2 * aux`，`AdamW`（backbone `6e-5` / head `2.5e-4`），`cosine decay`（3 epoch warmup），`EMA(0.995)`，`bfloat16`。

### 运行命令

```bash
# 训练（默认在单卡运行，可指定 GPU）
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 python3 seg/train.py \
  --target_h 512 --crop_w 1280 --batch_size 12 --epochs 40 --eval_every 2

# 验证集评测（含 50% 重叠滑窗 + 3 路 TTA）
CUDA_VISIBLE_DEVICES=1 python3 seg/eval.py --ckpt seg/outputs/best.pt --tta
```

### 实测验证结果（217 张全分辨率验证集）
- **`Mean Dice = 94.50%`**，**`Median Dice = 95.73%`**
- 分项：`Ding = 95.27%`、`normal = 95.55%`、`small = 92.74%`
- 主要产出：`seg/outputs/best.pt`、`seg/outputs/eval_metrics.json`

### 训练与迭代过程（`seg/`）
1. **数据清洗与对齐**：初版按图像左上角原点绘制导致 mask 垂直翻转，修正为 `y_img = H - y_ann`；改为 1:1 整图只留实心 `焊接边缘` 二值 mask，旋转 12 张竖图为 `H < W`，并人工全量核查剔除 10 张旋转重复图与 7 张漏标/噪点标（最终 1,089 对）。
2. **v1（`H=384, crop_w=1024, batch_size=16`，纯 FPN `stride=4` 融合）**：
   - 验证集无 TTA Dice 曲线：Epoch 1 `87.16%` -> Epoch 2 `91.88%` -> Epoch 4 `93.45%` -> Epoch 8 `93.99%` -> Epoch 16 `94.26%` -> Epoch 20 `94.35%`（20 epoch 后进入平台期，早停）。
   - 加 3 路 TTA 后 `Mean Dice = 94.44%`（`Ding=95.23%`, `normal=95.48%`, `small=92.65%`）。
3. **v2（`H=512, crop_w=1280, batch_size=12`，新增 `stride=2` 边缘 `skip connection`）**：
   - 验证集无 TTA Dice 曲线：Epoch 1 `88.75%` -> Epoch 4 `92.51%` -> Epoch 8 `93.69%` -> Epoch 12 `94.16%` -> Epoch 16 `94.36%` -> Epoch 20 `94.44%` -> Epoch 22 **`94.45%`**（Epoch 24~28 轻微回落至 `94.36%`，早停取 Epoch 22 最优 EMA 权重）。
   - 加 3 路 TTA 后最终 **`Mean Dice = 94.50%`**（`Median = 95.73%`）。
   - 误差复核：验证集最差的 `normal_101`（`0.47`）和 `normal_178`（`0.66`）均为 1.3~1.5 万像素超长底片，模型已完整预测整条焊缝，但原 GT 仅标了半段；剔除这两张半标 GT 后验证集 `Mean Dice = 94.86%`。

---

## 5. 任务二：焊缝底片去重（`dedup/`）

### 核心设计
- **训练（无数据泄漏）**：只在 `DATASETS/data_clean`（1,089 张）上做自监督对比学习，不接触 `data_duplicate`。对同一张焊缝图裁出两个水平重叠（宽度 `60%~100%`、偏移 `±30%`）且纵向裁剪/曝光/模糊/噪声各不相同的视图 `[B, 3, 160, 1024]`，训练 `WeldEmbedder`（`ConvNeXt-Small` + 全局 `GeM [B, 512]` + 水平局部序列 `[B, 48, 256]`），损失为 `0.5 * 全局 InfoNCE + 1.0 * 重叠区间局部 token 对齐 InfoNCE`（`temperature=0.05`）。
- **推理与匹配（纯视觉，不含 MD5 捷径）**：
  1. 读取底片（`eval_pair.ipynb` 支持 `8-bit`/`16-bit` `.png/.jpg/.tif`，竖图自动逆时针旋转 90° 为横图），用 `seg/outputs/best.pt` 预测 `weld_edge` mask，按 mask 纵坐标 `[2%, 98%]` 外扩 `15px` 裁出纯焊缝条带（去掉白边和铅字干扰）。
  2. 提取每张条带的 **4 个对称视角**（`orig` 原图、`hflip` 水平翻转、`vflip` 垂直翻转、`rot180` 旋转 180°）的全局与序列特征。
  3. 每对 `(i, j)` 用图 `i` 原图与图 `j` 的 4 个方向分别比对取最大，合并为原始相似度 `sim(i, j) = 0.35 * best_g + 0.65 * best_s`（序列滑移最小重叠 30%），再在库内执行 `CSLS + Mutual Top-1` 判定重片。

### `CSLS >= 0.09 + Mutual Top-1` 判定原理与使用说明
- **`CSLS`（Cross-domain Similarity Local Scaling）公式**：
  $$\text{CSLS}(i, j) = 2 \cdot \text{sim}(i, j) - r_k(i) - r_k(j), \quad k = \min(10, N - 1)$$
  其中 $r_k(i)$ 是图 $i$ 与库里最相似的 $k$ 张图的平均原始相似度。
- **为什么需要 `CSLS`（消除 hubness / 中心度偏差）**：
  - 有些“大众脸”底片跟库里很多图相似度都偏高（如 `external` 中非重片 `42_1 <-> 43_1` 的原始 `sim = 0.613`），而特征特殊的底片连自己的重片分都偏低（如重片 `45_0 <-> 45_1` 的 `sim = 0.482`）。
  - `CSLS` 把每张图各自的近邻平均基准 $r_k$ 减掉，衡量的是**两张图彼此比各自周围邻居高出多少**，从而把“大众脸”误报往下压、把“低基准”真重片相对抬高。
- **双条件同时满足才判重**：
  1. `CSLS(i, j) >= 0.09`：确保彼此显著高于各自近邻基准。
  2. `Mutual Top-1`（互为第一名）：图 $i$ 在整行里最高分是图 $j$，**且**图 $j$ 在整行里最高分也是图 $i$。例如 `42_1 <-> 43_1` 虽然 `CSLS = +0.591`，但 `42_1` 第一名是 `42_0`、`43_1` 第一名是 `43_0`，直接被拦截。
- **业务集成注意**：
  - **批量入库查重（推荐）**：直接复用 `CSLS >= 0.09 + Mutual Top-1`（见 `dedup/eval.py`、`dedup/eval_pair.ipynb` 及 `service/app.py`）。若同条焊缝经常有 **3 张及以上**重片，可放宽为 `Mutual Top-2` 或对高分边做连通分量聚类（同时适当提高 `CSLS` 阈值）。
  - **在线逐张上传查重（冷启动方案）**：通过 `dedup/build_baseline.py` 将 1,089 张无重复干净底片预提取为固定背景基准库 `dedup/outputs/baseline.pt`（`26.61 MB`，只参与算 $r_k$、不触发报警），配合 `dedup/onebyone.ipynb` 中的**全链组维护（`linkage=min`，不拦截重片而是归入同组）+ `csls_thresh=0.30`**，即使业务库仅 1 张图也能稳定查重且无滚雪球（`data_duplicate` 乱序逐张：`Precision=80.0%, Recall=44.0%, max_grp=4`；`external`：`6/6, Precision=100%, Recall=100%`）。
  - **仅输入 2 张图单对直判（无底片库）**：无法算 `CSLS`，直接使用 `compare_pair(img1, img2)["sim"]`，参考阈值 `sim >= 0.60`。

### 运行命令

```bash
# 1. 在 data_clean 上自监督训练 WeldEmbedder
CUDA_VISIBLE_DEVICES=0 python3 dedup/train.py \
  --epochs 45 --batch_size 36 --out_h 160 --out_w 1024 --seq_len 48

# 2. 在 data_duplicate 上零样本评测（自动调用 seg/outputs/best.pt 裁焊缝条带）
CUDA_VISIBLE_DEVICES=0 python3 dedup/eval.py \
  --seg_ckpt seg/outputs/best.pt \
  --embedder_ckpt dedup/outputs/best_embedder.pt \
  --target_precision 0.80 --w_global 0.35
```

- **交互式复现与系统集成示例**：直接运行 `dedup/eval_pair.ipynb`，包含模型加载、`compare_pair(img1, img2)` 极简接口，以及在 `DATASETS/external` 上输出 `sim` / `CSLS` 上三角矩阵与指标核验的完整示例。
- 如需更高准确率，可调大 `--target_precision 0.85`（或手动提高 `CSLS` 阈值）。

### 评测口径与实测结果（全部零样本，纯视觉无 MD5）
- 按无序图片对 `(i, j)`（`i < j`）计算：`Precision = TP / (TP + FP)`，`Recall = TP / (TP + FN)`。
- **内部去重集（`DATASETS/data_duplicate`，360 张 / 191 对 GT / 64,429 对负样本）**：
  - **默认档位（`csls >= 0.09 + Mutual Top-1`）**：**`Recall = 52.36%`**、**`Precision = 80.00%`**、`F1 = 63.29%`（`TP=100, FP=25, FN=91`）
  - **高精度档位（`csls >= 0.23 + Mutual Top-1`）**：**`Precision = 87.63%`**、`Recall = 44.50%`、`F1 = 59.03%`（`TP=85, FP=12, FN=106`）
- **外部验证集（`DATASETS/external`，西安石油大学 12 张 / 6 对 GT / 60 对负样本，含 `16-bit` TIF）**：
  - **库查重模式（`csls >= 0.09 + Mutual Top-1`）**：**`TP = 6/6, FP = 0, Precision = 100.00%, Recall = 100.00%, F1 = 100.00%`**
  - **单对直判模式（无图库，`sim >= 0.60`）**：`TP = 5/6, FP = 1, Precision = 83.33%, Recall = 83.33%, F1 = 83.33%`
- 主要产出：`dedup/outputs/best_embedder.pt`、`dedup/outputs/eval_metrics.json`、`dedup/outputs/pred_pairs.csv`、`dedup/eval_pair.ipynb`

### 方案演进与训练过程（`dedup/`）
所有方案均在 `DATASETS/data_duplicate` 上**零样本评测**（训练阶段完全不接触 `data_duplicate`）：

| 阶段 / 方案 | Precision | Recall | F1 | 关键结论 |
| :--- | :--- | :--- | :--- | :--- |
| 无掩码 `RootSIFT + RANSAC` | 3.1% | 41.4% | 5.8% | 底片白边与同项目铅字造成 2,447 个误匹配 |
| `seg` 掩码 + `RootSIFT + RANSAC` | 62.9% | 20.4% | 30.8% | 掩码把 FP 降了 100 倍（2447 -> 23），但 X 光焊缝平滑导致 SIFT 点稀少 |
| 焊缝条带 + `Sobel-X` 相位互相关 | 69.7% | 12.0% | 20.5% | 对复拍裁剪导致的尺度微变与旋转敏感 |
| 焊缝条带 + ImageNet `ConvNeXt` + `CSLS` | 85.7% | 22.0% | 35.0% | `CSLS` 有效抑制 hubness 误报，但通用预训练特征对焊缝纹理区分度不足 |
| **v1 自监督 `WeldEmbedder`（`128×768, L=32`，全局 `InfoNCE`）** | **80.33%** | **51.31%** | **62.62%** | 45 epoch 损失 `2.218 -> 0.0033`，4 向对称 + `CSLS` + `Mutual Top-1` 首次双指标达标 |
| **v2 自监督 `WeldEmbedder`（`160×1024, L=48`，全局 + 局部对齐 `InfoNCE`）** | **80.00%**（高精度档 **87.63%**) | **52.36%**（`44.50%`） | **63.29%** | 45 epoch 损失 `2.397 -> 0.0093`，进一步提升高 Precision 下的召回表现 |

---

## 6. Flask 查重服务（`service/`）与 API 测试

服务采用「**启动即全量加载预热 + 异步定时批处理**」架构，按 `config.yaml` 的 `service` 段配置运行：
- 启动时一次性加载 `seg/outputs/best.pt`、`dedup/outputs/best_embedder.pt` 与 `baseline.pt` 到 GPU 并执行 dummy 预热（约 9~11s 就绪）。
- 后台定时线程每 `2.0s` 扫描所有底片库中 `retrieval_status=0`（或 `images/` 与 `segmentation/` 文件数不一致）的未查重底片，按 `upload_time` 正序每次最多处理 `100` 张：先完成分割（存 `segmentation/*.png`）与 4 向特征提取（存 `features/*.npz`），再在锁外执行全库批量 `Complete-Linkage` 全链聚类（`CSLS >= 0.15` 且 `sim >= 0.43`，支持同组 `>= 2` 张重片），并对每对命中重片在焊缝区域内提取响应最高的 **3 对 SIFT 关键点坐标**写入 SQLite `retrievals` 表，同时更新 `images` 表状态与 `retrieval_time`。

### 启动与测试命令

```bash
# 启动 Flask 查重服务（默认监听 0.0.0.0:8027，可在 config.yaml 修改）
CUDA_VISIBLE_DEVICES=0 python3 service/app.py
```

启动后直接运行根目录 `testapi.ipynb` 即可验证全部 5 个接口（基于 `DATASETS/external` 12 张底片增强构造 18 张多图重片测试集，组大小 `2/3/3/4/4/2` 共 20 对 GT，实测 `33.2s` 完成全流程，检出全部 6 组、**`TP = 20/20, FP = 0, Precision = 100%, Recall = 100%`**）。

### 接口清单（前缀 `/weld/retrieval`）

| 接口路径 | 请求方式 | 输入参数 | 返回格式 | 行为说明 |
| :--- | :--- | :--- | :--- | :--- |
| `/create_db` | `POST` | `db_name` | `{code: 1/-999, msg}` | 创建 `<db_root>/<db_name>/{images,segmentation,features}` 与 SQLite `retrieval.db`（含 `images`、`retrievals` 两表） |
| `/delete_db` | `POST` | `db_name` | `{code: 1/-999}` | 删除整个底片库目录 |
| `/insert_image` | `POST` | `db_name`, `image_name`, `file_data`（multipart 文件或 base64） | `{code: 1/0/-999}` | 库不存在返回 `0`；保存原图到 `images/` 并在 `images` 表插入 `retrieval_status=false` 记录，交由后台定时任务查重 |
| `/delete_image` | `POST` | `db_name`, `image_name` | `{code: 1/-999}` | 同步删除 `images/`、`segmentation/`、`features/` 对应文件及 SQLite `images`、`retrievals` 表记录 |
| `/query_result` | `POST`/`GET` | `db_name`, `upload_time`（可选，默认空查全库） | `{code: 1/-999, value: {images, retrievals}}` | 返回底片状态列表与重片匹配列表（含 `paired_coordinates: {source: [[x1,y1],...], target: [[x1,y1],...]}`） |
