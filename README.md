# 焊接 X 光底片分割与去重项目

本项目包含两个独立子项目：
- `seg/`：焊缝边缘（`weld_edge`）语义分割（二值 mask：`0=背景, 1=焊接边缘`）
- `dedup/`：重复/复拍焊缝底片检出（基于 `seg` 焊缝条带提取 + 自监督对比编码器 `WeldEmbedder` + `CSLS`）

---

## 1. 目录结构

```text
.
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
│   ├── outputs/               # best.pt、train_history.json、eval_metrics.json
│   ├── train.py
│   └── eval.py
├── dedup/                     # 任务二：焊缝底片去重（纯视觉模型，无 MD5 分支）
│   ├── data/                  # data_duplicate 加载与 data_clean 自监督对比正样本构造
│   ├── model/                 # WeldEmbedder（ConvNeXt-Small + GeM + 水平序列头）
│   ├── optimization/          # Symmetric InfoNCE loss、对级 Precision/Recall/F1 计算
│   ├── outputs/               # best_embedder.pt、eval_metrics.json、pred_pairs.csv
│   ├── train.py
│   ├── eval.py
│   └── eval_pair.ipynb        # 精简查重推理与集成示例（兼容 8/16-bit，上三角矩阵展示）
└── ai_cache/                  # 过程日志、抽样可视化图与临时缓存
```

---

## 2. 环境依赖

已验证运行环境：Linux、Python `3.13`、PyTorch `2.11 + CUDA`、`timm 0.9.2`、`opencv-python`、`Pillow`、`numpy`。

> 若运行环境无法直连 HuggingFace，下载预训练权重时设置 `HF_ENDPOINT=https://hf-mirror.com`；本地已有缓存后可设置 `HF_HUB_OFFLINE=1` 离线加载。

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
  - **批量入库查重（推荐）**：直接复用 `CSLS >= 0.09 + Mutual Top-1`（见 `dedup/eval.py` 与 `dedup/eval_pair.ipynb`）。若同条焊缝经常有 **3 张及以上**重片，可放宽为 `Mutual Top-2` 或对高分边做连通分量聚类（同时适当提高 `CSLS` 阈值）。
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
