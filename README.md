# 🌸 BeautyStudio

**基于深度学习人脸解析的智能美颜与虚拟妆容系统**

BeautyStudio 是一个基于 Python 开发的人脸图像处理应用，结合传统图像处理技术与自主训练的人脸语义分割模型，实现基础美颜、风格滤镜和虚拟妆容等功能。

项目采用 MediaPipe Face Landmarker 进行人脸关键点检测，通过 OpenCV 和 NumPy 实现基础美颜与图像风格调整；同时，基于 HELEN 人脸数据集自主设计并训练 MakeupNet 语义分割网络，实现 11 类人脸区域解析，并在此基础上完成口红、眼影、腮红和眉妆渲染。

项目使用 Streamlit 构建交互式界面，支持图片上传、参数调节、效果预览及处理结果下载。

---
## ✨ Features

### 1. 基础美颜（Beauty Enhancement）

基于 MediaPipe Face Landmarker 和传统图像处理算法，实现：

- 磨皮与皮肤平滑
- 美白与亮度调整
- 对比度与饱和度调整
- 色温调节
- 人脸局部几何调整

### 2. 风格滤镜（Style Filters）

提供多种预设图像风格：

- 自然系（Natural）
- 韩系清透（Korean）
- 粉嫩少女（Pink）
- CCD 复古（CCD Retro）
- 暖阳复古（Warm Retro）
- 冷调氛围（Cool Tone）

### 3. 虚拟妆容（Virtual Makeup）

基于自主训练的 MakeupNet 人脸语义分割模型，实现：

- Lipstick：口红
- Eyeshadow：眼影
- Blush：腮红
- Eyebrow Makeup：眉妆

通过人脸语义区域定位、几何约束和颜色融合算法，实现不同妆容效果。

### 4. Interactive Interface

基于 Streamlit 构建交互式应用，支持：

- 人脸图片上传
- 美颜参数调节
- 风格滤镜切换
- 妆容参数调整
- 原图与处理结果对比
- 处理结果下载

---

## 🧠 MakeupNet

MakeupNet 是本项目自主设计并训练的人脸语义分割网络，采用基于 U-Net 思想的 Encoder-Decoder 结构。

主要结构包括：

- Encoder：逐级提取人脸特征
- Bottleneck：提取深层语义信息
- Decoder：逐级恢复特征图分辨率
- Skip Connection：融合浅层空间信息

模型输入尺寸为 `256 × 256`，输出 11 类人脸语义分割结果。

### Semantic Classes

| ID | Class |
|---:|---|
| 0 | Background |
| 1 | Face |
| 2 | Left Brow |
| 3 | Right Brow |
| 4 | Left Eye |
| 5 | Right Eye |
| 6 | Nose |
| 7 | Upper Lip |
| 8 | Inner Mouth |
| 9 | Lower Lip |
| 10 | Hair |

### Training Configuration

| Parameter | Value |
|---|---|
| Dataset | HELEN |
| Input Size | 256 × 256 |
| Number of Classes | 11 |
| Batch Size | 8 |
| Epochs | 30 |
| Optimizer | Adam |
| Initial Learning Rate | 0.001 |
| Loss Function | Cross Entropy Loss + Dice Loss |
| Learning Rate Scheduler | ReduceLROnPlateau |

### Test Results

MakeupNet was evaluated on an independent test set of 100 images.

| Metric | Result |
|---|---:|
| Pixel Accuracy | 94.40% |
| mIoU | 75.91% |
| Mean Dice | 86.00% |

The results demonstrate that MakeupNet can effectively identify major facial semantic regions and provide region localization for subsequent virtual makeup rendering.

### Model Weights

The trained MakeupNet checkpoint (`makeupnet.pth`) is not included
in this repository due to its large file size.

To use the virtual makeup module, users need to train the model
using the provided training scripts and HELEN dataset, or obtain
the pretrained checkpoint separately.

---
## Dataset

This project uses the HELEN face parsing dataset to train the
MakeupNet semantic segmentation model.

Due to dataset size and distribution considerations, the original
HELEN dataset is not included in this repository.

Users need to obtain the HELEN dataset from its original source
and organize it according to the following directory structure:

```text
dataset/
└── HELEN/
    ├── train/
    │   ├── xxx_image.jpg
    │   └── xxx_label.png
    └── test/
        ├── xxx_image.jpg
        └── xxx_label.png
```
---

## 🗂️ Project Structure

```text
BeautyStudio/
│
├── app.py                          # Streamlit application
│
├── algorithms/
│   ├── beauty.py                   # Basic beauty enhancement
│   ├── makeup.py                   # Virtual makeup rendering
│   └── skin_segmentation.py        # MakeupNet inference and face parsing
│
├── experiments/
│   └── training/
│       ├── dataset.py              # HELEN dataset processing
│       ├── model.py                # MakeupNet architecture
│       └── train.py                # Model training
|   └── comparison/
|       └── mediapipe_baseline.py   # MediaPipe Face Mesh comparison
│
├── models/
│   └── face_landmarker.task        # MediaPipe face landmark model
│
├── dataset/
│   └── HELEN/                      # HELEN dataset (not included)
│
├── requirements.txt                # Python dependencies
│
└── README.md
