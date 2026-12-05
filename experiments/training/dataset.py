from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import Dataset, random_split
from PIL import Image

# =========================
# 基本配置
# =========================
ROOT = Path(r"E:\DeepLearning_Project\BeautyStudio\dataset\HELEN")
IMAGE_SIZE = 256
NUM_CLASSES = 11

CLASS_NAMES = [
    "background", "face", "left_brow", "right_brow", "left_eye", 
    "right_eye", "nose", "upper_lip", "inner_mouth", "lower_lip", "hair"
]

# =========================
# HELEN 数据集
# =========================
class HelenDataset(Dataset):
    def __init__(self, root, image_size=256, augment=False):
        self.root = Path(root)
        self.image_size = image_size
        self.augment = augment
        self.samples = []

        # 自动匹配图片和掩膜
        for img_path in sorted(self.root.glob("*_image.jpg")):
            mask_path = self.root / f"{img_path.name.replace('_image.jpg', '')}_label.png"
            if mask_path.exists():
                self.samples.append((img_path, mask_path))

        if not self.samples:
            raise RuntimeError(f"没有找到有效图片和标注：{self.root}")

        print(f"加载 {self.root.name}：{len(self.samples)} 组样本")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]

        # 读取图片与掩膜
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)
        mask_array = np.array(mask)

        # 掩膜格式校验
        assert mask_array.ndim == 2, f"Mask 不是单通道：{mask_path}, shape={mask_array.shape}"
        assert 0 <= mask_array.min() and mask_array.max() < NUM_CLASSES, f"非法标签值：{mask_path}, 范围={mask_array.min()}~{mask_array.max()}"

        # 缩放
        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        mask = Image.fromarray(mask_array.astype(np.uint8)).resize(
            (self.image_size, self.image_size), Image.Resampling.NEAREST
        )

        # 转 Tensor (HWC -> CHW)
        image = torch.from_numpy((np.asarray(image, dtype=np.float32) / 255.0).transpose(2, 0, 1).copy())
        mask = torch.from_numpy(np.asarray(mask, dtype=np.int64).copy())

        # 亮度扰动（防止破坏左右标签，不做翻转）
        if self.augment and random.random() < 0.5:
            image = torch.clamp(image * random.uniform(0.9, 1.1), 0.0, 1.0)

        return image, mask

# =========================
# 划分训练集和验证集
# =========================
def get_datasets():
    full_dataset = HelenDataset(root=ROOT / "train", image_size=IMAGE_SIZE, augment=False)
    
    total_size = len(full_dataset)
    train_size = int(total_size * 0.9)
    
    # 使用随机种子划分
    generator = torch.Generator().manual_seed(42)
    train_subset, val_subset = random_split(
        full_dataset, [train_size, total_size - train_size], generator=generator
    )

    # 训练集启用增强，验证集不启用
    train_dataset = HelenDataset(root=ROOT / "train", image_size=IMAGE_SIZE, augment=True)
    train_dataset.samples = [full_dataset.samples[i] for i in train_subset.indices]
    
    val_dataset = HelenDataset(root=ROOT / "train", image_size=IMAGE_SIZE, augment=False)
    val_dataset.samples = [full_dataset.samples[i] for i in val_subset.indices]

    print(f"\n数据集划分完成\n训练集：{len(train_dataset)}\n验证集：{len(val_dataset)}")
    return train_dataset, val_dataset

# =========================
# 独立测试集
# =========================
def get_test_dataset():
    return HelenDataset(root=ROOT / "test", image_size=IMAGE_SIZE, augment=False)

if __name__ == "__main__":
    train_dataset, val_dataset = get_datasets()
    image, mask = train_dataset[0]
    
    print("\n样本检查：")
    print("Image shape:", image.shape)
    print("Mask shape:", mask.shape)
    print("Mask classes:", torch.unique(mask).tolist())
