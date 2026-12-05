from pathlib import Path
import numpy as np
import torch
from PIL import Image

from experiments.training.model import MakeupNet


class SkinSegmentation:
    """BeautyStudio 人脸语义分割模块（基于自训练 MakeupNet 11 类分割）"""
    
    CLASS_NAMES = ["background", "face", "left_brow", "right_brow", "left_eye", "right_eye", "nose", "upper_lip", "inner_mouth", "lower_lip", "hair"]
    
    COLORS = np.array([
        [0, 0, 0], [255, 180, 180], [255, 100, 100], [200, 80, 100], [80, 160, 255],
        [50, 100, 220], [255, 200, 80], [255, 50, 120], [100, 100, 100], [220, 50, 150], [120, 80, 180]
    ], dtype=np.uint8)

    def __init__(self, model_path=None, image_size=256, device=None):
        self.project_root = Path(__file__).resolve().parents[1]
        self.model_path = Path(model_path or self.project_root / "models" / "makeupnet.pth")
        self.image_size = image_size
        self.num_classes = 11
        
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = self._load_model()
        
        print(f"MakeupNet 分割模块加载成功\n模型路径: {self.model_path}\n运行设备: {self.device}")

    def _load_model(self):
        if not self.model_path.exists():
            raise FileNotFoundError(f"找不到 MakeupNet 模型文件：{self.model_path}")
        
        model = MakeupNet(num_classes=self.num_classes)
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        # 兼容包含 optimizer 的 dict 和纯 state_dict
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict)
        return model.to(self.device).eval()

    def _prepare_image(self, image):
        # 1. 统一转换为 np.ndarray
        if isinstance(image, (str, Path)):
            image = np.asarray(Image.open(image).convert("RGB"))
        elif isinstance(image, Image.Image):
            image = np.asarray(image.convert("RGB"))
        elif not isinstance(image, np.ndarray):
            raise TypeError("输入必须是图片路径、PIL.Image 或 NumPy 数组")
            
        # 2. 统一处理维度、通道与数据类型
        if image.ndim == 2: image = np.stack([image] * 3, axis=-1)
        if image.shape[-1] == 4: image = image[:, :, :3]
        if image.shape[-1] != 3: raise ValueError("图片通道数必须为 1、3 或 4")
        
        if image.dtype != np.uint8:
            image = np.nan_to_num(image)
            if image.max() <= 1.0: image = image * 255.0
            image = np.clip(image, 0, 255).astype(np.uint8)
            
        return np.ascontiguousarray(image)

    def _preprocess(self, image):
        h, w = image.shape[:2]
        resized = Image.fromarray(image).resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        tensor = torch.from_numpy((np.asarray(resized, dtype=np.float32) / 255.0).transpose(2, 0, 1).copy()).unsqueeze(0)
        return tensor.to(self.device), w, h

    @torch.inference_mode()
    def predict(self, image):
        image = self._prepare_image(image)
        tensor, w, h = self._preprocess(image)
        
        logits = self.model(tensor)
        mask = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)
        
        # 恢复原图尺寸
        mask_img = Image.fromarray(mask).resize((w, h), Image.Resampling.NEAREST)
        return np.asarray(mask_img, dtype=np.uint8)

    def colorize(self, mask):
        mask = np.asarray(mask)
        if mask.ndim != 2 or mask.min() < 0 or mask.max() >= self.num_classes:
            raise ValueError("Mask 格式错误或存在超出 0~10 范围的类别")
        return self.COLORS[mask]

    def overlay(self, image, mask, alpha=0.45):
        image = self._prepare_image(image)
        color_mask = self.colorize(mask)
        
        if image.shape[:2] != color_mask.shape[:2]:
            raise ValueError("原图和 Mask 尺寸不一致")
            
        result = image.astype(np.float32) * (1 - alpha) + color_mask.astype(np.float32) * alpha
        return np.clip(result, 0, 255).astype(np.uint8)

    def get_region_mask(self, mask, class_name):
        if class_name not in self.CLASS_NAMES:
            raise ValueError(f"未知类别：{class_name}")
        return (np.asarray(mask) == self.CLASS_NAMES.index(class_name)).astype(np.uint8)

    def process(self, image):
        original = self._prepare_image(image)
        mask = self.predict(original)
        return {
            "original": original,
            "mask": mask,
            "color_mask": self.colorize(mask),
            "overlay": self.overlay(original, mask)
        }


# =========================
# 独立测试
# =========================
if __name__ == "__main__":
    print("=" * 50, "\nBeautyStudio Skin Segmentation Test\n", "=" * 50, sep="")
    
    project_root = Path(__file__).resolve().parents[1]
    test_dir = project_root / "dataset" / "HELEN" / "test"
    image_files = sorted(test_dir.glob("*_image.jpg"))
    if not image_files:
        raise FileNotFoundError(f"测试图片不存在：{test_dir}")

    segmenter = SkinSegmentation()
    results = segmenter.process(image_files[0])
    
    output_dir = project_root / "results" / "segmentation_demo"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    Image.fromarray(results["original"]).save(output_dir / "original.jpg")
    Image.fromarray(results["color_mask"]).save(output_dir / "mask.png")
    Image.fromarray(results["overlay"]).save(output_dir / "overlay.jpg")
    
    print(f"\n分割完成！\nMask shape: {results['mask'].shape}\n类别编号: {np.unique(results['mask']).tolist()}\n结果保存位置: {output_dir}")
