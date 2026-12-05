from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import cv2

class MakeupRenderer:
    """BeautyStudio 自主妆容渲染模块"""

    CLASS_IDS = {
        "background": 0, "face": 1, "left_brow": 2, "right_brow": 3, "left_eye": 4, 
        "right_eye": 5, "nose": 6, "upper_lip": 7, "inner_mouth": 8, "lower_lip": 9, "hair": 10
    }

    # 颜色稍微加深饱和一点
    DEFAULT_COLORS = {
        "lipstick": (215, 50, 85),    # 稍微鲜艳一点的玫瑰红
        "eyeshadow": (160, 75, 100),  # 深烟粉色
        "blush": (245, 105, 125),     # 显气色的蜜桃红
        "eyebrow": (80, 55, 45)       # 深棕色
    }

    def __init__(self, feather_radius=3.5):
        self.feather_radius = feather_radius

    @staticmethod
    def _prepare_image(image):
        if isinstance(image, Image.Image):
            image = np.asarray(image.convert("RGB"))
        elif not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] not in (3, 4):
            raise TypeError("原图必须是 H×W×3 或 H×W×4 的 RGB 图片")
            
        if image.shape[2] == 4: 
            image = image[:, :, :3]
        if image.dtype != np.uint8:
            image = np.clip(np.nan_to_num(image) * (255.0 if image.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(image)

    @staticmethod
    def _check_mask(mask, image_shape):
        mask = np.asarray(mask)
        if mask.ndim != 2 or mask.shape != image_shape[:2]:
            raise ValueError(f"Mask 必须为二维且与原图尺寸 {image_shape[:2]} 一致")
        if mask.min() < 0 or mask.max() > 10:
            raise ValueError("Mask 类别编号必须在 0~10 之间")
        return mask.astype(np.uint8)

    def _soften_mask(self, binary_mask):
        mask_img = Image.fromarray((binary_mask.astype(np.uint8) * 255)).filter(ImageFilter.GaussianBlur(self.feather_radius))
        return np.asarray(mask_img, dtype=np.float32) / 255.0

    def _blend_color(self, image, region_mask, color, intensity):
        intensity = float(np.clip(intensity, 0.0, 1.0))
        if intensity <= 0: 
            return image
        
        # 【修改这里】：如果传入的已经是 0~1 的浮点掩膜，就不重复模糊了
        if region_mask.dtype == np.float32:
            soft_mask = region_mask
        else:
            soft_mask = self._soften_mask(region_mask)
            
        alpha = (soft_mask * intensity)[:, :, None]
        color_array = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
        
        img_f = image.astype(np.float32)
        normal_blend = img_f * (1.0 - alpha) + color_array * alpha
        multiply_blend = (img_f * color_array) / 255.0
        
        blended = normal_blend * 0.6 + multiply_blend * 0.4
        result = img_f * (1.0 - alpha) + blended * alpha
        
        return np.clip(result, 0, 255).astype(np.uint8)

    def apply_lipstick(self, image, mask, color=(215, 50, 85), intensity=0.65):
        # 口红浓度大幅提高
        lip_mask = (mask == self.CLASS_IDS["upper_lip"]) | (mask == self.CLASS_IDS["lower_lip"])
        return self._blend_color(image, lip_mask, color, intensity)

    def apply_eyebrow(self, image, mask, color=(80, 55, 45), intensity=0.45):
        brow_mask = (mask == self.CLASS_IDS["left_brow"]) | (mask == self.CLASS_IDS["right_brow"])
        return self._blend_color(image, brow_mask, color, intensity)

    @staticmethod
    def _get_upper_eye_region(eye_mask):
        ys, _ = np.where(eye_mask)
        if len(ys) == 0: 
            return np.zeros_like(eye_mask, dtype=bool)
        upper_region = eye_mask.copy()
        upper_limit = ys.min() + int((ys.max() - ys.min() + 1) * 0.45)
        upper_region[upper_limit + 1:, :] = False
        return upper_region

    def apply_eyeshadow(self, image, mask, color=(150, 80, 110), intensity=0.5):
        # 获取眼球区域
        left_eye = (mask == self.CLASS_IDS["left_eye"])
        right_eye = (mask == self.CLASS_IDS["right_eye"])
        
        # 取上半部分
        left_upper = self._get_upper_eye_region(left_eye)
        right_upper = self._get_upper_eye_region(right_eye)
        
        # 合并并转为 uint8 便于形态学操作
        eye_mask = (left_upper | right_upper).astype(np.uint8) * 255
        
        # 【关键升级1】向四周膨胀，模拟眼影向外晕染（把核调大一点，比如 7x7）
        kernel = np.ones((7, 7), np.uint8)
        eye_mask = cv2.dilate(eye_mask, kernel, iterations=2)
        
        # 位移：把眼影整体向上移动，覆盖在上眼睑上
        h, w = eye_mask.shape
        shift_y = int(h * 0.015) 
        M = np.float32([[1, 0, 0], [0, 1, -shift_y]])
        eye_mask = cv2.warpAffine(eye_mask, M, (w, h))
        
        eye_mask_bool = eye_mask > 0
        
        # 【关键升级2】增加一点深度和显色
        color_deep = (100, 40, 70) # 深紫棕色，用来压眼尾
        result = image.copy()
        
        # 1. 先铺一层基础色
        result = self._blend_color(result, eye_mask_bool, color, intensity)
        
        # 2. 把眼尾部分（靠近外眼角）加深
        # 这里我们用简单的图像梯度来估算眼尾（右侧区域）
        tail_mask = eye_mask_bool.copy()
        tail_mask[:, :int(w*0.4)] = False # 假设眼尾在画面右侧（左手边）
        tail_mask[:, int(w*0.8):] = False 
        
        # 其实更合理的做法是直接取最深色画在眼线附近
        result = self._blend_color(result, eye_mask_bool, color_deep, intensity * 0.4)
        
        return result

    @staticmethod
    def _ellipse_mask(h, w, cx, cy, rx, ry):
        y, x = np.ogrid[:h, :w]
        return (((x - cx) / max(rx, 1)) ** 2 + ((y - cy) / max(ry, 1)) ** 2) <= 1.0

    def _get_blush_region(self, mask):
        h, w = mask.shape
        face_mask = (mask == self.CLASS_IDS["face"])
        ys, xs = np.where(face_mask)
        if len(xs) == 0: 
            return np.zeros((h, w), dtype=bool)

        f_xmin, f_xmax, f_ymin, f_ymax = xs.min(), xs.max(), ys.min(), ys.max()
        f_w, f_h = f_xmax - f_xmin + 1, f_ymax - f_ymin + 1
        
        # 使用 OpenCV 来画倾斜的椭圆（向右/左上方倾斜）
        import cv2
        blush_mask = np.zeros((h, w), dtype=np.uint8)
        
        # Y轴往上提：0.62 -> 0.55 (更靠近眼睛下方)
        cy = int(f_ymin + f_h * 0.55)
        
        # 左脸：中心靠外 0.20，向右上倾斜 15度
        cx_left = int(f_xmin + f_w * 0.20)
        cv2.ellipse(blush_mask, (cx_left, cy), (int(f_w * 0.17), int(f_h * 0.10)), angle=-15, startAngle=0, endAngle=360, color=255, thickness=-1)
        
        # 右脸：中心靠外 0.80，向左上倾斜 15度 (注意坐标系中 angle=15 是向左倾斜)
        cx_right = int(f_xmin + f_w * 0.80)
        cv2.ellipse(blush_mask, (cx_right, cy), (int(f_w * 0.17), int(f_h * 0.10)), angle=15, startAngle=0, endAngle=360, color=255, thickness=-1)
        
        blush_bool = blush_mask > 0
        
        excluded = np.isin(mask, [self.CLASS_IDS[k] for k in ["nose", "upper_lip", "lower_lip", "inner_mouth", "left_eye", "right_eye", "left_brow", "right_brow"]])
        final_mask = blush_bool & face_mask & ~excluded
        
        # 【新增代码】：对最终的腮红 Mask 进行重度羽化，让它像水雾一样
        mask_img = Image.fromarray((final_mask.astype(np.uint8) * 255))
        # 这里用半径 25 的大模糊，彻底消除硬边缘
        mask_blurred = mask_img.filter(ImageFilter.GaussianBlur(radius=25))
        
        return np.asarray(mask_blurred, dtype=np.float32) / 255.0
    
    def apply_blush(self, image, mask, color=(245, 135, 150), intensity=0.15):
        return self._blend_color(image, self._get_blush_region(mask), color, intensity)

    def apply_makeup(
        self, original_image, segmentation_mask, 
        lipstick=True, eyeshadow=True, blush=True, eyebrow=True, 
        colors=None, intensities=None
    ):
        image = self._prepare_image(original_image)
        mask = self._check_mask(segmentation_mask, image.shape)
        
        colors = colors or self.DEFAULT_COLORS
        # 默认强度整体提升
        intensities = intensities or {
            "lipstick": 0.65, 
            "eyeshadow": 0.5, 
            "blush": 0.35, 
            "eyebrow": 0.45
        }
        
        result = image.copy()
        
        if blush: 
            result = self.apply_blush(result, mask, colors.get("blush", self.DEFAULT_COLORS["blush"]), intensities.get("blush", 0.35))
        if eyeshadow: 
            result = self.apply_eyeshadow(result, mask, colors.get("eyeshadow", self.DEFAULT_COLORS["eyeshadow"]), intensities.get("eyeshadow", 0.35))
        if eyebrow: 
            result = self.apply_eyebrow(result, mask, colors.get("eyebrow", self.DEFAULT_COLORS["eyebrow"]), intensities.get("eyebrow", 0.45))
        if lipstick: 
            result = self.apply_lipstick(result, mask, colors.get("lipstick", self.DEFAULT_COLORS["lipstick"]), intensities.get("lipstick", 0.65))
            
        return result


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from algorithms.skin_segmentation import SkinSegmentation

    print("=" * 55)
    print("BeautyStudio Makeup Renderer Test")
    print("=" * 55)

    project_root = Path(__file__).resolve().parents[1]
    test_dir = project_root / "dataset" / "HELEN" / "test"
    image_files = sorted(test_dir.glob("*_image.jpg"))

    if not image_files:
        raise FileNotFoundError(f"没有找到测试图片：{test_dir}")

    image_path = image_files[0]
    original = Image.open(image_path).convert("RGB")

    segmenter = SkinSegmentation()
    mask = segmenter.predict(original)
    renderer = MakeupRenderer()
    
    output_dir = project_root / "results" / "makeup_demo"
    output_dir.mkdir(parents=True, exist_ok=True)

    Image.fromarray(np.asarray(original)).save(output_dir / "original.jpg")
    Image.fromarray(renderer.apply_makeup(original, mask)).save(output_dir / "all_makeup.jpg")

    for mode in ["lipstick", "eyeshadow", "blush", "eyebrow"]:
        kwargs = {m: (m == mode) for m in ["lipstick", "eyeshadow", "blush", "eyebrow"]}
        res = renderer.apply_makeup(original, mask, **kwargs)
        Image.fromarray(res).save(output_dir / f"{mode}.jpg")

    print(f"\n妆容渲染完成！\n输出目录: {output_dir}")
