import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import argparse
from pathlib import Path

# 动态获取模型路径：基于当前脚本位置，向上找 BeautyStudio/models/face_landmarker.task
BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = BASE_DIR / "models" / "face_landmarker.task"


class MediaPipeMakeup:
    """
    基于 MediaPipe Face Landmarker (Tasks API) 的虚拟妆容基线。
    """

    def __init__(self, model_path=str(MODEL_PATH)):
        # 初始化新版 Tasks API
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,  # 静态图片模式
            num_faces=1,
            min_face_detection_confidence=0.5
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)

    @staticmethod
    def _pts(landmarks, indices, w, h):
        """将关键点索引转换为图像像素坐标。"""
        return np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in indices], dtype=np.int32)

    @staticmethod
    def _poly_mask(shape, points):
        """根据多边形关键点创建 Mask。"""
        mask = np.zeros(shape[:2], dtype=np.uint8)
        if len(points) >= 3:
            cv2.fillPoly(mask, [points], 255)
        return mask

    @staticmethod
    def _soften(mask, ratio=0.015):
        """对 Mask 进行高斯模糊，使边缘自然过渡。"""
        k = max(3, int(min(mask.shape) * ratio))
        k += 1 - k % 2
        return cv2.GaussianBlur(mask, (k, k), 0)

    @staticmethod
    def _blend(img, mask, color, alpha):
        """将指定颜色融合到图像区域。"""
        m = (mask.astype(np.float32) / 255.0)[:, :, None] * alpha
        c = np.array(color, dtype=np.float32).reshape(1, 1, 3)
        return np.clip(img.astype(np.float32) * (1 - m) + c * m, 0, 255).astype(np.uint8)

    def _lip_mask(self, lm, w, h):
        """提取上下嘴唇区域。"""
        outer = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78]
        return self._poly_mask((h, w), self._pts(lm, outer, w, h))

    def _eye_mask(self, lm, w, h, side):
        """构造眼影区域。"""
        if side == "left":
            brow, eye = [70, 63, 105, 66, 107], [33, 160, 158, 133]
        else:
            brow, eye = [300, 293, 334, 296, 336], [362, 385, 387, 263]
        poly = np.concatenate([self._pts(lm, brow, w, h), self._pts(lm, eye, w, h)[::-1]])
        mask = self._poly_mask((h, w), poly)
        return cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)

    def _cheek_mask(self, lm, w, h, side):
        """根据人脸关键点估计左右面颊区域。"""
        idx = [50, 205, 187] if side == "left" else [280, 425, 411]
        center = tuple(np.mean(self._pts(lm, idx, w, h), axis=0).astype(int))
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, center, (max(5, int(w * 0.045)), max(5, int(h * 0.035))), 0, 0, 360, 255, -1)
        return mask

    def process(self, image, lipstick_alpha=0.48, eyeshadow_alpha=0.30, blush_alpha=0.25):
        """对输入图像进行虚拟妆容处理。"""
        if image is None:
            raise ValueError("输入图像为空")

        h, w = image.shape[:2]

        # 新版 Tasks API 识别流程
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.detector.detect(mp_image)

        if not res.face_landmarks:
            print("未检测到人脸，返回原始图像")
            return image.copy()

        # 获取关键点
        lm = res.face_landmarks[0]
        out = image.copy()

        # 1. 口红
        out = self._blend(out, self._soften(self._lip_mask(lm, w, h)), (65, 55, 190), lipstick_alpha)

        # 2. 左右眼影
        for side in ("left", "right"):
            out = self._blend(out, self._soften(self._eye_mask(lm, w, h, side), 0.012), (125, 105, 175),
                              eyeshadow_alpha)

        # 3. 左右腮红
        for side in ("left", "right"):
            out = self._blend(out, self._soften(self._cheek_mask(lm, w, h, side), 0.04), (145, 125, 225),
                              blush_alpha)

        return out

    def close(self):
        self.detector.close()


def main():
    parser = argparse.ArgumentParser(description="MediaPipe Face Landmarker 虚拟妆容基线实验")
    parser.add_argument("--input", required=True, help="输入人脸图片路径")
    parser.add_argument("--output", default="mediapipe_result.png", help="输出图片路径")
    parser.add_argument("--lipstick", type=float, default=0.48)
    parser.add_argument("--eyeshadow", type=float, default=0.30)
    parser.add_argument("--blush", type=float, default=0.25)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"找不到输入图片：{input_path}")

    image = cv2.imread(str(input_path))
    if image is None:
        raise ValueError("无法读取输入图片")

    makeup = MediaPipeMakeup()
    try:
        result = makeup.process(
            image,
            lipstick_alpha=args.lipstick,
            eyeshadow_alpha=args.eyeshadow,
            blush_alpha=args.blush
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), result)

        print("妆容处理完成！")
        print(f"结果保存至：{output_path.resolve()}")

    finally:
        makeup.close()


if __name__ == "__main__":
    main()
