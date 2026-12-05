import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path

class FaceBeauty:
    def __init__(self):
        # 1. 初始化 MediaPipe Tasks API
        project_root = Path(__file__).resolve().parent.parent
        self.model_path = project_root / "models" / "face_landmarker.task"
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"未找到人脸模型文件：{self.model_path}")

        base_options = mp.tasks.BaseOptions(model_asset_path=str(self.model_path))
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False
        )
        self.face_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

        # 2. 人脸关键点索引
        self.face_oval = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
        self.left_eye = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        self.right_eye = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.lips = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 185, 40, 39, 37, 0, 267, 269, 270, 409, 415, 310, 311, 312, 13, 82, 81, 42, 183]
        
        self.left_cheek_mid, self.right_cheek_mid = 123, 352
        # 左右下颌角（用来推腮帮子，实现V脸）
        self.left_jaw = 234 
        self.right_jaw = 454
        # 下巴
        self.chin = 152
        self.nose_left, self.nose_right, self.nose_tip = 98, 327, 1

    # ========================================================
    # 3. 检测与掩膜工具
    # ========================================================
    def detect_faces(self, image):
        image = np.ascontiguousarray(image.astype(np.uint8))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        results = self.face_landmarker.detect(mp_image)
        return results.face_landmarks if results.face_landmarks else []

    def get_point(self, landmarks, index, width, height):
        point = landmarks[index]
        return int(np.clip(point.x * width, 0, width - 1)), int(np.clip(point.y * height, 0, height - 1))

    def create_polygon_mask(self, mask, points, indices, value):
        h, w = mask.shape
        polygon = np.array([[int(points[i].x * w), int(points[i].y * h)] for i in indices], dtype=np.int32)
        cv2.fillConvexPoly(mask, cv2.convexHull(polygon), value)

    def create_skin_mask(self, image, landmarks):
        h, w = image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        self.create_polygon_mask(mask, landmarks, self.face_oval, 255)
        for region in [self.left_eye, self.right_eye, self.lips]:
            self.create_polygon_mask(mask, landmarks, region, 0)
        mask = cv2.GaussianBlur(mask, (21, 21), 0)
        return mask.astype(np.float32) / 255.0

    # ========================================================
    # 4. 基础美颜 (磨皮、美白、光影、色彩)
    # ========================================================
    def smooth_skin(self, image, strength, landmarks_list):
        if strength <= 0 or not landmarks_list: return image.copy()
        
        result = image.astype(np.float32)
        smooth = cv2.bilateralFilter(image, 5 + int(strength / 10) * 2, 20 + strength * 1.5, 20 + strength * 1.5)
        
        for landmarks in landmarks_list:
            alpha = (self.create_skin_mask(image, landmarks) * (strength / 100.0))[:, :, np.newaxis]
            result = result * (1 - alpha) + smooth.astype(np.float32) * alpha
            
        return np.clip(result, 0, 255).astype(np.uint8)

    def whitening(self, image, strength):
        if strength <= 0: return image.copy()
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        L, A, B = cv2.split(lab)
        L = np.clip(L.astype(np.float32) + strength * 0.35, 0, 255).astype(np.uint8)
        return cv2.cvtColor(cv2.merge([L, A, B]), cv2.COLOR_LAB2RGB)

    def adjust_light(self, image, brightness, contrast):
        result = image.astype(np.float32) * (contrast / 100.0) + brightness
        return np.clip(result, 0, 255).astype(np.uint8)

    def adjust_saturation(self, image, saturation):
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        s = np.clip(s.astype(np.float32) * saturation, 0, 255).astype(np.uint8)
        return cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2RGB)

    def adjust_temperature(self, image, temperature):
        result = image.astype(np.float32)
        result[:, :, 0] += temperature
        result[:, :, 2] -= temperature * 0.45
        return np.clip(result, 0, 255).astype(np.uint8)

    def apply_filter(self, image, style):
        presets = {
            "自然系": {"brightness": 3, "contrast": 100, "saturation": 1.0, "temperature": 0},
            "韩系清透": {"brightness": 12, "contrast": 95, "saturation": 0.90, "temperature": -3},
            "粉嫩少女": {"brightness": 10, "contrast": 95, "saturation": 1.08, "temperature": 5},
            "CCD复古": {"brightness": 5, "contrast": 112, "saturation": 0.90, "temperature": -7},
            "暖阳复古": {"brightness": 8, "contrast": 95, "saturation": 0.90, "temperature": 12},
            "冷调氛围": {"brightness": 2, "contrast": 108, "saturation": 0.82, "temperature": -12}
        }
        p = presets[style]
        res = self.adjust_light(image, p["brightness"], p["contrast"])
        res = self.adjust_saturation(res, p["saturation"])
        return self.adjust_temperature(res, p["temperature"])

    # ========================================================
    # 5. 局部形变 (瘦脸、大眼、瘦鼻)
    # ========================================================
    def _apply_warp(self, image, landmarks_list, strength, warp_type):
        """统一处理局部形变逻辑，减少冗余代码"""
        if strength <= 0 or not landmarks_list: return image.copy()
        h, w = image.shape[:2]
        map_x, map_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

        for landmarks in landmarks_list:
            if warp_type == "slim_face":
                # 获取下颌角和下巴
                left_x, left_y = self.get_point(landmarks, self.left_jaw, w, h)
                right_x, right_y = self.get_point(landmarks, self.right_jaw, w, h)
                chin_x, chin_y = self.get_point(landmarks, self.chin, w, h)
                
                # 获取面中用于计算脸的宽度
                mid_left_x, _ = self.get_point(landmarks, self.left_cheek_mid, w, h)
                mid_right_x, _ = self.get_point(landmarks, self.right_cheek_mid, w, h)
                
                face_w = abs(mid_right_x - mid_left_x)
                if face_w < 20: continue
                
                # 计算推动的幅度（打折并强制限制最大幅度防穿模）
                # 强度 100% 时，移动幅度最多只占脸宽的 1.5%
                amount = face_w * 0.015 * (strength / 100.0)
                
                # 半径设置：只影响下半张脸
                r_x = face_w * 0.25
                r_y = face_w * 0.35
                
                # 左下颌：向右推（朝向下巴）
                dir_left = np.sign(chin_x - left_x)
                self._local_warp(map_x, map_y, left_x, left_y + int(r_y * 0.2), r_x, r_y, amount, "directional", dir_left)
                
                # 右下颌：向左推（朝向下巴）
                dir_right = np.sign(chin_x - right_x)
                self._local_warp(map_x, map_y, right_x, right_y + int(r_y * 0.2), r_x, r_y, amount, "directional", dir_right)

            elif warp_type == "enlarge_eyes":
                eye_strength = 0.15 * (strength / 100.0)
                for indices in [self.left_eye, self.right_eye]:
                    pts = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in indices])
                    cx, cy = (pts[:, 0].min() + pts[:, 0].max()) / 2, (pts[:, 1].min() + pts[:, 1].max()) / 2
                    ew, eh = pts[:, 0].max() - pts[:, 0].min(), pts[:, 1].max() - pts[:, 1].min()
                    if ew < 3 or eh < 2: continue
                    self._local_warp(map_x, map_y, cx, cy, ew * 1.1, eh * 1.4, eye_strength, "enlarge")

            elif warp_type == "slim_nose":
                left_x, left_y = self.get_point(landmarks, self.nose_left, w, h)
                right_x, _ = self.get_point(landmarks, self.nose_right, w, h)
                cx, cy = self.get_point(landmarks, self.nose_tip, w, h)
                nose_w = abs(right_x - left_x)
                if nose_w < 5: continue
                self._local_warp(map_x, map_y, cx, cy, nose_w * 1.5, nose_w * 1.8, 0.25 * (strength / 100.0), "shrink")

        return cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    def _local_warp(self, map_x, map_y, cx, cy, rx, ry, strength, mode, direction=0):
        h, w = map_x.shape
        
        # 加上安全限制，防止半径为负数或0
        if rx <= 1 or ry <= 1: 
            return
        
        # 限制最大形变幅度
        strength = min(strength, 0.25)
        
        # 计算边界并强行加上安全截断
        x1 = max(0, min(w - 1, int(cx - rx)))
        x2 = max(0, min(w, int(cx + rx + 1)))
        y1 = max(0, min(h - 1, int(cy - ry)))
        y2 = max(0, min(h, int(cy + ry + 1)))
        
        # 如果截断后 x1 大于等于 x2，或者 y1 大于等于 y2，直接返回，不报错
        if x1 >= x2 or y1 >= y2: 
            return

        # 接下来的逻辑完全不变
        yy, xx = np.mgrid[y1:y2, x1:x2]
        dx, dy = (xx - cx) / rx, (yy - cy) / ry
        falloff = np.maximum(0, 1 - (dx**2 + dy**2))**2

        if mode == "enlarge":
            offset_x, offset_y = (cx - xx) * strength * falloff, (cy - yy) * strength * falloff
        elif mode == "shrink":
            offset_x, offset_y = (xx - cx) * strength * falloff, np.zeros_like(xx)
        elif mode == "directional":
            offset_x, offset_y = -direction * strength * falloff, np.zeros_like(xx)
        else:
            return

        map_x[y1:y2, x1:x2] += offset_x.astype(np.float32)
        map_y[y1:y2, x1:x2] += offset_y.astype(np.float32)

    # ========================================================
    # 6. 完整美颜流程
    # ========================================================
    def process(
        self, image, smooth_strength=40, white_strength=30, brightness=0,
        contrast=100, style="自然系", face_slim_strength=0, eye_enlarge_strength=0, nose_slim_strength=0
    ):
        original = image.copy()
        landmarks_list = self.detect_faces(original)

        result = self.smooth_skin(original, smooth_strength, landmarks_list)
        result = self.whitening(result, white_strength)
        result = self.adjust_light(result, brightness, contrast)
        result = self.apply_filter(result, style)
        
        result = self._apply_warp(result, landmarks_list, face_slim_strength, "slim_face")
        result = self._apply_warp(result, landmarks_list, eye_enlarge_strength, "enlarge_eyes")
        result = self._apply_warp(result, landmarks_list, nose_slim_strength, "slim_nose")

        return result, len(landmarks_list)
