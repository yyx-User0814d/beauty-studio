import streamlit as st
import numpy as np
from PIL import Image, ImageOps
from io import BytesIO

from algorithms.beauty import FaceBeauty
from algorithms.makeup import MakeupRenderer
from algorithms.skin_segmentation import SkinSegmentation

# ============================================================
# 1. 页面配置与样式
# ============================================================
st.set_page_config(page_title="BeautyStudio", page_icon="🌸", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.stApp { background-color: #fff8fb; }
[data-testid="stSidebar"] { background-color: #f0f1f6; }
.main-title { text-align: center; font-size: 48px; font-weight: 800; color: #30313d; padding-top: 15px; }
.sub-title { text-align: center; font-size: 19px; color: #ad8298; margin-bottom: 40px; }
.stButton button, .stDownloadButton button { border-radius: 10px; }
div[data-testid="stSlider"] { padding-bottom: 5px; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# 2. 算法初始化与工具函数
# ============================================================
@st.cache_resource
def load_algos():
    return FaceBeauty(), SkinSegmentation(), MakeupRenderer()

try:
    beauty, segmenter, makeup_renderer = load_algos()
except Exception as e:
    st.error("算法初始化失败")
    st.exception(e)
    st.stop()

def prepare_image(image):
    """统一转换为 RGB, uint8, HWC 格式"""
    img = np.asarray(image.convert("RGB")) if isinstance(image, Image.Image) else np.asarray(image)
    if img.ndim == 2: img = np.stack([img]*3, axis=-1)
    if img.shape[-1] == 4: img = img[:, :, :3]
    if img.dtype != np.uint8:
        img = np.nan_to_num(img)
        if img.max() <= 1.0: img = img * 255
        img = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)

def encode_png(image):
    buf = BytesIO()
    Image.fromarray(prepare_image(image)).save(buf, format="PNG")
    return buf.getvalue()

def hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

def safe_image(img, caption):
    try: st.image(img, caption=caption, width="stretch")
    except TypeError: st.image(img, caption=caption, use_container_width=True)

# ============================================================
# 3. 页面标题
# ============================================================
st.markdown('<div class="main-title">🌸 BeautyStudio</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">AI 智能美颜 · 多风格滤镜 · 智能妆容 · 发现更美的自己</div>', unsafe_allow_html=True)
st.divider()

# ============================================================
# 4. 侧边栏设置
# ============================================================
with st.sidebar:
    st.markdown("<h1 style='text-align:center;'>✨ 美颜设置</h1>", unsafe_allow_html=True)
    st.divider()

    # 基础美颜
    st.subheader("基础美颜")
    smooth = st.slider("磨皮强度", 0, 100, 40, 5)
    white = st.slider("美白强度", 0, 100, 30, 5)
    brightness = st.slider("亮度", -50, 50, 0, 1)
    contrast = st.slider("对比度", 50, 150, 100, 5)
    st.divider()

    # 滤镜
    st.subheader("🎨 风格滤镜")
    style = st.selectbox("选择风格", ["自然系", "韩系清透", "粉嫩少女", "CCD复古", "暖阳复古", "冷调氛围"])
    st.divider()

    # 面部美化
    st.subheader("💕 面部精细美化")
    face_slim = st.slider("瘦脸强度", 0, 100, 0, 5)
    eye_enlarge = st.slider("大眼强度", 0, 100, 0, 5)
    nose_slim = st.slider("瘦鼻强度", 0, 100, 0, 5)
    st.divider()

    # 智能妆容
    st.subheader("💄 AI 智能妆容")
    st.caption("由自主训练的 MakeupNet 提供人脸区域分割")
    
    # 辅助函数：渲染一行色号按钮
    def render_color_picker(label, options, default_hex):
        st.markdown(f"**{label}**")
        if label not in st.session_state:
            st.session_state[label] = default_hex
        
        cols = st.columns(len(options))
        for i, (name, hex_code) in enumerate(options.items()):
            with cols[i]:
                btn_label = f"⭐{name}" if st.session_state[label] == hex_code else name
                if st.button(btn_label, key=f"btn_{label}_{name}", use_container_width=True):
                    st.session_state[label] = hex_code
        return st.session_state[label]

    st.markdown("---")
    # 1. 口红
    lipstick_str = st.slider("口红强度", 0, 100, 50, 5)
    lipstick_col = render_color_picker("口红颜色", {
        "豆沙": "#C8657B", "正红": "#D32F2F", "橘调": "#E65100", "吃土": "#8D6E63"
    }, "#C8657B")

    st.markdown("---")
    # 2. 眼影
    eyeshadow_str = st.slider("眼影强度", 0, 100, 40, 5)
    eyeshadow_col = render_color_picker("眼影颜色", {
        "大地": "#8D6E63", "桃花": "#F06292", "烟熏": "#5E35B1", "香槟": "#FFB74D"
    }, "#8D6E63")

    st.markdown("---")
    # 3. 腮红
    blush_str = st.slider("腮红强度", 0, 100, 35, 5)
    blush_col = render_color_picker("腮红颜色", {
        "蜜桃": "#FF8A65", "玫瑰": "#E57373", "微醺": "#BA68C8", "裸杏": "#FFB300"
    }, "#FF8A65")

    st.markdown("---")
    # 4. 眉毛
    eyebrow_str = st.slider("眉妆强度", 0, 100, 40, 5)
    eyebrow_col = render_color_picker("眉妆颜色", {
        "深棕": "#4E342E", "浅棕": "#795548", "灰黑": "#424242", "红棕": "#8D493A"
    }, "#4E342E")

    st.divider()
    st.caption("MakeupNet | 11-Class Face Parsing")
    st.caption("BeautyStudio | AI Intelligent Beauty")

# ============================================================
# 5. 主流程
# ============================================================
st.subheader("📷 上传你的人像照片")
uploaded_file = st.file_uploader("请选择一张人像照片", type=["jpg", "jpeg", "png"], help="支持 JPG、JPEG、PNG 格式")

if uploaded_file is None:
    st.info("请上传一张人像照片，开始体验智能美颜。")
    st.markdown("""
    <div style="text-align:center; padding:35px; color:#bd91a7; background:#fff0f6; border-radius:15px; margin-top:20px;">
        <h2>🌸 Welcome to BeautyStudio 🌸</h2>
        <p>让 AI 帮你发现更美的自己</p>
    </div>
    """, unsafe_allow_html=True)
else:
    try:
        original = prepare_image(ImageOps.exif_transpose(Image.open(BytesIO(uploaded_file.getvalue()))))
        st.success("图片上传成功！")

        # 第一步：基础美颜
        with st.spinner("正在进行基础 AI 美颜..."):
            result, face_count = beauty.process(
                image=original, smooth_strength=smooth, white_strength=white,
                brightness=brightness, contrast=contrast, style=style,
                face_slim_strength=face_slim, eye_enlarge_strength=eye_enlarge, nose_slim_strength=nose_slim
            )
        result = prepare_image(result)

        # 第二步：智能妆容
        makeup_enabled = any([lipstick_str > 0, eyeshadow_str > 0, blush_str > 0, eyebrow_str > 0])
        if makeup_enabled and face_count > 0:
            with st.spinner("MakeupNet 正在识别人脸区域并生成妆容..."):
                mask = segmenter.predict(result)
                result = makeup_renderer.apply_makeup(
                    original_image=result, segmentation_mask=mask,
                    lipstick=lipstick_str > 0, eyeshadow=eyeshadow_str > 0,
                    blush=blush_str > 0, eyebrow=eyebrow_str > 0,
                    colors={
                        "lipstick": hex_to_rgb(lipstick_col), "eyeshadow": hex_to_rgb(eyeshadow_col),
                        "blush": hex_to_rgb(blush_col), "eyebrow": hex_to_rgb(eyebrow_col)
                    },
                    intensities={
                        "lipstick": lipstick_str / 100.0, "eyeshadow": eyeshadow_str / 100.0,
                        "blush": blush_str / 100.0, "eyebrow": eyebrow_str / 100.0
                    }
                )
                result = prepare_image(result)
        elif makeup_enabled:
            st.warning("没有检测到人脸，已跳过智能妆容处理。")

        # 第三步：结果展示
        st.divider()
        st.subheader("🪞 美颜效果对比")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### 原始照片")
            safe_image(original, "原始照片")
        with col2:
            st.markdown("### BeautyStudio 处理结果")
            safe_image(result, f"美颜效果 - {style}")

        # 第四步：检测结果
        st.divider()
        if face_count > 0: st.success(f"成功检测到 {face_count} 张人脸")
        else: st.warning("未检测到人脸，已执行基础图像处理。")

        # 第五步：参数与数据
        with st.expander("🔍 查看当前参数与数据细节"):
            c1, c2, c3 = st.columns(3)
            c1.metric("磨皮强度", f"{smooth}%"); c2.metric("美白强度", f"{white}%"); c3.metric("亮度", brightness)
            st.write(f"对比度：{contrast} | 风格：{style}")
            st.write(f"瘦脸：{face_slim} | 大眼：{eye_enlarge} | 瘦鼻：{nose_slim}")
            st.markdown("---")
            st.write(f"口红：{lipstick_str}% | 颜色：{lipstick_col}")
            st.write(f"眼影：{eyeshadow_str}% | 颜色：{eyeshadow_col}")
            st.write(f"腮红：{blush_str}% | 颜色：{blush_col}")
            st.write(f"眉妆：{eyebrow_str}% | 颜色：{eyebrow_col}")
            st.markdown("---")
            st.write(f"原图尺寸：{original.shape} | 结果尺寸：{result.shape} | 数据类型：{result.dtype}")
            st.write(f"图片像素范围：{result.min()} ~ {result.max()}")

        # 第六步：下载
        st.divider()
        st.subheader("📥 保存你的美颜照片")
        try:
            st.download_button("⬇️ 下载美颜照片", data=encode_png(result), file_name="BeautyStudio_Result.png", mime="image/png", width="stretch")
        except TypeError:
            st.download_button("⬇️ 下载美颜照片", data=encode_png(result), file_name="BeautyStudio_Result.png", mime="image/png", use_container_width=True)

    except Exception as e:
        st.error("图片处理过程中出现错误")
        st.exception(e)

# ============================================================
# 6. 页面底部
# ============================================================
st.divider()
st.markdown("""
<div style="text-align:center; color:#99939e; padding:15px; font-size:14px;">
    🌸 BeautyStudio | AI Intelligent Beauty Application<br>Discover a more beautiful you.
</div>
""", unsafe_allow_html=True)
