import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="Image Processing App",
                   layout="wide",
                   page_icon="🖼️")

st.title("🖼️ Advanced Image Processing App")
st.write("Upload an image and choose from multiple processing options.")

# Helper
def cv_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Cache image conversion
@st.cache_data
def load_image(file):
    pil_img = Image.open(file)
    cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return pil_img, cv_img

# File Upload
uploaded_file = st.file_uploader("✨ Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    pil_img, cv_img = load_image(uploaded_file)

    st.subheader("📌 Original Image")
    st.image(pil_img, use_column_width=True)

    # SIDEBAR OPTIONS — better UI
    st.sidebar.title("⚙️ Processing Options")

    with st.sidebar.expander("🎨 Basic Operations"):
        opt_gray = st.checkbox("Grayscale")
        opt_mirror = st.checkbox("Mirror Image")

    with st.sidebar.expander("🔄 Rotation"):
        opt_rotate = st.checkbox("Rotate Image")
        if opt_rotate:
            angle = st.selectbox("Select Angle", [90, 180, 270])

    with st.sidebar.expander("🚧 Segmentation"):
        opt_threshold = st.checkbox("Thresholding")
        opt_contours = st.checkbox("Detect Contours")

    with st.sidebar.expander("✂️ Cropping"):
        opt_vcut = st.checkbox("Vertical Cut")
        opt_hcut = st.checkbox("Horizontal Cut")

    with st.sidebar.expander("🔢 Grid Cutting"):
        opt_grid = st.checkbox("Enable Grid Cutting")
        if opt_grid:
            grid = st.selectbox("Grid Size", ["2x2", "3x3", "4x4"])

    st.markdown("---")
    st.header("📤 Processed Outputs")

    # Grid for better presentation
    col1, col2 = st.columns(2)

    # Grayscale
    if opt_gray:
        with col1:
            st.subheader("🌑 Grayscale")
            gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
            st.image(gray, clamp=True, use_column_width=True)

    # Mirror
    if opt_mirror:
        with col2:
            st.subheader("🪞 Mirrored")
            mirror = cv2.flip(cv_img, 1)
            st.image(cv_to_rgb(mirror), use_column_width=True)

    # Rotation
    if opt_rotate:
        st.subheader(f"🔄 Rotated {angle}°")
        if angle == 90:
            rot = cv2.rotate(cv_img, cv2.ROTATE_90_CLOCKWISE)
        elif angle == 180:
            rot = cv2.rotate(cv_img, cv2.ROTATE_180)
        else:
            rot = cv2.rotate(cv_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        st.image(cv_to_rgb(rot), use_column_width=True)

    # Threshold
    if opt_threshold:
        st.subheader("⚫ Threshold Image")
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)
        st.image(th, use_column_width=True)

    # Contours
    if opt_contours:
        st.subheader("🟢 Object Detection")
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contoured = cv_img.copy()
        cv2.drawContours(contoured, contours, -1, (0,255,0), 3)
        st.image(cv_to_rgb(contoured), use_column_width=True)

    # Vertical Cut
    if opt_vcut:
        st.subheader("✂️ Left Half")
        w = cv_img.shape[1]
        cut = cv_img[:, :w//2]
        st.image(cv_to_rgb(cut), use_column_width=True)

    # Horizontal Cut
    if opt_hcut:
        st.subheader("✂️ Top Half")
        h = cv_img.shape[0]
        cut = cv_img[:h//2, :]
        st.image(cv_to_rgb(cut), use_column_width=True)

    # Grid
    if opt_grid:
        st.subheader("🔢 Grid Blocks")

        if grid == "2x2": gh, gw = 2, 2
        elif grid == "3x3": gh, gw = 3, 3
        else: gh, gw = 4, 4

        h, w, _ = cv_img.shape
        bh, bw = h // gh, w // gw

        for i in range(gh):
            row = []
            for j in range(gw):
                block = cv_img[i*bh:(i+1)*bh, j*bw:(j+1)*bw]
                row.append(cv_to_rgb(block))
            st.image(row, width=200)


