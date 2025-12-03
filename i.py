import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.title("Interactive Image Processing App")
st.write("Upload an image and choose the processing options.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

def cv_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

if uploaded_file is not None:
    img_pil = Image.open(uploaded_file)
    img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    st.subheader("Original Image")
    st.image(img_pil)

    st.sidebar.header("Choose Operations")

    # SIDEBAR OPTIONS
    apply_grayscale = st.sidebar.checkbox("Grayscale")
    apply_rotate = st.sidebar.checkbox("Rotate Image")
    apply_mirror = st.sidebar.checkbox("Mirror Image")
    apply_threshold = st.sidebar.checkbox("Thresholding")
    apply_contours = st.sidebar.checkbox("Object Detection (Contours)")
    apply_vertical_cut = st.sidebar.checkbox("Vertical Cut (Left Half)")
    apply_horizontal_cut = st.sidebar.checkbox("Horizontal Cut (Top Half)")
    apply_grid = st.sidebar.checkbox("Grid Cut")

    # Rotation angle
    if apply_rotate:
        angle = st.sidebar.selectbox("Select Rotation Angle", [90, 180, 270])

    # Grid size
    if apply_grid:
        grid_size = st.sidebar.selectbox("Select Grid Size", ["2x2", "3x3", "4x4"])

    st.write("---")

    # OPERATIONS OUTPUT
    if apply_grayscale:
        st.subheader("Grayscale")
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        st.image(gray, clamp=True)

    if apply_rotate:
        st.subheader(f"Rotated {angle}°")
        if angle == 90:
            rot = cv2.rotate(img_cv, cv2.ROTATE_90_CLOCKWISE)
        elif angle == 180:
            rot = cv2.rotate(img_cv, cv2.ROTATE_180)
        else:
            rot = cv2.rotate(img_cv, cv2.ROTATE_90_COUNTERCLOCKWISE)
        st.image(cv_to_rgb(rot))

    if apply_mirror:
        st.subheader("Mirrored Image")
        mirror = cv2.flip(img_cv, 1)
        st.image(cv_to_rgb(mirror))

    if apply_threshold:
        st.subheader("Threshold Image")
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)
        st.image(thresh)

    if apply_contours:
        st.subheader("Object Detection (Contours)")
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contoured = img_cv.copy()
        cv2.drawContours(contoured, contours, -1, (0, 255, 0), 3)
        st.image(cv_to_rgb(contoured))

    if apply_vertical_cut:
        st.subheader("Vertical Cut (Left Half)")
        w = img_cv.shape[1]
        cut = img_cv[:, :w//2]
        st.image(cv_to_rgb(cut))

    if apply_horizontal_cut:
        st.subheader("Horizontal Cut (Top Half)")
        h = img_cv.shape[0]
        cut = img_cv[:h//2, :]
        st.image(cv_to_rgb(cut))

    if apply_grid:
        st.subheader("Grid Blocks")

        if grid_size == "2x2":
            gh, gw = 2, 2
        elif grid_size == "3x3":
            gh, gw = 3, 3
        else:
            gh, gw = 4, 4

        h, w, _ = img_cv.shape
        block_h = h // gh
        block_w = w // gw

        for i in range(gh):
            row_imgs = []
            for j in range(gw):
                block = img_cv[i*block_h:(i+1)*block_h,
                               j*block_w:(j+1)*block_w]
                row_imgs.append(cv_to_rgb(block))

            st.image(row_imgs, width=150)

