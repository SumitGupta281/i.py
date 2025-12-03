import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.title("Image Processing App (OpenCV + PIL)")
st.write("Upload an image and see all processing outputs.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

def convert_opencv_to_streamlit(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

if uploaded_file is not None:
    # Read using PIL
    img_pil = Image.open(uploaded_file)

    # Convert PIL → CV2
    img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    st.subheader("Original Image")
    st.image(img_pil)

    # Grayscale OpenCV
    gray_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    st.subheader("Grayscale (OpenCV)")
    st.image(gray_cv, clamp=True)

    # Grayscale PIL
    gray_pil = img_pil.convert("L")
    st.subheader("Grayscale (PIL)")
    st.image(gray_pil)

    # Height, Width, Channels
    h, w = img_pil.size
    st.write(f"**Height:** {img_cv.shape[0]}")
    st.write(f"**Width:** {img_cv.shape[1]}")
    st.write(f"**Channels:** {img_cv.shape[2]}")

    # Rotations
    st.subheader("Rotations")
    rot_90 = cv2.rotate(img_cv, cv2.ROTATE_90_CLOCKWISE)
    rot_180 = cv2.rotate(img_cv, cv2.ROTATE_180)
    rot_270 = cv2.rotate(img_cv, cv2.ROTATE_90_COUNTERCLOCKWISE)

    st.image([convert_opencv_to_streamlit(rot_90),
              convert_opencv_to_streamlit(rot_180),
              convert_opencv_to_streamlit(rot_270)],
             caption=["90°", "180°", "270°"])

    # Mirror
    mirror = cv2.flip(img_cv, 1)
    st.subheader("Mirrored Image")
    st.image(convert_opencv_to_streamlit(mirror))

    # Thresholding
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)
    st.subheader("Threshold Image")
    st.image(thresh)

    # Contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected = img_cv.copy()
    cv2.drawContours(detected, contours, -1, (0, 255, 0), 3)
    st.subheader("Object Detection")
    st.image(convert_opencv_to_streamlit(detected))

    # Vertical Cut
    vertical_cut = img_cv[:, :img_cv.shape[1] // 2]
    st.subheader("Vertical Cut (Left Half)")
    st.image(convert_opencv_to_streamlit(vertical_cut))

    # Horizontal Cut
    horizontal_cut = img_cv[:img_cv.shape[0] // 2, :]
    st.subheader("Horizontal Cut (Top Half)")
    st.image(convert_opencv_to_streamlit(horizontal_cut))

    # 4 × 4 Grid Blocks
    st.subheader("4 × 4 Grid Blocks")
    h, w, _ = img_cv.shape
    grid_h, grid_w = 4, 4
    block_h, block_w = h // grid_h, w // grid_w

    for i in range(grid_h):
        cols = []
        for j in range(grid_w):
            block = img_cv[i*block_h:(i+1)*block_h, j*block_w:(j+1)*block_w]
            cols.append(convert_opencv_to_streamlit(block))
        st.image(cols, width=150)
