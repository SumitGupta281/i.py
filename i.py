# app.py
import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps, ExifTags, ImageDraw, ImageFont
import io
import zipfile
import datetime
import os

# -----------------------
# Page config & styles
# -----------------------
st.set_page_config(page_title="Pro Image Processing Toolkit", page_icon="🖼️", layout="wide")
st.markdown(
    """
    <style>
    /* Card-like containers */
    .stApp { background-color: #f7f9fb; }
    .card { padding: 0.75rem; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.06); background:white; margin-bottom:10px; }
    </style>
    """, unsafe_allow_html=True
)

# -----------------------
# Helpers & caching
# -----------------------
def pil_to_cv(img_pil: Image.Image):
    arr = np.array(img_pil)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def cv_to_pil(cv_img: np.ndarray):
    rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

def ensure_rgb_pil(pil_img):
    if pil_img.mode != "RGB":
        return pil_img.convert("RGB")
    return pil_img

@st.cache_data
def load_pil_image(file) -> Image.Image:
    img = Image.open(file)
    img = ensure_rgb_pil(img)
    return img

def auto_resize_cv(cv_img, max_dim=1200):
    h, w = cv_img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        return cv2.resize(cv_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv_img

def to_bytes_io(pil_img: Image.Image, fmt="PNG"):
    bio = io.BytesIO()
    pil_img.save(bio, format=fmt)
    bio.seek(0)
    return bio

def pil_exif_info(pil_img: Image.Image):
    try:
        exif_raw = pil_img._getexif()
        if not exif_raw:
            return {}
        exif = {}
        for tag, val in exif_raw.items():
            name = ExifTags.TAGS.get(tag, tag)
            exif[name] = val
        return exif
    except Exception:
        return {}

# -----------------------
# Image operations
# -----------------------
def grayscale_cv(cv_img):
    return cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

def mirror_cv(cv_img):
    return cv2.flip(cv_img, 1)

def rotate_cv(cv_img, angle):
    (h, w) = cv_img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(cv_img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return rotated

def threshold_cv(cv_img, th=120, inv=False):
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    if inv:
        _, t = cv2.threshold(gray, th, 255, cv2.THRESH_BINARY_INV)
    else:
        _, t = cv2.threshold(gray, th, 255, cv2.THRESH_BINARY)
    return t

def contours_cv(cv_img, thresh_img=None):
    if thresh_img is None:
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        _, thresh_img = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)
    cnts, _ = cv2.findContours(thresh_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = cv_img.copy()
    cv2.drawContours(out, cnts, -1, (0,255,0), 2)
    return out, cnts

def grid_blocks(cv_img, gx, gy):
    h, w = cv_img.shape[:2]
    bh = h // gx
    bw = w // gy
    blocks = []
    for i in range(gx):
        row = []
        for j in range(gy):
            block = cv_img[i*bh:(i+1)*bh, j*bw:(j+1)*bw]
            row.append(block.copy())
        blocks.append(row)
    return blocks

def cartoonify(cv_img, downscale=2, bilateral_iters=7):
    img_color = cv_img.copy()
    for _ in range(downscale):
        img_color = cv2.pyrDown(img_color)
    for _ in range(bilateral_iters):
        img_color = cv2.bilateralFilter(img_color, d=9, sigmaColor=9, sigmaSpace=7)
    for _ in range(downscale):
        img_color = cv2.pyrUp(img_color)
    img_gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    img_blur = cv2.medianBlur(img_gray, 7)
    edges = cv2.adaptiveThreshold(img_blur,255,cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY,9,2)
    edges_col = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    cartoon = cv2.bitwise_and(img_color, edges_col)
    return cartoon

def pencil_sketch(cv_img):
    gray, sketch = cv2.pencilSketch(cv_img, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
    return sketch

def upscale_cv(cv_img, scale=2, method=cv2.INTER_CUBIC):
    h, w = cv_img.shape[:2]
    return cv2.resize(cv_img, (w*scale, h*scale), interpolation=method)

def faux_colorize(cv_img):
    # produce a colorful false-color from grayscale using COLORMAP
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    colored = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    return colored

def remove_background_by_color(cv_img, lower_rgb, upper_rgb):
    # expects RGB ranges [0,255], convert to BGR for opencv mask
    lower = np.array([lower_rgb[2], lower_rgb[1], lower_rgb[0]])
    upper = np.array([upper_rgb[2], upper_rgb[1], upper_rgb[0]])
    hsv = cv2.cvtColor(cv_img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, cv2.cvtColor(np.uint8([[lower]]), cv2.COLOR_BGR2HSV)[0][0],
                             cv2.cvtColor(np.uint8([[upper]]), cv2.COLOR_BGR2HSV)[0][0])
    mask_inv = cv2.bitwise_not(mask)
    fg = cv2.bitwise_and(cv_img, cv_img, mask=mask_inv)
    # convert masked areas to transparent when returning PIL
    b,g,r = cv2.split(fg)
    alpha = mask_inv
    rgba = cv2.merge([b,g,r,alpha])
    return rgba  # BGRA (may be used via PIL)

def face_detect_cv(cv_img):
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))
    out = cv_img.copy()
    for (x,y,w,h) in faces:
        cv2.rectangle(out, (x,y), (x+w, y+h), (0,255,0), 2)
    return out, faces

def apply_filter(cv_img, filter_name, ksize=5):
    if filter_name == "gaussian":
        return cv2.GaussianBlur(cv_img, (ksize,ksize), 0)
    if filter_name == "median":
        return cv2.medianBlur(cv_img, ksize)
    if filter_name == "bilateral":
        return cv2.bilateralFilter(cv_img, d=ksize, sigmaColor=75, sigmaSpace=75)
    if filter_name == "sharpen":
        kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
        return cv2.filter2D(cv_img, -1, kernel)
    if filter_name == "edge_canny":
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    if filter_name == "emboss":
        kernel = np.array([[-2,-1,0],[-1,1,1],[0,1,2]])
        emb = cv2.filter2D(cv_img, -1, kernel) + 128
        return emb
    return cv_img

# Overlay text & rectangle (PIL easier)
def overlay_text_rect(pil_img, text=None, rect=None, rect_color=(255,0,0), text_pos=(10,10), text_size=32):
    img = pil_img.convert("RGBA")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", text_size)
    except:
        font = ImageFont.load_default()
    if rect:
        draw.rectangle(rect, outline=rect_color, width=3)
    if text:
        draw.text(text_pos, text, fill=rect_color+(255,), font=font)
    return img

# -----------------------
# Sidebar - controls
# -----------------------
st.sidebar.title("⚙️ Pro Controls")
st.sidebar.caption("Choose features to include in the processing pipeline")

# File upload (batch)
uploaded_files = st.sidebar.file_uploader("Upload one or more images", accept_multiple_files=True, type=["jpg","jpeg","png"])

# Global options
max_dim = st.sidebar.slider("Max resize dimension (px)", min_value=400, max_value=2000, value=1200, step=100)
do_autoresize = st.sidebar.checkbox("Auto resize large images", value=True)

# Basic toggles
with st.sidebar.expander("🎨 Basic Ops"):
    do_grayscale = st.checkbox("Grayscale")
    do_mirror = st.checkbox("Mirror")
    do_rotate = st.checkbox("Rotate")
    rotate_angle = st.slider("Rotation angle (deg)", min_value=0, max_value=360, value=90) if do_rotate else None

with st.sidebar.expander("🔢 Grid & Cuts"):
    do_vcut = st.checkbox("Left half cut")
    do_hcut = st.checkbox("Top half cut")
    do_grid = st.checkbox("Grid cut")
    grid_size = st.selectbox("Grid size", options=["2x2","3x3","4x4"]) if do_grid else None

with st.sidebar.expander("🔍 Segmentation / Contours"):
    do_threshold = st.checkbox("Binary threshold")
    threshold_val = st.slider("Threshold value", 0, 255, 120) if do_threshold else None
    do_contours = st.checkbox("Contour detection")

with st.sidebar.expander("🎛️ Filters & Effects"):
    enable_cartoon = st.checkbox("Cartoonify")
    enable_sketch = st.checkbox("Pencil sketch")
    enable_upscale = st.checkbox("Upscale (x2)")
    enable_faux_color = st.checkbox("Faux Colorize")
    filter_choice = st.selectbox("Select filter", options=["none","gaussian","median","bilateral","sharpen","edge_canny","emboss"])

with st.sidebar.expander("🧠 AI-like & Extras"):
    enable_bg_remove = st.checkbox("Background removal by color (green-screen style)")
    if enable_bg_remove:
        st.write("Pick a color range to remove (HSV approximations):")
        lower_r = st.slider("Lower Hue", 0, 179, 35)
        upper_r = st.slider("Upper Hue", 0, 179, 85)
        lower_s = st.slider("Lower Sat", 0, 255, 30)
        upper_s = st.slider("Upper Sat", 0, 255, 255)
        lower_v = st.slider("Lower Val", 0, 255, 30)
        upper_v = st.slider("Upper Val", 0, 255, 255)
    enable_face = st.checkbox("Face detection")

with st.sidebar.expander("✍️ Drawing & Output"):
    add_text = st.checkbox("Overlay text")
    if add_text:
        overlay_text_val = st.text_input("Text to overlay", value="Sample text")
        overlay_text_size = st.slider("Text size", 12, 72, 28)
    add_rect = st.checkbox("Overlay rectangle")
    if add_rect:
        rect_x = st.number_input("Rect x", value=10, format="%d")
        rect_y = st.number_input("Rect y", value=10, format="%d")
        rect_w = st.number_input("Rect width", value=100, format="%d")
        rect_h = st.number_input("Rect height", value=100, format="%d")
    download_all = st.checkbox("Show 'Download all as ZIP' option", value=True)

# Blend slider for before/after comparison
st.sidebar.markdown("---")
blend_mode = st.sidebar.checkbox("Enable Before/After blend slider")
blend_alpha = 0.5
if blend_mode:
    blend_alpha = st.sidebar.slider("Blend alpha (before -> after)", 0.0, 1.0, 0.5)

# -----------------------
# Main layout & processing
# -----------------------
st.title("🖼️ Pro Image Processing Toolkit")
st.markdown("Upload images on the left. Choose processing options in the sidebar. This demo uses classical CV techniques as fast approximations of advanced features.")

if not uploaded_files:
    st.info("Upload one or more images in the sidebar to get started. Single-image mode supported too.")
    st.stop()

# Container for results
processed_images_for_zip = []

cols = st.columns(2)
left_col = cols[0]
right_col = cols[1]

for file in uploaded_files:
    with st.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write(f"### 📁 {file.name}")
        pil = load_pil_image(file)
        pil_disp = pil.copy()
        cv = pil_to_cv(pil)
        if do_autoresize:
            cv = auto_resize_cv(cv, max_dim=max_dim)
            pil_disp = cv_to_pil(cv)

        st.write("**Original**")
        st.image(pil_disp, use_column_width=True)

        # PROCESS: apply selected operations (only when chosen)
        processed = cv.copy()
        steps_taken = []

        # grayscale
        if do_grayscale:
            g = grayscale_cv(processed)
            processed = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            steps_taken.append("grayscale")

        # mirror
        if do_mirror:
            processed = mirror_cv(processed)
            steps_taken.append("mirror")

        # rotate
        if do_rotate:
            processed = rotate_cv(processed, rotate_angle)
            steps_taken.append(f"rotated_{rotate_angle}")

        # filters
        if filter_choice and filter_choice != "none":
            processed = apply_filter(processed, filter_choice, ksize=5)
            steps_taken.append(f"filter_{filter_choice}")

        # threshold & contours
        threshold_img = None
        if do_threshold:
            threshold_img = threshold_cv(processed, th=threshold_val, inv=False)
            steps_taken.append("threshold")
        if do_contours:
            contoured, cnts = contours_cv(processed, thresh_img=threshold_img)
            processed = contoured
            steps_taken.append("contours")

        # cartoon
        if enable_cartoon:
            processed = cartoonify(processed)
            steps_taken.append("cartoon")

        # sketch
        if enable_sketch:
            processed = pencil_sketch(processed)
            processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
            steps_taken.append("sketch")

        # upscaling
        if enable_upscale:
            processed = upscale_cv(processed, scale=2)
            steps_taken.append("upscaled_x2")

        # faux colorize
        if enable_faux_color:
            processed = faux_colorize(processed)
            steps_taken.append("faux_colorize")

        # bg removal by color (HSV slider)
        bg_removed_pil = None
        if enable_bg_remove:
            # Build HSV lower/upper from sliders; but our helper expects RGB ranges, so we craft approximate RGB
            # We'll create a mask directly using HSV bounds chosen by user
            hsv = cv2.cvtColor(processed, cv2.COLOR_BGR2HSV)
            lower = np.array([lower_r, lower_s, lower_v])
            upper = np.array([upper_r, upper_s, upper_v])
            mask = cv2.inRange(hsv, lower, upper)
            mask_inv = cv2.bitwise_not(mask)
            fg = cv2.bitwise_and(processed, processed, mask=mask_inv)
            # convert to RGBA for transparency
            b,g,r = cv2.split(fg)
            alpha = mask_inv
            rgba = cv2.merge([r,g,b,alpha])  # RGB + alpha
            bg_removed_pil = Image.fromarray(rgba)
            steps_taken.append("bg_removed_by_color")

        # face detection
        face_detected_pil = None
        if enable_face:
            fd_out, faces = face_detect_cv(processed)
            processed = fd_out
            steps_taken.append(f"face_detect_{len(faces)}")

        # grid & cuts
        grid_blocks_pil = None
        if do_grid:
            gx, gy = map(int, grid_size.split("x"))
            blocks = grid_blocks(processed, gx, gy)
            grid_blocks_pil = [[cv_to_pil(block) for block in row] for row in blocks]
            steps_taken.append(f"grid_{grid_size}")

        if do_vcut:
            w = processed.shape[1]
            left_half = processed[:, :w//2]
            left_half_pil = cv_to_pil(left_half)
            steps_taken.append("left_half")

        if do_hcut:
            h = processed.shape[0]
            top_half = processed[:h//2, :]
            top_half_pil = cv_to_pil(top_half)
            steps_taken.append("top_half")

        # overlay text & rectangle using PIL
        final_pil = cv_to_pil(processed)
        if add_rect:
            rect = (rect_x, rect_y, rect_x + rect_w, rect_y + rect_h)
        else:
            rect = None
        if add_text or add_rect:
            final_pil = overlay_text_rect(final_pil, text=overlay_text_val if add_text else None,
                                          rect=rect if add_rect else None,
                                          rect_color=(255,0,0),
                                          text_pos=(10,10),
                                          text_size=overlay_text_size if add_text else 24)
            steps_taken.append("overlay")

        # Prepare side by side / blend
        col1, col2 = st.columns([1,1])
        with col1:
            st.subheader("Before")
            st.image(pil_disp, use_column_width=True)
        with col2:
            st.subheader("After")
            st.image(final_pil, use_column_width=True)

        # Blend slider mode (alpha blend)
        if blend_mode:
            a = blend_alpha
            before_cv = pil_to_cv(pil_disp)
            after_cv = pil_to_cv(final_pil)
            # resize to same size
            if before_cv.shape[:2] != after_cv.shape[:2]:
                after_cv = cv2.resize(after_cv, (before_cv.shape[1], before_cv.shape[0]))
            blended = cv2.addWeighted(before_cv, 1 - a, after_cv, a, 0)
            st.subheader("Blend Preview")
            st.image(cv_to_pil(blended), use_column_width=True)

        # Face detection output display
        if enable_face:
            st.write(f"Detected faces: {len(faces)}")

        # Grid display for blocks
        if grid_blocks_pil:
            st.subheader("Grid Blocks")
            for row in grid_blocks_pil:
                st.image(row, width=150)

        # Left / Top halves
        if do_vcut:
            st.subheader("Left Half")
            st.image(left_half_pil, use_column_width=False)

        if do_hcut:
            st.subheader("Top Half")
            st.image(top_half_pil, use_column_width=False)

        # Background removed preview
        if bg_removed_pil:
            st.subheader("Background Removed (approx)")
            # bg_removed_pil is RGBA
            st.image(bg_removed_pil, use_column_width=True)

        # Download single output button
        out_io = to_bytes_io(final_pil, fmt="PNG")
        out_name = f"{os.path.splitext(file.name)[0]}_processed.png"
        st.download_button(label="Download processed image", data=out_io, file_name=out_name, mime="image/png")

        # Add to zip list
        if download_all:
            processed_images_for_zip.append((out_name, out_io.read()))  # bytes

        # EXIF viewer
        exif = pil_exif_info(pil)
        if exif:
            with st.expander("EXIF metadata"):
                for k, v in exif.items():
                    st.write(f"**{k}**: {v}")

        st.write("**Pipeline steps:** " + ", ".join(steps_taken))
        st.markdown('</div>', unsafe_allow_html=True)

# ZIP download if requested
if download_all and processed_images_for_zip:
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "a", zipfile.ZIP_DEFLATED, False) as zf:
        for name, data in processed_images_for_zip:
            zf.writestr(name, data)
    zip_buffer.seek(0)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    st.download_button("Download all processed images as ZIP", data=zip_buffer, file_name=f"processed_images_{stamp}.zip", mime="application/zip")

st.success("Done — your pro app is ready! 🎉")

