import os
import json
import zipfile
import urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import models as tvmodels, transforms
import streamlit as st

st.set_page_config(page_title="So sánh ResNet18 & CNN", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HANDOVER_ZIP = os.path.join(BASE_DIR, "ResNet18_BanGiao_Nguoi4.zip")
HANDOVER_DIR = os.path.join(BASE_DIR, "ban_giao")
CNN_WEIGHTS = os.path.join(BASE_DIR, "cnn.pt")

ZIP_URL = "https://github.com/xhuy64686-hub/handwriting-demo/releases/download/v1.0/ResNet18_BanGiao_Nguoi4.zip"

@st.cache_resource
def load_all_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(HANDOVER_ZIP):
        urllib.request.urlretrieve(ZIP_URL, HANDOVER_ZIP)

    if not os.path.exists(os.path.join(HANDOVER_DIR, "config.json")):
        with zipfile.ZipFile(HANDOVER_ZIP, "r") as zf:
            zf.extractall(HANDOVER_DIR)

    with open(os.path.join(HANDOVER_DIR, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)

    classes, MEAN, STD, IMG = cfg["classes"], cfg["mean"], cfg["std"], cfg["size"]

    def block(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1),
            nn.BatchNorm2d(cout),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

    def build_cnn(n):
        return nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128), block(128, 256),
            nn.Flatten(),
            nn.Linear(4096, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, n)
        )

    def build_resnet(n):
        net = tvmodels.resnet18(weights=None)
        net.fc = nn.Linear(net.fc.in_features, n)
        return net

    models = {}
    rn = build_resnet(len(classes))
    rn.load_state_dict(torch.load(os.path.join(HANDOVER_DIR, "resnet18_final.pt"), map_location="cpu", weights_only=True))
    models["ResNet18"] = rn.to(device).eval()

    if os.path.exists(CNN_WEIGHTS):
        cn = build_cnn(len(classes))
        ckpt = torch.load(CNN_WEIGHTS, map_location="cpu", weights_only=True)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        cn.load_state_dict(state_dict)
        models["CNN tự xây"] = cn.to(device).eval()

    preprocess = transforms.Compose([
        transforms.Resize((IMG, IMG)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])
    return models, classes, preprocess, device, IMG

def clean_and_center_handwriting(pil_img, auto_invert=True):
    """Chuẩn hóa ảnh chụp giấy về đúng định dạng dataset: nền đen tuyền (0), nét trắng (255), căn giữa khung vuông."""
    gray = np.array(pil_img.convert("L"), dtype=np.uint8)

    # 1. Tính ngưỡng Otsu để tách sạch nền giấy và nét bút
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    total = gray.size
    sum_total = np.dot(np.arange(256), hist)
    sum_b, w_b, max_var, thresh = 0.0, 0, 0.0, 127
    for i in range(256):
        w_b += hist[i]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += i * hist[i]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > max_var:
            max_var = var_between
            thresh = i

    # Nếu nền sáng (giấy trắng) -> nét bút tối hơn ngưỡng; nếu nền tối sẵn -> nét bút sáng hơn ngưỡng
    if auto_invert and np.median(gray) > 127:
        binary = np.where(gray < thresh, 255, 0).astype(np.uint8)
    else:
        binary = np.where(gray > thresh, 255, 0).astype(np.uint8)

    # 2. Cắt sát vùng có nét chữ (bounding box) và thêm lề đệm (padding) 20% để không bị méo tỉ lệ
    ys, xs = np.where(binary > 0)
    if len(xs) > 0 and len(ys) > 0:
        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()
        crop = binary[y1:y2+1, x1:x2+1]
        h, w = crop.shape
        side = int(max(h, w) * 1.35)
        canvas = np.zeros((side, side), dtype=np.uint8)
        y_off = (side - h) // 2
        x_off = (side - w) // 2
        canvas[y_off:y_off+h, x_off:x_off+w] = crop
    else:
        canvas = binary

    return Image.fromarray(canvas).convert("RGB")

models, classes, preprocess, device, IMG = load_all_models()

st.title("🔍 Hệ Thống Nhận Diện & So Sánh: ResNet18 vs CNN Tự Xây")
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.subheader("📥 Tải ảnh từ dataset")
    uploaded_file = st.file_uploader("Kéo thả hoặc chọn file ảnh (PNG, JPG)", type=["png", "jpg", "jpeg"])
    auto_clean = st.checkbox("Tự động tách nền giấy & căn giữa nét chữ (khuyên dùng cho ảnh chụp)", value=True)

with col_right:
    st.subheader("📊 Kết quả & Tỉ lệ dự đoán")
    if uploaded_file is not None:
        raw_img = Image.open(uploaded_file).convert("RGB")
        processed_img = clean_and_center_handwriting(raw_img, auto_invert=True) if auto_clean else raw_img

        with col_left:
            c1, c2 = st.columns(2)
            with c1:
                st.image(raw_img, caption="Ảnh gốc tải lên", use_container_width=True)
            with c2:
                st.image(processed_img.resize((IMG, IMG)), caption=f"Ảnh đưa vào model ({IMG}x{IMG})", use_container_width=True)

        tensor = preprocess(processed_img).unsqueeze(0).to(device)
        with torch.no_grad():
            for model_name, net in models.items():
                st.markdown(f"### {model_name}")
                probs = F.softmax(net(tensor), dim=1)[0]
                top_probs, top_idxs = torch.topk(probs, k=min(5, len(classes)))
                for prob, idx in zip(top_probs, top_idxs):
                    pct = float(prob.item())
                    st.write(f"**{classes[idx.item()]}** — `{pct*100:.2f}%`")
                    st.progress(pct)
    else:
        st.info("Hãy kéo thả một ảnh vào khung bên trái để xem kết quả so sánh.")
