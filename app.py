import os
import json
import zipfile
import gdown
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

# Thay ID file ResNet18_BanGiao_Nguoi4.zip trên Google Drive của bạn vào đây:
DRIVE_FILE_ID = "DAN_ID_GOOGLE_DRIVE_CUA_BAN_VAO_DAY"

@st.cache_resource
def load_all_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Tự động tải file zip từ Google Drive nếu chưa có trên server
    if not os.path.exists(HANDOVER_ZIP):
        url = f"https://drive.google.com/uc?id={DRIVE_FILE_ID}"
        gdown.download(url, HANDOVER_ZIP, quiet=False)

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
    return models, classes, preprocess, device

models, classes, preprocess, device = load_all_models()

st.title("🔍 Hệ Thống Nhận Diện & So Sánh: ResNet18 vs CNN Tự Xây")
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.subheader("📥 Tải ảnh từ dataset")
    uploaded_file = st.file_uploader("Kéo thả hoặc chọn file ảnh (PNG, JPG)", type=["png", "jpg", "jpeg"])
    auto_invert = st.checkbox("Tự động đảo màu nếu ảnh nền trắng", value=True)

with col_right:
    st.subheader("📊 Kết quả & Tỉ lệ dự đoán")
    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert("RGB")
        with col_left:
            st.image(img, caption="Ảnh đầu vào", width=260)

        if auto_invert and np.array(img.convert("L")).mean() > 127:
            img = ImageOps.invert(img)

        tensor = preprocess(img).unsqueeze(0).to(device)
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
