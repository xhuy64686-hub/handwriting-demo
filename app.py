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

# Thay đường link GitHub Release bạn vừa copy vào đây (nếu tag khác v1.0):
ZIP_URL = "import os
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

# Thay đường link GitHub Release bạn vừa copy vào đây (nếu tag khác v1.0):
ZIP_URL = "https://github.com/xhuy64686-hub/handwriting-demo/releases/download/v1.0/ResNet18_BanGiao_Nguoi4.zip"

@st.cache_resource
def load_all_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Tự động tải file zip từ GitHub Release về server
    if not os.path.exists(HANDOVER_ZIP):
        urllib.request.urlretrieve(ZIP_URL, HANDOVER_ZIP)

    # Giải nén gói bàn giao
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
        transforms.Normalize(mean=MEAN"

@st.cache_resource
def load_all_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Tự động tải file zip từ GitHub Release về server
    if not os.path.exists(HANDOVER_ZIP):
        urllib.request.urlretrieve(ZIP_URL, HANDOVER_ZIP)

    # Giải nén gói bàn giao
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
        transforms.Normalize(mean=MEAN
