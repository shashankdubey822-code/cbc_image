"""
model_manager.py — PyTorch MobileNetV2 classifier + Grad-CAM bounding box
for RAIL-SENSE CBC Coupler Inspection System
"""

import os
import io
import json
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision.transforms as T
import torchvision.models as models
import cv2
from PIL import Image

MODEL_PATH  = os.getenv("MODEL_PATH", "backend/coupler_model.pth")
DATASET_PATH = os.getenv("DATASET_PATH", "cbc_image/cbc_image")
IMG_SIZE    = 224
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────
class CouplerDataset(Dataset):
    CLASSES = {"normal": 0, "defect": 1}

    def __init__(self, root: str, transform=None):
        self.samples = []
        self.transform = transform
        for label, idx in self.CLASSES.items():
            folder = os.path.join(root, label)
            if not os.path.isdir(folder):
                continue
            for fname in sorted(os.listdir(folder)):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append((os.path.join(folder, fname), idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


# ─────────────────────────────────────────────────────────────
# Model builder
# ─────────────────────────────────────────────────────────────
def build_model() -> nn.Module:
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 2),
    )
    return model.to(DEVICE)


# ─────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────
def train_model(epochs: int = 30, progress_cb=None):
    train_tf = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(20),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
        T.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    dataset = CouplerDataset(DATASET_PATH, transform=train_tf)
    if len(dataset) == 0:
        raise RuntimeError(f"No images found in {DATASET_PATH}")

    # Handle class imbalance via weighted sampling
    labels = [s[1] for s in dataset.samples]
    class_count = [labels.count(0), labels.count(1)]
    weights = [1.0 / class_count[l] for l in labels]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    loader = DataLoader(dataset, batch_size=16, sampler=sampler, num_workers=0)
    model  = build_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_loss = math.inf
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        for imgs, labels_batch in loader:
            imgs, labels_batch = imgs.to(DEVICE), labels_batch.to(DEVICE)
            optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, labels_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
            correct += (out.argmax(1) == labels_batch).sum().item()
        scheduler.step()

        epoch_loss = running_loss / len(dataset)
        accuracy   = correct / len(dataset) * 100
        msg = f"Epoch {epoch}/{epochs}  loss={epoch_loss:.4f}  acc={accuracy:.1f}%"
        print(msg)
        if progress_cb:
            progress_cb(msg)

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"[Model] Training complete. Best loss: {best_loss:.4f}. Saved to {MODEL_PATH}")
    return best_loss


# ─────────────────────────────────────────────────────────────
# Inference + Grad-CAM bounding box
# ─────────────────────────────────────────────────────────────
_model_cache = None

def load_model() -> nn.Module:
    global _model_cache
    if _model_cache is not None:
        return _model_cache
    model = build_model()
    if os.path.exists(MODEL_PATH):
        state = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state)
        print(f"[Model] Loaded weights from {MODEL_PATH}")
    else:
        print("[Model] WARNING: No trained weights found. Using ImageNet pre-trained only.")
    model.eval()
    _model_cache = model
    return model


def _preprocess(pil_img: Image.Image) -> torch.Tensor:
    tf = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return tf(pil_img).unsqueeze(0).to(DEVICE)


def _grad_cam_bbox(model: nn.Module, tensor: torch.Tensor,
                   orig_w: int, orig_h: int) -> dict | None:
    """
    Compute Grad-CAM on MobileNetV2's last conv layer and return a
    bounding box dict {ymin, xmin, ymax, xmax} in original image pixels.
    """
    gradients = []
    activations = []

    # Hook on last conv layer of MobileNetV2 features
    target_layer = model.features[-1]

    def fwd_hook(module, inp, out):
        activations.append(out.detach())

    def bwd_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    fwd_h = target_layer.register_forward_hook(fwd_hook)
    bwd_h = target_layer.register_full_backward_hook(bwd_hook)

    try:
        out = model(tensor)
        pred_class = out.argmax(1).item()
        if pred_class == 0:          # normal → no bbox
            return None

        score = out[0, 1]            # defect score
        model.zero_grad()
        score.backward()

        grads = gradients[0]         # [1, C, H, W]
        acts  = activations[0]       # [1, C, H, W]
        weights = grads.mean(dim=(2, 3), keepdim=True)   # [1, C, 1, 1]
        cam = (weights * acts).sum(dim=1).squeeze()       # [H, W]
        cam = torch.relu(cam).cpu().numpy()

        if cam.max() == 0:
            return None

        cam = cam / cam.max()
        cam_u8 = (cam * 255).astype(np.uint8)
        cam_resized = cv2.resize(cam_u8, (orig_w, orig_h))

        _, thresh = cv2.threshold(cam_resized, int(255 * 0.4), 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)

        # Add 5% padding
        pad_x = int(w * 0.05)
        pad_y = int(h * 0.05)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(orig_w, x + w + pad_x)
        y2 = min(orig_h, y + h + pad_y)

        return {"xmin": x1, "ymin": y1, "xmax": x2, "ymax": y2}

    finally:
        fwd_h.remove()
        bwd_h.remove()


def _opencv_features(pil_img: Image.Image) -> dict:
    """Extract rust level and edge anomaly count using OpenCV."""
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # Rust = brownish-orange hue in HSV
    lower_rust = np.array([5, 50, 50])
    upper_rust = np.array([20, 255, 200])
    rust_mask = cv2.inRange(hsv, lower_rust, upper_rust)
    rust_level = float(rust_mask.sum()) / (img_bgr.shape[0] * img_bgr.shape[1] * 255)

    # Edge anomaly density (Canny)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edge_density = float(edges.sum()) / (edges.shape[0] * edges.shape[1] * 255)

    return {
        "rust_level": round(rust_level * 100, 2),     # percentage
        "edge_density": round(edge_density * 100, 2), # percentage
        "alignment_ok": edge_density < 0.12,           # heuristic
    }


def infer(pil_img: Image.Image) -> dict:
    """
    Full inference pipeline:
    Returns {status, confidence, defect_score, bbox, rust_level,
             edge_density, alignment_ok, raw_probs}
    """
    model = load_model()
    tensor = _preprocess(pil_img)
    orig_w, orig_h = pil_img.size

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0]
        pred   = probs.argmax().item()
        defect_prob = probs[1].item()
        normal_prob = probs[0].item()

    # Grad-CAM only for defective predictions
    bbox = None
    if pred == 1:
        bbox = _grad_cam_bbox(model, tensor, orig_w, orig_h)

    # OpenCV features
    cv_feats = _opencv_features(pil_img)

    confidence = max(defect_prob, normal_prob)

    if pred == 1 and defect_prob >= 0.7:
        status = "UNFIT"
    elif pred == 1 and defect_prob >= 0.5:
        status = "MONITOR"
    else:
        status = "FIT"

    return {
        "status":        status,
        "confidence":    round(confidence * 100, 2),
        "defect_score":  round(defect_prob * 100, 2),
        "normal_score":  round(normal_prob * 100, 2),
        "bbox":          bbox,
        "rust_level":    cv_feats["rust_level"],
        "edge_density":  cv_feats["edge_density"],
        "alignment_ok":  cv_feats["alignment_ok"],
    }
