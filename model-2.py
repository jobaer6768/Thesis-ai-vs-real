# =============================================================================
# model-2.py
# Hybrid AI-Generated vs. Real Image Detection
# Approach: EfficientNet-B0 (DL) + ELA/FFT (Image Processing) + Grad-CAM++ (XAI)
# Author: Thesis Project
# =============================================================================

import os
import io
import copy
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from PIL import Image
import cv2

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
import timm

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve
)

from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# =============================================================================
# CONFIG — edit these values if you change folder names or hyperparameters
# =============================================================================
CONFIG = {
    "data_dir":     "./data-1",
    "output_dir":   "./output",
    "model_path":   "model_2.pth",
    "img_size":     224,
    "batch_size":   32,
    "epochs":       10,
    "lr":           1e-4,
    "weight_decay": 1e-5,
    "val_split":    0.2,       # 20% of train → validation
    "seed":         42,
    # Label convention (must match HuggingFace dataset description)
    "label_map":    {"Real": 0, "AI": 1},   # Real=0, Fake/AI=1
    "class_names":  ["Real", "AI Generated"],
}

os.makedirs(CONFIG["output_dir"], exist_ok=True)
torch.manual_seed(CONFIG["seed"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# =============================================================================
# A. CUSTOM DATASET CLASS
# Reads images from data-1/train/{AI,Real} and data-1/test/{AI,Real}
# =============================================================================
class AIvsRealDataset(Dataset):
    """
    Custom PyTorch Dataset.
    Expects folder structure:
        root/
          AI/   → images (label = 1)
          Real/ → images (label = 0)
    """
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.samples = []   # list of (filepath, label)

        for class_name, label in CONFIG["label_map"].items():
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                print(f"[Warning] Folder not found: {class_dir}")
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
                    self.samples.append((os.path.join(class_dir, fname), label))

        print(f"Loaded {len(self.samples)} images from: {root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"[Warning] Failed to load {img_path}: {e}")
            img = Image.new("RGB", (CONFIG["img_size"], CONFIG["img_size"]))

        if self.transform:
            img = self.transform(img)

        return img, label, img_path   # also return path for XAI later


# =============================================================================
# B. IMAGE PROCESSING MODULE — ELA (Error Level Analysis)
# =============================================================================
def compute_ela(img_path, quality=90):
    """
    Error Level Analysis:
    Saves the image at a low JPEG quality and computes the pixel difference.
    AI-generated images tend to show different ELA patterns than real ones.

    Returns:
        ela_array (np.ndarray): H x W x 3 ELA image (uint8)
    """
    original = Image.open(img_path).convert("RGB")

    # Re-save at low quality into a buffer
    buffer = io.BytesIO()
    original.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    compressed = Image.open(buffer).convert("RGB")

    # Compute difference and amplify
    ela_arr = np.array(original, dtype=np.float32) - np.array(compressed, dtype=np.float32)
    ela_arr = np.abs(ela_arr)

    # Scale so the max difference fills the 0-255 range
    max_diff = ela_arr.max()
    if max_diff > 0:
        ela_arr = ela_arr / max_diff * 255.0

    return ela_arr.astype(np.uint8)


# =============================================================================
# C. IMAGE PROCESSING MODULE — FFT (Fast Fourier Transform)
# =============================================================================
def compute_fft(img_path):
    """
    FFT Analysis:
    Converts image to grayscale, applies Fourier Transform, and returns
    the log-magnitude spectrum. AI images often show grid artifacts
    or unnatural frequency distributions.

    Returns:
        fft_img (np.ndarray): H x W grayscale FFT magnitude image (uint8)
    """
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        img = np.zeros((224, 224), dtype=np.uint8)

    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)    # Center the zero-frequency component

    magnitude = np.abs(fshift)
    log_magnitude = np.log1p(magnitude)  # log scale for visibility

    # Normalize to 0-255
    log_magnitude = (log_magnitude / log_magnitude.max() * 255).astype(np.uint8)
    return log_magnitude


# =============================================================================
# D. DEEP LEARNING MODEL — EfficientNet-B0 (Pretrained)
# =============================================================================
def build_model():
    """
    Load EfficientNet-B0 with pretrained ImageNet weights.
    Replace the classifier head for binary classification (Real=0, AI=1).
    """
    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=2)
    model = model.to(device)
    return model


# =============================================================================
# E. TRAINING LOOP
# =============================================================================
def train_model(model, train_loader, val_loader):
    """
    Trains EfficientNet-B0.
    - Optimizer: AdamW
    - Scheduler: CosineAnnealingLR
    - Saves best model based on validation accuracy.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])

    best_val_acc = 0.0
    best_model_weights = None
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(CONFIG["epochs"]):
        # ---- Training Phase ----
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0

        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        scheduler.step()

        # ---- Validation Phase ----
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0

        with torch.no_grad():
            for images, labels, _ in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        train_acc = 100 * train_correct / train_total
        val_acc   = 100 * val_correct   / val_total
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss   = val_loss   / len(val_loader)

        history["train_loss"].append(avg_train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(avg_val_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch [{epoch+1:02d}/{CONFIG['epochs']}]  "
              f"Train Loss: {avg_train_loss:.4f}, Acc: {train_acc:.2f}%  |  "
              f"Val Loss: {avg_val_loss:.4f}, Acc: {val_acc:.2f}%")

        # Save the best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_weights = copy.deepcopy(model.state_dict())
            torch.save(best_model_weights, CONFIG["model_path"])
            print(f"  [BEST] Model saved (Val Acc: {val_acc:.2f}%)")

    # Restore best weights
    model.load_state_dict(best_model_weights)
    print(f"\nTraining complete. Best Val Acc: {best_val_acc:.2f}%")
    return model, history


def plot_training_history(history):
    """Saves training/validation loss and accuracy curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], label="Train Loss")
    axes[0].plot(history["val_loss"],   label="Val Loss")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history["train_acc"], label="Train Acc")
    axes[1].plot(history["val_acc"],   label="Val Acc")
    axes[1].set_title("Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    save_path = os.path.join(CONFIG["output_dir"], "training_history.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


# =============================================================================
# F. EVALUATION — Metrics + Confusion Matrix + ROC Curve
# =============================================================================
def evaluate_model(model, test_loader):
    """
    Returns: all_labels, all_preds, all_probs, all_paths
    Prints:  Accuracy, Precision, Recall, F1, AUC
    Saves:   confusion_matrix.png, roc_curve.png
    """
    model.eval()
    all_labels, all_preds, all_probs, all_paths = [], [], [], []

    with torch.no_grad():
        for images, labels, paths in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1]   # P(AI)

            _, preds = torch.max(outputs, 1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_paths.extend(paths)

    all_labels = np.array(all_labels)
    all_preds  = np.array(all_preds)
    all_probs  = np.array(all_probs)

    acc  = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec  = recall_score(all_labels, all_preds, zero_division=0)
    f1   = f1_score(all_labels, all_preds, zero_division=0)
    auc  = roc_auc_score(all_labels, all_probs)

    print("\n" + "="*50)
    print("EVALUATION RESULTS (Test Set)")
    print("="*50)
    print(f"  Accuracy : {acc*100:.2f}%")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1 Score : {f1:.4f}")
    print(f"  AUC-ROC  : {auc:.4f}")
    print("="*50)

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CONFIG["class_names"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    cm_path = os.path.join(CONFIG["output_dir"], "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Saved: {cm_path}")

    # ROC Curve
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}", color="darkorange", lw=2)
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = os.path.join(CONFIG["output_dir"], "roc_curve.png")
    plt.savefig(roc_path, dpi=150)
    plt.close()
    print(f"Saved: {roc_path}")

    return all_labels, all_preds, all_probs, all_paths


# =============================================================================
# G. EXPLAINABLE AI — Grad-CAM++ Heatmap Generation
# =============================================================================
def get_gradcam_heatmap(model, img_tensor, target_class=None):
    """
    Generates a Grad-CAM++ heatmap for a given image tensor.

    Args:
        model       : Trained EfficientNet-B0
        img_tensor  : Preprocessed image tensor (1 x 3 x H x W) on CPU
        target_class: None = use predicted class, or pass 0 (Real) / 1 (AI)

    Returns:
        heatmap (np.ndarray): H x W float array in [0,1]
    """
    # EfficientNet-B0's last convolutional block is 'blocks[-1]'
    target_layers = [model.blocks[-1]]

    targets = None
    if target_class is not None:
        targets = [ClassifierOutputTarget(target_class)]

    with GradCAMPlusPlus(model=model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=img_tensor.to(device), targets=targets)

    return grayscale_cam[0]  # shape: H x W


def overlay_gradcam(img_path, heatmap):
    """
    Overlays the Grad-CAM++ heatmap onto the original image (RGB float in 0-1).

    Returns:
        original_rgb  (np.ndarray): H x W x 3 float32 in [0,1]
        visualization (np.ndarray): H x W x 3 uint8 heatmap overlay
    """
    original = Image.open(img_path).convert("RGB").resize(
        (CONFIG["img_size"], CONFIG["img_size"])
    )
    original_rgb = np.array(original, dtype=np.float32) / 255.0
    visualization = show_cam_on_image(original_rgb, heatmap, use_rgb=True)
    return original_rgb, visualization


# =============================================================================
# H. MISCLASSIFICATION ANALYSIS PIPELINE (Core XAI for Thesis)
# =============================================================================
def analyze_misclassifications(model, all_labels, all_preds, all_paths,
                                transform, max_per_type=5):
    """
    Finds misclassified images, generates:
        - Original image
        - Grad-CAM++ heatmap overlay
        - ELA image

    Two types of errors:
        - Real → Predicted as AI  (False Positive)
        - AI   → Predicted as Real (False Negative)

    Saves figures to output/ directory.
    """
    model.eval()
    error_types = {
        "fp": {"indices": [], "label": "Real predicted as AI (False Positive)", "file": "misclassified_FP.png"},
        "fn": {"indices": [], "label": "AI predicted as Real (False Negative)", "file": "misclassified_FN.png"},
    }

    for i, (true, pred) in enumerate(zip(all_labels, all_preds)):
        if true == 0 and pred == 1:
            error_types["fp"]["indices"].append(i)
        elif true == 1 and pred == 0:
            error_types["fn"]["indices"].append(i)

    for err_key, err_info in error_types.items():
        indices = err_info["indices"][:max_per_type]
        if not indices:
            print(f"No {err_key.upper()} errors found.")
            continue

        n = len(indices)
        fig = plt.figure(figsize=(15, 4 * n))
        gs  = gridspec.GridSpec(n, 3, figure=fig)
        fig.suptitle(err_info["label"], fontsize=14, fontweight="bold")

        for row, idx in enumerate(indices):
            img_path = all_paths[idx]

            # ---- Load and preprocess for model ----
            img_pil = Image.open(img_path).convert("RGB")
            img_tensor = transform(img_pil).unsqueeze(0)

            # Grad-CAM++ — force visualization toward the PREDICTED (wrong) class
            pred_class = int(all_preds[idx])
            heatmap = get_gradcam_heatmap(model, img_tensor, target_class=pred_class)
            original_rgb, cam_overlay = overlay_gradcam(img_path, heatmap)

            # ELA
            ela_arr = compute_ela(img_path)

            # ---- Plot Row ----
            # Column 1: Original Image
            ax1 = fig.add_subplot(gs[row, 0])
            ax1.imshow(original_rgb)
            true_name = CONFIG["class_names"][int(all_labels[idx])]
            pred_name = CONFIG["class_names"][pred_class]
            ax1.set_title(f"Original\nTrue: {true_name}", fontsize=9)
            ax1.axis("off")

            # Column 2: Grad-CAM++ Overlay
            ax2 = fig.add_subplot(gs[row, 1])
            ax2.imshow(cam_overlay)
            ax2.set_title(f"Grad-CAM++ Heatmap\nPredicted: {pred_name}", fontsize=9)
            ax2.axis("off")

            # Column 3: ELA
            ax3 = fig.add_subplot(gs[row, 2])
            ax3.imshow(ela_arr)
            ax3.set_title("ELA (Error Level Analysis)", fontsize=9)
            ax3.axis("off")

        plt.tight_layout()
        save_path = os.path.join(CONFIG["output_dir"], err_info["file"])
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {save_path}  ({n} misclassified images)")


def analyze_correct_predictions(model, all_labels, all_preds, all_paths,
                                 transform, max_per_class=3):
    """
    Shows Grad-CAM++ for correctly classified images (both classes).
    Useful for thesis to demonstrate the model's attention to meaningful regions.
    """
    model.eval()

    correct_real = [i for i, (t, p) in enumerate(zip(all_labels, all_preds))
                    if t == 0 and p == 0][:max_per_class]
    correct_ai   = [i for i, (t, p) in enumerate(zip(all_labels, all_preds))
                    if t == 1 and p == 1][:max_per_class]

    all_indices = [("Real (Correct)", idx) for idx in correct_real] + \
                  [("AI Gen. (Correct)", idx) for idx in correct_ai]

    n = len(all_indices)
    if n == 0:
        return

    fig, axes = plt.subplots(n, 2, figsize=(10, 4 * n))
    if n == 1:
        axes = [axes]
    fig.suptitle("Correct Predictions — Grad-CAM++ Visualization", fontsize=13, fontweight="bold")

    for row, (title, idx) in enumerate(all_indices):
        img_path = all_paths[idx]
        img_pil = Image.open(img_path).convert("RGB")
        img_tensor = transform(img_pil).unsqueeze(0)

        pred_class = int(all_preds[idx])
        heatmap = get_gradcam_heatmap(model, img_tensor, target_class=pred_class)
        original_rgb, cam_overlay = overlay_gradcam(img_path, heatmap)

        axes[row][0].imshow(original_rgb)
        axes[row][0].set_title(f"Original: {title}", fontsize=9)
        axes[row][0].axis("off")

        axes[row][1].imshow(cam_overlay)
        axes[row][1].set_title("Grad-CAM++ Heatmap", fontsize=9)
        axes[row][1].axis("off")

    plt.tight_layout()
    save_path = os.path.join(CONFIG["output_dir"], "gradcam_correct_examples.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# =============================================================================
# MAIN — Runs the full pipeline end-to-end
# =============================================================================
def main():
    print("\n" + "="*60)
    print("  Model-2: Hybrid Detection Pipeline")
    print("="*60)

    # -------------------------------------------------------
    # 1. Transforms (ImageNet normalization for EfficientNet)
    # -------------------------------------------------------
    train_transform = transforms.Compose([
        transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    # -------------------------------------------------------
    # 2. Load full train dataset, then split → train / val
    # -------------------------------------------------------
    full_train_dataset = AIvsRealDataset(
        root_dir=os.path.join(CONFIG["data_dir"], "train"),
        transform=train_transform,
    )
    test_dataset = AIvsRealDataset(
        root_dir=os.path.join(CONFIG["data_dir"], "test"),
        transform=test_transform,
    )

    val_size   = int(len(full_train_dataset) * CONFIG["val_split"])
    train_size = len(full_train_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(CONFIG["seed"]),
    )

    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)

    print(f"\nTrain: {train_size}  |  Val: {val_size}  |  Test: {len(test_dataset)}")

    # -------------------------------------------------------
    # 3. Build Model
    # -------------------------------------------------------
    model = build_model()
    print(f"Model: EfficientNet-B0  |  Params: {sum(p.numel() for p in model.parameters()):,}")

    # -------------------------------------------------------
    # 4. Train
    # -------------------------------------------------------
    print("\n[Starting Training...]")
    model, history = train_model(model, train_loader, val_loader)
    plot_training_history(history)

    # -------------------------------------------------------
    # 5. Evaluate
    # -------------------------------------------------------
    print("\n[Evaluating on Test Set...]")
    all_labels, all_preds, all_probs, all_paths = evaluate_model(model, test_loader)

    # -------------------------------------------------------
    # 6. XAI — Grad-CAM++ on Misclassified Images (Thesis Key)
    # -------------------------------------------------------
    print("\n[Generating XAI Visualizations for Misclassified Images...]")
    analyze_misclassifications(model, all_labels, all_preds, all_paths, test_transform)

    # -------------------------------------------------------
    # 7. XAI — Grad-CAM++ on Correct Predictions
    # -------------------------------------------------------
    print("\n[Generating XAI Visualizations for Correct Predictions...]")
    analyze_correct_predictions(model, all_labels, all_preds, all_paths, test_transform)

    print("\n" + "="*60)
    print(f"  All output figures saved to: {CONFIG['output_dir']}/")
    print(f"  Best model saved to: {CONFIG['model_path']}")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
