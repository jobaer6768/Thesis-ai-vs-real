# =============================================================================
# model-3.py
# XAI + Vision-Language Model Analysis Pipeline
# Author: Thesis Project
# =============================================================================

import os
import io
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time
import sys
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm

from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

import google.generativeai as genai
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# =============================================================================
# 1. CONFIGURATION
# =============================================================================
CONFIG = {
    "test_dir": "data-1/test",
    "output_dir": "output-1",
    "model_path": "model-2.pth", # Will fallback to model_2.pth if missing
    "img_size": 224,
    "batch_size": 1, 
    "label_map": {"Real": 0, "AI": 1},
    "class_names": ["Real", "AI-Generated"],
    "num_samples": 15, # Max samples to process
}

# Ensure Output Dirs Exist
os.makedirs(os.path.join(CONFIG["output_dir"], "visualizations"), exist_ok=True)
os.makedirs(os.path.join(CONFIG["output_dir"], "explanations"), exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# =============================================================================
# 2. VLM INITIALIZATION
# =============================================================================
VLM_AVAILABLE = False
api_key = os.getenv("GOOGLE_API_KEY")

if api_key:
    try:
        genai.configure(api_key=api_key)
        # Use Gemini for Vision and Gemma 4 for Synthesis
        vision_model = genai.GenerativeModel('models/gemini-flash-latest')
        synthesis_model = genai.GenerativeModel('models/gemma-4-31b-it')
        VLM_AVAILABLE = True
        print("[INFO] Hybrid VLM (Gemini) + LLM (Gemma 4) pipeline initialized.")
        sys.stdout.flush()
    except Exception as e:
        print(f"[WARNING] Failed to initialize Gemini API: {e}")
        sys.stdout.flush()
else:
    print("[WARNING] GOOGLE_API_KEY not found in environment variables. VLM explanation fallback to placeholder.")

# =============================================================================
# 3. DATASET AND MODEL
# =============================================================================
class TestDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.transform = transform
        
        for class_name, label in CONFIG["label_map"].items():
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.exists(class_dir):
                print(f"[Warning] Directory {class_dir} missing.")
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                    self.samples.append((os.path.join(class_dir, fname), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img_tensor = self.transform(img)
        return img_tensor, label, img_path

def build_model():
    model_path = CONFIG["model_path"]
    if not os.path.exists(model_path):
        # Fallback for underscore version
        if os.path.exists("model_2.pth"):
            model_path = "model_2.pth"
        else:
            raise FileNotFoundError(f"Could not find {CONFIG['model_path']} or model_2.pth")
    
    print(f"[INFO] Loading weights from: {model_path}")
    # efficientnet_b0 with 2 classes as defined in model-2.py
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=2)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

# =============================================================================
# 4. GRAD-CAM AND VLM UTILITIES
# =============================================================================
def generate_explanations(image_path, true_label_str, pred_label_str, heatmap, cam_overlay):
    original_pil = Image.open(image_path).convert("RGB").resize((224, 224))
    heatmap_pil = Image.fromarray((heatmap * 255).astype(np.uint8)).convert("RGB")
    overlay_pil = Image.fromarray(cam_overlay)
    
    # Create a unified 3-panel image for Gemini to 'see' everything
    total_width = 224 * 3
    combined_img = Image.new('RGB', (total_width, 224))
    combined_img.paste(original_pil, (0, 0))
    combined_img.paste(heatmap_pil, (224, 0))
    combined_img.paste(overlay_pil, (448, 0))

    if not VLM_AVAILABLE:
        return "Explanation VLM skipped (no API key).", combined_img
    
    # 1. VISUAL DESCRIPTION (Gemini)
    vision_prompt = """
    Analyze these images technicaly.
    Left is the original image. Center is the Grad-CAM++ heatmap. Right is the overlay.
    Provide a detailed technical description (textures, noise, lighting, artifacts) of the regions highlighted in red/yellow on the heatmap.
    Keep the description factual and technical.
    """
    
    try:
        # Step A: Gemini "sees" the image
        vision_response = vision_model.generate_content([vision_prompt, combined_img])
        visual_context = vision_response.text
        
        # Step B: Gemma 4 writes the academic explanation based on Gemini's "eyes"
        final_prompt = f"""
        TECHNICAL VISUAL ANALYSIS: {visual_context}
        
        Using the analysis above, write 3-4 clear academic sentences explaining why the model likely classified this image as '{pred_label_str}'.
        Focus specifically on the texture inconsistencies, high-frequency noise, lighting issues, or blending artifacts mentioned in the analysis.
        Maintain a professional thesis-ready tone.
        """
        
        synthesis_response = synthesis_model.generate_content(final_prompt)
        explanation = synthesis_response.text.replace("\n", " ").strip()
        
        return explanation, combined_img
    except Exception as e:
        return f"Error during generation loop: {e}", combined_img

def process_image(model, img_tensor, label, img_path, base_name):
    img_tensor_d = img_tensor.unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(img_tensor_d)
        _, preds = torch.max(outputs, 1)
        pred_idx = preds.item()
        
    true_label_str = CONFIG["class_names"][label]
    pred_label_str = CONFIG["class_names"][pred_idx]
    
    # Generate Grad-CAM++ with pred_idx
    target_layers = [model.blocks[-1]]
    targets = [ClassifierOutputTarget(pred_idx)]
    with GradCAMPlusPlus(model=model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=img_tensor_d, targets=targets)
    heatmap = grayscale_cam[0]
    
    # Format overlay
    original_pil = Image.open(img_path).convert("RGB").resize((CONFIG["img_size"], CONFIG["img_size"]))
    original_rgb = np.array(original_pil, dtype=np.float32) / 255.0
    cam_overlay = show_cam_on_image(original_rgb, heatmap, use_rgb=True)
    
    # VLM Explanation
    explanation, combined_img = generate_explanations(img_path, true_label_str, pred_label_str, heatmap, cam_overlay)
    
    # Save Outputs
    vis_path = os.path.join(CONFIG["output_dir"], f"visualizations/{base_name}.jpg")
    combined_img.save(vis_path)
    
    exp_path = os.path.join(CONFIG["output_dir"], f"explanations/{base_name}.txt")
    with open(exp_path, "w", encoding="utf-8") as f:
        f.write(explanation)
        
    return true_label_str, pred_label_str, explanation

# =============================================================================
# 5. MAIN PIPELINE
# =============================================================================
def main():
    print(f"\n{'='*60}")
    print(f"  Model-3: Thesis XAI + Vision-Language Model Analysis")
    print(f"{'='*60}")
    
    test_transform = transforms.Compose([
        transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    dataset = TestDataset(CONFIG["test_dir"], transform=test_transform)
    if len(dataset) == 0:
        print(f"[ERROR] No images found in {CONFIG['test_dir']}")
        return
        
    model = build_model()
    
    # Pre-scan to find misclassified vs correctly classified
    print("[INFO] Pre-scanning test dataset for initial inference...")
    misclassified = []
    correct = []
    
    for idx, (img_t, label, img_path) in enumerate(dataset):
        img_d = img_t.unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(img_d)
            pred = torch.argmax(out, dim=1).item()
        if pred != label:
            misclassified.append(idx)
        else:
            correct.append(idx)
            
    print(f"   Found {len(misclassified)} misclassified and {len(correct)} correct predictions.")
    
    # Prioritize misclassified samples
    target_indices = misclassified[:CONFIG["num_samples"]]
    if len(target_indices) < CONFIG["num_samples"]:
        needed = CONFIG["num_samples"] - len(target_indices)
        target_indices.extend(correct[:needed])
        
    print(f"[INFO] Selected {len(target_indices)} images for VLM Analysis.")
    
    import time
    # Process
    summary_data = []
    
    for i, data_idx in enumerate(target_indices):
        img_t, label, img_path = dataset[data_idx]
        base_name = f"sample_{i+1:03d}_{os.path.basename(img_path).split('.')[0]}"
        print(f"[{i+1}/{len(target_indices)}] Processing {os.path.basename(img_path)}...")
        sys.stdout.flush()
        
        t_label, p_label, exp = process_image(model, img_t, label, img_path, base_name)
        
        summary_data.append({
            "image_name": os.path.basename(img_path),
            "true_label": t_label,
            "predicted_label": p_label,
            "explanation": exp
        })
        # Respect Free Tier - sleep between requests
        time.sleep(10)  

    # Write summary CSV
    csv_path = os.path.join(CONFIG["output_dir"], "summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["image_name", "true_label", "predicted_label", "explanation"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_data:
            writer.writerow(row)
            
    print(f"\n[SUCCESS] Pipeline Complete!")
    print(f"Outputs cleanly saved to: ./{CONFIG['output_dir']}/")

if __name__ == "__main__":
    main()
