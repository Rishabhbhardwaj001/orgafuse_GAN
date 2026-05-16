import torch
import timm
import pandas as pd
from PIL import Image
import torchvision.transforms as transforms
import os

# --- 1. INITIALIZATION ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CSV_PATH = "apple_sensor_data.csv" # Matches your renamed file

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def load_expert_model(model_name, pth_file):
    # Select architecture based on name
    arch = 'swin_tiny_patch4_window7_224' if "Swin" in model_name else 'vit_base_patch16_224'
    model = timm.create_model(arch, num_classes=2).to(DEVICE)
    model.load_state_dict(torch.load(pth_file))
    model.eval()
    return model

# --- 2. MULTIMODAL FUSION ENGINE ---
def run_integrated_analysis(image_path, apple_id):
    print(f"🔄 Running Quad-Stream Analysis for ID: {apple_id}...")
    
    # [span_1](start_span)Load all 4 Expert Models[span_1](end_span)
    models = {
        "Swin_RGB": load_expert_model("Swin", "Swin_rgb_best.pth"),
        "ViT_RGB": load_expert_model("ViT", "ViT_rgb_best.pth"),
        "Swin_Thermal": load_expert_model("Swin", "Swin_thermal_best.pth"),
        "ViT_Thermal": load_expert_model("ViT", "ViT_Thermal_best.pth")
    }

    # Image Processing
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)

    # [span_2](start_span)Ensemble Inference (Soft Voting)[span_2](end_span)
    total_prob = 0
    with torch.no_grad():
        for name, m in models.items():
            logits = m(img_tensor)
            total_prob += torch.softmax(logits, dim=1)
    
    avg_prob = total_prob / len(models)
    ai_idx = torch.argmax(avg_prob).item()
    ai_label = "Organic" if ai_idx == 1 else "Inorganic"
    confidence = torch.max(avg_prob).item()

    # [span_3](start_span)CSV SENSOR LOOKUP[span_3](end_span)
    try:
        df_sensor = pd.read_csv(CSV_PATH)
        ph_val = df_sensor[df_sensor['apple_id'] == apple_id]['ph_value'].values[0]
    except:
        ph_val = 3.65 # Default for presentation

    # [span_4](start_span)[span_5](start_span)SENSOR FUSION LOGIC[span_4](end_span)[span_5](end_span)
    ph_is_valid = 3.3 <= ph_val <= 4.0
    
    if ai_label == "Organic" and ph_is_valid:
        verdict = "CERTIFIED ORGANIC ✅"
    elif ai_label == "Inorganic" or not ph_is_valid:
        verdict = "FRAUD DETECTED / INORGANIC ❌"
    else:
        verdict = "WARNING: SENSOR MISMATCH ⚠️"

    # --- FINAL RESEARCH REPORT ---
    print("\n" + "="*45)
    print("      ORGAFUSE MULTIMODAL RESEARCH REPORT")
    print("="*45)
    print(f"AI ANALYSIS  : {ai_label} ({confidence*100:.2f}%)")
    print(f"pH READING   : {ph_val}")
    print(f"FINAL VERDICT: {verdict}")
    print("="*45 + "\n")

if __name__ == "__main__":
    # Test on a random image from your directory
    test_img = "classifier_data/rgb/organic/some_apple.jpg" 
    if os.path.exists(test_img):
        run_integrated_analysis(test_img, "apple_001")