import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import io
import random

# Configuration
IMG_SIZE = 128
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Liste des défauts possibles (pour la démo)
DEFECT_CLASSES = ["Bris de verre", "Contamination", "Rayure Profonde", "Bulle d'air"]

def get_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD) 
    ])

def denormalize(tensor):
    img = tensor.clone().detach().cpu().squeeze()
    if img.ndim == 3:
        img = img.permute(1, 2, 0).numpy()
        img = img * STD + MEAN
    else:
        img = img.numpy()
    return np.clip(img, 0, 1)

def process_image(image_file, model, threshold, device):
    img_pil = Image.open(image_file).convert("RGB")
    transform = get_transform()
    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        reconstruction = model(img_tensor)
    
    diff = torch.abs(img_tensor - reconstruction)
    heatmap = torch.mean(diff, dim=1).squeeze().cpu().numpy()
    
    score_anomalie = np.mean(heatmap)
    is_anomaly = score_anomalie > threshold
    
    # Calcul basique de la surface du défaut (nombre de pixels > seuil)
    defect_pixels = np.sum(heatmap > threshold)
    total_pixels = heatmap.size
    defect_area_ratio = (defect_pixels / total_pixels) * 100

    return {
        "is_anomaly": is_anomaly,
        "score": score_anomalie,
        "defect_area": defect_area_ratio,
        "original": Image.fromarray((denormalize(img_tensor) * 255).astype('uint8')),
        "reconstruction": Image.fromarray((denormalize(reconstruction) * 255).astype('uint8')),
        "heatmap": heatmap
    }

def get_heatmap_image(heatmap, cmap='jet'):
    if heatmap.max() > heatmap.min():
        norm_heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
    else:
        norm_heatmap = heatmap
    buf = io.BytesIO()
    plt.imsave(buf, norm_heatmap, cmap=cmap, vmin=0, vmax=1, format='png')
    buf.seek(0)
    return Image.open(buf).convert("RGB")

def overlay_heatmap(original_pil, heatmap_pil, alpha=0.5):
    heatmap_pil = heatmap_pil.resize(original_pil.size)
    return Image.blend(original_pil, heatmap_pil, alpha=alpha)

# --- NOUVEAU : Simulation de Classification ---
def predict_defect_type(img_pil, model_path_classifier=None):
    """
    Tente de charger un modèle de classification.
    Si absent, retourne une valeur simulée pour la démo.
    """
    # TODO: Quand tu auras ton modèle classifier.pth :
    # 1. Charger le modèle
    # 2. Faire la prédiction
    # 3. Retourner la classe et la probabilité
    
    # POUR L'INSTANT : Simulation pour le design
    import time
    # On simule un petit temps de calcul
    
    # Simulation aléatoire intelligente
    mock_class = random.choice(DEFECT_CLASSES)
    mock_confidence = random.uniform(0.75, 0.99) # Entre 75% et 99%
    
    return mock_class, mock_confidence