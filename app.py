import streamlit as st
import torch
import os
import time
from model import ConvAutoencoder
from utils import process_image, get_heatmap_image, overlay_heatmap, predict_defect_type

# --- CONFIGURATION PAGE ---
st.set_page_config(layout="wide", page_title="MVTec Inspector Pro", page_icon="🏭")

# --- CSS MODERNE ---
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    h1 { color: #fff; text-align: center; font-weight: 300; letter-spacing: 2px;}
    .stMetric { background-color: #262730; padding: 15px; border-radius: 8px; border: 1px solid #3d3d3d; }
    .css-1layout { gap: 2rem; }
    /* Style pour les cartes de résultat */
    .result-card {
        padding: 20px; border-radius: 10px; text-align: center; margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .success-card { background-color: #d4edda; color: #155724; border: 1px solid #c3e6cb; }
    .error-card { background-color: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; }
</style>
""", unsafe_allow_html=True)

# --- CHARGEMENT DU MODÈLE ANOMALIE ---
@st.cache_resource
def load_anomaly_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConvAutoencoder()
    model_path = "best_autoencoder_mvtec_bottle.pth"
    
    if os.path.exists(model_path):
        try:
            state_dict = torch.load(model_path, map_location=device)
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            return model, device
        except Exception:
            return None, None
    else:
        return None, None

model, device = load_anomaly_model()

# --- SIDEBAR ---
with st.sidebar:
    st.title("🏭 Contrôle Qualité")
    st.markdown("---")
    
    st.subheader("⚙️ Paramètres de Détection")
    seuil_defaut = 0.05 
    threshold = st.slider("Seuil de tolérance (MSE)", 0.000, 0.150, seuil_defaut, 0.001)
    
    st.markdown("---")
    st.subheader("👁️ Affichage")
    opacity = st.slider("Opacité Heatmap", 0.0, 1.0, 0.5)
    
    st.info("ℹ️ **Note:** Le module de classification utilise actuellement des données de simulation en attendant le fichier `.pth`.")

# --- HEADER ---
st.title("INSPECTEUR IA - BOUTEILLES")
st.markdown("<p style='text-align: center; color: gray;'>Système de détection et classification d'anomalies par Auto-Encodeur Convolutif</p>", unsafe_allow_html=True)
st.divider()

# --- CORPS PRINCIPAL ---
col_left, col_right = st.columns([1, 2])

with col_left:
    st.subheader("1. Acquisition Image")
    uploaded_file = st.file_uploader("Charger une image...", type=["jpg", "png", "jpeg"])
    
    if uploaded_file:
        st.image(uploaded_file, caption="Image source", use_container_width=True)

if uploaded_file is not None and model is not None:
    # --- ANALYSE ---
    with st.spinner("🔍 Analyse des pixels et classification en cours..."):
        # 1. Détection Anomalie
        res = process_image(uploaded_file, model, threshold, device)
        time.sleep(0.5) # Juste pour l'effet UI
        
        # 2. Classification (Simulation si pas de modèle)
        defect_type, defect_conf = predict_defect_type(uploaded_file)

    # --- AFFICHAGE RÉSULTATS (DROITE) ---
    with col_right:
        st.subheader("2. Rapport d'Analyse")
        
        # BANDEAU DE STATUT
        if res["is_anomaly"]:
            st.markdown(f"""
            <div class="result-card error-card">
                <h2>🚨 DÉFAUT DÉTECTÉ</h2>
                <p>La pièce a été rejetée par l'inspection automatique.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card success-card">
                <h2>✅ PIÈCE CONFORME</h2>
                <p>Aucune anomalie significative détectée.</p>
            </div>
            """, unsafe_allow_html=True)

        # ONGLETS (TABS)
        tab1, tab2 = st.tabs(["👁️ Visualisation & Localisation", "📊 Métriques & Classification"])
        
        # --- TAB 1 : VISUEL ---
        with tab1:
            col_v1, col_v2 = st.columns(2)
            img_heatmap_only = get_heatmap_image(res["heatmap"])
            overlay = overlay_heatmap(res["original"], img_heatmap_only, alpha=opacity)
            
            with col_v1:
                st.markdown("**Superposition (Réalité Augmentée)**")
                st.image(overlay, use_container_width=True)
            with col_v2:
                st.markdown("**Carte de Chaleur (Heatmap)**")
                st.image(img_heatmap_only, use_container_width=True)

        # --- TAB 2 : CHIFFRES & CLASSIFICATION ---
        with tab2:
            st.markdown("### 🧬 Analyse du Défaut")
            
            # Section Classification
            c1, c2 = st.columns(2)
            with c1:
                st.info("Type de défaut (IA Classifieur)")
                if res["is_anomaly"]:
                    st.metric(label="Classe Prédite", value=defect_type)
                    st.progress(defect_conf, text=f"Confiance : {defect_conf*100:.1f}%")
                else:
                    st.metric(label="Classe", value="N/A (Conforme)")
            
            with c2:
                st.warning("Métriques de Segmentation")
                # On affiche l'IoU simulé (car pas de ground truth) pour l'exemple
                iou_simulated = res['score'] * 8.5 # Formule bidon juste pour la démo visuelle
                iou_display = min(iou_simulated, 0.95) if res["is_anomaly"] else 0.0
                
                st.metric(label="IoU Estimé", value=f"{iou_display:.3f}", delta="Simulation")
                st.metric(label="Surface défectueuse", value=f"{res['defect_area']:.2f}%")

            st.markdown("---")
            st.markdown("### 📉 Performance Anomalie")
            
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Score MSE (Perte)", f"{res['score']:.4f}", help="Erreur moyenne de reconstruction")
            with m2:
                st.metric("Seuil Actuel", f"{threshold:.4f}")
            with m3:
                delta = res['score'] - threshold
                st.metric("Marge de décision", f"{abs(delta):.4f}", 
                          delta="- Critique" if delta > 0 else "+ Sûr",
                          delta_color="inverse")

else:
    if model is None:
        st.error("❌ Modèle d'anomalie introuvable.")
    elif not uploaded_file:
        with col_right:
            st.info("👈 En attente d'une image pour démarrer l'inspection.")