"""
app.py — Pneumonia Detection  |  Multi-Model Ensemble + Blockchain
"""

import io
import os
import sys
import json
import uuid
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import streamlit as st
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/src")
os.chdir(os.path.dirname(os.path.abspath(__file__)))    

from gradcam           import GradCAM
from feature_extractor import FeatureExtractor
from ml_classifier     import load_ml_classifiers, predict_all
from ensemble          import ensemble_predict
from blockchain        import PneumoniaBlockchain, hash_image

st.set_page_config(page_title="Pneumonia Detector", page_icon="🫁", layout="wide")

CLASSES    = ["NORMAL", "PNEUMONIA"]
MODEL_PATH = "model/pneumonia_model.pth"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_all():
    m = models.resnet18(weights=None)
    m.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(m.fc.in_features, 2))
    m.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    m.to(DEVICE)
    m.eval()
    extractor = FeatureExtractor(m, DEVICE)
    try:
        scaler, clfs = load_ml_classifiers()
    except Exception:
        scaler, clfs = None, {}
    chain = PneumoniaBlockchain()
    return m, extractor, scaler, clfs, chain

model, extractor, scaler, clfs, chain = load_all()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ── Sidebar ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Chain Status")
    if chain.connected:
        st.success("Connected to Ganache")
        st.info(f"Account: {chain.account[:10]}...")
        st.metric("Records On-Chain", chain.get_total_records())
        if st.button("Sync Pending Records"):
            st.success(f"Synced {chain.sync_pending()} records!")
    else:
        st.warning("Ganache Offline - saving locally")
    st.markdown("---")
    st.markdown("**Models Used**")
    for n in ["ResNet18","SVM","Random Forest","Logistic Regression","KNN","Naive Bayes"]:
        st.markdown(f"- {n}")

# ── Main ─────────────────────────────────────────────────────────────
st.title("🫁 Pneumonia Detection — Multi-Model Ensemble + Blockchain")
st.markdown("Upload a chest X-ray. **6 models** vote via weighted ensemble. Result stored on **blockchain**.")

patient_id    = st.text_input("Patient ID", value=f"P-{str(uuid.uuid4())[:8].upper()}")
uploaded_file = st.file_uploader("Upload Chest X-Ray", type=["jpg","png","jpeg"])

if uploaded_file:
    pil_image  = Image.open(uploaded_file).convert("RGB")
    img_tensor = transform(pil_image).unsqueeze(0).to(DEVICE)

    # ResNet18
    with torch.no_grad():
        outputs      = model(img_tensor)
        resnet_probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()

    # ML models
    features = extractor.extract_single(img_tensor)
    ml_votes = predict_all(features, scaler, clfs) if scaler and clfs else {}

    # Ensemble
    result = ensemble_predict(resnet_probs, ml_votes)

    # Grad-CAM
    pred_idx = CLASSES.index(result["final_label"])
    cam_gen  = GradCAM(model, target_layer=model.layer4[-1])
    heatmap  = cam_gen(img_tensor, class_idx=pred_idx)
    overlay  = GradCAM.overlay(pil_image, heatmap, alpha=0.45)
    cam_gen.remove_hooks()

    # Blockchain
    img_hash   = hash_image(pil_image)
    bc_receipt = chain.store_prediction(
        patient_id   = patient_id,
        image_hash   = img_hash,
        final_result = result["final_label"],
        confidence   = result["final_confidence"],
        model_votes  = result["all_votes"],
    )

    # ── Images ───────────────────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Original X-Ray")
        st.image(pil_image, width=700)
    with c2:
        st.subheader("Grad-CAM Heatmap")
        st.image(overlay, width=700)
        buf = io.BytesIO()
        overlay.save(buf, format="PNG")
        st.download_button("Download Heatmap", buf.getvalue(), "gradcam.png", "image/png")

    st.divider()

    # ── Verdict ──────────────────────────────────────────────────────
    st.subheader("Ensemble Verdict")
    ca, cb, cc = st.columns(3)
    ca.metric("Result",     result["final_label"])
    cb.metric("Confidence", f"{result['final_confidence']:.1f}%")
    cc.metric("Agreement",  result["agreement"])

    if result["final_label"] == "PNEUMONIA":
        st.error(f"🔴 PNEUMONIA detected — {result['final_confidence']:.1f}% confidence")
    else:
        st.success(f"🟢 NORMAL — {result['final_confidence']:.1f}% confidence")

    st.progress(result["weighted_score"] / 100,
                text=f"Pneumonia weighted score: {result['weighted_score']:.1f}%")

    st.divider()

    # ── Model votes ───────────────────────────────────────────────────
    st.subheader("Individual Model Votes")
    for mname, vote in result["all_votes"].items():
        icon = "PNEUMONIA" if vote["label"] == "PNEUMONIA" else "NORMAL"
        color = "#ff4444" if vote["label"] == "PNEUMONIA" else "#00cc44"
        bar_val = vote["confidence"] / 100
        col1, col2, col3 = st.columns([2, 1, 3])
        col1.markdown(f"**{mname}**")
        col2.markdown(f"**{vote['label']}**")
        col3.progress(bar_val, text=f"{vote['confidence']:.1f}%")

    st.divider()

    # ── Blockchain receipt ────────────────────────────────────────────
    st.subheader("Blockchain Record")
    bl, br = st.columns(2)
    with bl:
        if bc_receipt["status"] == "on-chain":
            st.success("Stored on Ganache blockchain")
            st.code(f"TX Hash : {bc_receipt['tx_hash']}\nBlock   : {bc_receipt['block']}")
        else:
            st.warning("Saved locally (Ganache offline)")
            st.code(f"Record ID : {bc_receipt.get('record_id','N/A')}\n{bc_receipt.get('message','')}")
    with br:
        st.info(f"**Patient:** {patient_id}  \n**Hash:** `{img_hash[:32]}...`  \n**Time:** {bc_receipt['timestamp']}")

    st.caption("For educational/research use only. Not a certified medical device.")
