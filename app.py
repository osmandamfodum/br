import os
import cv2
import h5py
import tempfile
import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB3, Xception
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_prep
from tensorflow.keras.applications.xception import preprocess_input as xc_prep

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="Brain Tumor Classification Dashboard",
    page_icon="🧠",
    layout="wide"
)

CLASS_NAMES = ["Meningioma", "Glioma", "Pituitary"]

@st.cache_resource
def load_or_rebuild_model(model_path, model_type):
    """Loads a full model archive or rebuilds the architecture and loads weights if needed."""
    if not os.path.exists(model_path):
        return None
        
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception:
        # Fallback: Rebuild architecture and load as weights-only
        if model_type == "EfficientNetB3":
            base = EfficientNetB3(weights=None, include_top=False, input_shape=(240, 240, 3))
            x = layers.GlobalAveragePooling2D()(base.output)
            outputs = layers.Dense(3, activation='softmax')(x)
            model = models.Model(inputs=base.input, outputs=outputs)
        elif model_type == "Xception":
            base = Xception(weights=None, include_top=False, input_shape=(299, 299, 3))
            x = layers.GlobalAveragePooling2D()(base.output)
            outputs = layers.Dense(3, activation='softmax')(x)
            model = models.Model(inputs=base.input, outputs=outputs)
            
        model.load_weights(model_path)
        return model

def load_image_bytes(uploaded_file):
    """Processes uploaded JPG/PNG or native Figshare MATLAB .mat files."""
    file_bytes = uploaded_file.read()
    filename = uploaded_file.name

    if filename.endswith('.mat'):
        # Save bytes temporarily to disk to read via h5py
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mat') as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        
        with h5py.File(tmp_path, 'r') as f:
            data = f['cjdata']
            img_raw = np.array(data['image']).T
            img_norm = cv2.normalize(img_raw, None, 0, 255, cv2.NORM_MINMAX)
            img_rgb = cv2.cvtColor(img_norm.astype(np.uint8), cv2.COLOR_GRAY2RGB)
        
        os.remove(tmp_path)
        return img_rgb
    else:
        np_arr = np.frombuffer(file_bytes, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return None
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

def plot_confidence(preds, title, color):
    """Generates a horizontal bar chart for model predictions."""
    fig, ax = plt.subplots(figsize=(6, 2.5))
    y_pos = np.arange(len(CLASS_NAMES))
    ax.barh(y_pos, preds * 100, color=color)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(CLASS_NAMES, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel("Confidence (%)", fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_title(title, fontsize=12, fontweight='bold')
    
    # Add percentage labels next to bars
    for i, v in enumerate(preds * 100):
        ax.text(v + 1.5, i + 0.15, f"{v:.1f}%", color='black', fontweight='bold', fontsize=9)
        
    plt.tight_layout()
    return fig

# Streamlit UI Layout
st.title("🧠 Brain Tumor MRI Diagnostic Dashboard")
st.markdown("Upload a Brain MRI slice (`.jpg`, `.png`, or native Figshare `.mat` file) to evaluate models independently.")

# Sidebar for Model Selection & Paths
st.sidebar.header("Model Configuration")
eff_path = st.sidebar.text_input("EfficientNetB3 File Path", value="final_efficientnet_b3.keras")
xc_path = st.sidebar.text_input("Xception File Path", value="final_xception.keras")

# Load Models
with st.spinner("Loading models..."):
    model_eff = load_or_rebuild_model(eff_path, "EfficientNetB3")
    model_xc = load_or_rebuild_model(xc_path, "Xception")

# Status indicators
col_status1, col_status2 = st.sidebar.columns(2)
if model_eff:
    col_status1.success("EffNet Ready")
else:
    col_status1.error("EffNet Missing")

if model_xc:
    col_status2.success("Xception Ready")
else:
    col_status2.error("Xception Missing")

# Upload UI
uploaded_file = st.file_uploader("Choose an MRI Scan file...", type=["jpg", "jpeg", "png", "mat"])

if uploaded_file is not None:
    img_rgb = load_image_bytes(uploaded_file)
    
    if img_rgb is None:
        st.error("Error decoding image file. Please try a different image.")
    else:
        st.write("---")
        col_img, col_preds = st.columns([1, 2])
        
        with col_img:
            st.image(img_rgb, caption="Uploaded MRI Scan", use_column_width=True)

        with col_preds:
            st.subheader("Model Predictions")
            
            # --- EfficientNetB3 Prediction ---
            if model_eff is not None:
                img_eff = cv2.resize(img_rgb, (240, 240)).astype(np.float32)
                tensor_eff = np.expand_dims(eff_prep(img_eff), axis=0)
                preds_eff = model_eff(tensor_eff, training=False).numpy()[0]
                idx_eff = np.argmax(preds_eff)
                
                st.markdown(f"**EfficientNetB3 Top Result:** `{CLASS_NAMES[idx_eff]}` ({preds_eff[idx_eff]*100:.2f}%)")
                fig_eff = plot_confidence(preds_eff, "EfficientNetB3 Confidence", "#1f77b4")
                st.pyplot(fig_eff)
            else:
                st.warning("EfficientNetB3 model is not loaded.")

            st.write("---")

            # --- Xception Prediction ---
            if model_xc is not None:
                img_xc = cv2.resize(img_rgb, (299, 299)).astype(np.float32)
                tensor_xc = np.expand_dims(xc_prep(img_xc), axis=0)
                preds_xc = model_xc(tensor_xc, training=False).numpy()[0]
                idx_xc = np.argmax(preds_xc)
                
                st.markdown(f"**Xception Top Result:** `{CLASS_NAMES[idx_xc]}` ({preds_xc[idx_xc]*100:.2f}%)")
                fig_xc = plot_confidence(preds_xc, "Xception Confidence", "#ff7f0e")
                st.pyplot(fig_xc)
            else:
                st.warning("Xception model is not loaded.")
