import streamlit as st
import numpy as np
import cv2
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt

st.set_page_config(page_title="Defect Localization", layout="wide")

st.title("🏭 Industrial Defect Detection System")
st.markdown("---")

IMG_WIDTH = 400 

@st.cache_resource
def load_models():
    feature_extractor = load_model("patchcore_feature_extractor.h5")
    memory_bank = joblib.load("patchcore_memory.pkl")
    projector = joblib.load("patchcore_projector.pkl")
    
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(memory_bank)
    return feature_extractor, nn, projector

def preprocess_image(image, target_size=(256, 256)):
    image = cv2.resize(image, target_size)
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)
    enhanced = cv2.equalizeHist(denoised)
    normalized = enhanced / 255.0
    return normalized

def extract_features(images, model):
    if images.ndim == 3:
        images = images[..., np.newaxis]
    images = np.repeat(images, 3, axis=-1)
    
    feats = model.predict(images, verbose=0)
    f1, f2 = feats
    f2 = tf.image.resize(f2, f1.shape[1:3])
    f = tf.concat([f1, f2], axis=-1)
    
    b, h, w, c = f.shape
    patches = f.numpy().reshape(b * h * w, c)
    shapes = [(h, w)] * b
    return patches, shapes

def patchcore_inference(image, feature_extractor, nn_model, projector):
    processed_img = preprocess_image(image)
    img_input = np.expand_dims(processed_img, axis=0)
    
    patches, shapes = extract_features(img_input, feature_extractor)
    patches_proj = projector.transform(patches)
    distances, _ = nn_model.kneighbors(patches_proj)
    
    h, w = shapes[0]
    anomaly_map = distances.reshape(h, w)
    anomaly_map = cv2.resize(anomaly_map, (256, 256))
    anomaly_map = cv2.GaussianBlur(anomaly_map, (9, 9), 0)
    
    score = anomaly_map.max()
    return score, anomaly_map, processed_img

try:
    feature_extractor, nn_model, projector = load_models()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.info("Please make sure .h5 and .pkl files are in the same directory.")
    st.stop()

with st.sidebar:
    st.header("⚙️ Settings")
    threshold = st.slider("Anomaly Threshold", 0.0, 5.0, 1.5, 0.05)
    st.divider()
    alpha = st.slider("Heatmap Opacity", 0.1, 1.0, 0.4, 0.1)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📥 Input Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
    
    if uploaded_file:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        original_image = cv2.imdecode(file_bytes, 1)
        original_image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        
        st.image(original_image_rgb, width=IMG_WIDTH, caption="Original Input")

with col2:
    st.subheader("📊 Inspection Result")
    
    if uploaded_file and st.button("🔍 Analyze Image", type="primary"):
        with st.spinner("Processing..."):
            score, anomaly_map, processed_img = patchcore_inference(
                original_image, feature_extractor, nn_model, projector
            )
            
            is_anomaly = score > threshold
            
            if is_anomaly:
                st.error(f"❌ DEFECT DETECTED | Score: {score:.4f}")
            else:
                st.success(f"✅ NORMAL PRODUCT | Score: {score:.4f}")
            
            amap_norm = (anomaly_map - anomaly_map.min()) / (anomaly_map.max() - anomaly_map.min() + 1e-8)
            heatmap_uint8 = (amap_norm * 255).astype(np.uint8)
            heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
            
            original_resized = cv2.resize(original_image, (256, 256))
            overlay = cv2.addWeighted(original_resized, 1 - alpha, heatmap_color, alpha, 0)
            
            tab1, tab2 = st.tabs(["📍 Overlay", "🌡️ Heatmap"])
            
            with tab1:
                st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), width=IMG_WIDTH, caption="Localized Defect")
                
            with tab2:
                fig, ax = plt.subplots(figsize=(4, 4))
                im = ax.imshow(amap_norm, cmap='jet')
                plt.colorbar(im, fraction=0.046, pad=0.04)
                plt.axis('off')
                
                c_inner, _ = st.columns([1, 1]) 
                with c_inner:
                    st.pyplot(fig, use_container_width=True) 
                plt.close(fig)