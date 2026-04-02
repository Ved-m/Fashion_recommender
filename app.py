import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import os
from PIL import Image
from sklearn.preprocessing import normalize
from tensorflow.keras.applications.efficientnet import preprocess_input

# --- CONFIGURATION ---
IMG_SIZE = 224
ARTIFACT_PATH = "./fashion_artifacts"
IMAGE_DIR = "./images/images" # Ensure this path is correct on your local machine

st.set_page_config(page_title="AI Fashion Recommender", layout="wide")
st.title("🛍️ AI Visual Fashion Recommender")
st.write("Upload an item of clothing to find similar products in our database.")

# --- LOAD DATA & MODEL ---
@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model(f'{ARTIFACT_PATH}/fashion_classifier.keras')
    # Create the sub-model for embeddings
    embedding_model = tf.keras.Model(
        inputs=model.input, 
        outputs=model.get_layer('features').output
    )
    
    embeddings = np.load(f'{ARTIFACT_PATH}/embeddings.npy')
    class_names = np.load(f'{ARTIFACT_PATH}/label_classes.npy', allow_pickle=True)
    metadata = pd.read_csv(f'{ARTIFACT_PATH}/metadata.csv')
    
    return model, embedding_model, embeddings, class_names, metadata

try:
    model, embedding_model, embeddings, class_names, metadata = load_assets()
except Exception as e:
    st.error(f"Error loading assets: {e}. Check if 'fashion_artifacts' folder exists.")
    st.stop()

# --- SIDEBAR UPLOAD ---
st.sidebar.header("Upload Image")
uploaded_file = st.sidebar.file_uploader("Choose a fashion image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 1. Display Uploaded Image
    image = Image.open(uploaded_file).convert('RGB')
    st.sidebar.image(image, caption="Your Upload", width=300)
    
    # 2. Preprocess
    img_resized = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img_resized)
    img_preprocessed = preprocess_input(img_array)
    img_batch = np.expand_dims(img_preprocessed, axis=0)

    # 3. Predict Class & Get Embedding
    with st.spinner('Analyzing style...'):
        preds = model.predict(img_batch, verbose=0)
        pred_class = class_names[np.argmax(preds)]
        confidence = np.max(preds)

        query_emb = embedding_model.predict(img_batch, verbose=0)
        query_emb = normalize(query_emb, norm='l2')

    # 4. Search for Similar Items
    # Cosine similarity via dot product (since both are normalized)
    similarities = np.dot(embeddings, query_emb.T).squeeze()
    top_indices = np.argsort(similarities)[-6:][::-1] # Get top 6 results

    # --- UI DISPLAY ---
    st.subheader(f"Results: {pred_class} ({confidence:.1%} Match)")
    
    cols = st.columns(3) # Create a grid of 3 columns
    
    for i, idx in enumerate(top_indices):
        item = metadata.iloc[idx]
        # Calculate column index (0, 1, or 2)
        col_idx = i % 3
        
        with cols[col_idx]:
            # Path to the dataset image
            img_name = item['img_path']
            # Note: Update this path to where your images are stored on your PC
            local_img_path = os.path.join(IMAGE_DIR, img_name)
            
            if os.path.exists(local_img_path):
                st.image(local_img_path, width=300)
                st.caption(f"**{item['productDisplayName']}**")
                st.write(f"Style: {item['articleType']}")
            else:
                st.warning(f"Image {img_name} not found.")

else:
    st.info("Please upload an image in the sidebar to get started.")