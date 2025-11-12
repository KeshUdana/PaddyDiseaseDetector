import streamlit as st
import numpy as np
from PIL import Image
import pickle
import os
from utils import preprocess_image
from model.feature_extractor import extract_features

# Load the trained classifier
@st.cache_resource
def load_classifier():
    model_path = 'model/classifier.pkl'
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            return pickle.load(f)
    return None

def main():
    st.title("🌾 Paddy Disease Detector")
    st.markdown("Upload an image of a paddy leaf to detect diseases")
    
    classifier = load_classifier()
    
    if classifier is None:
        st.warning("⚠️ Classifier model not found. Please train the model first using train_classifier.py")
        return
    
    uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption='Uploaded Image', use_container_width=True)
        
        if st.button('Detect Disease'):
            with st.spinner('Analyzing image...'):
                # Preprocess image
                processed_img = preprocess_image(image)
                
                # Extract features
                features = extract_features(processed_img)
                
                # Predict
                prediction = classifier.predict([features])[0]
                probability = classifier.predict_proba([features])[0]
                
                # Display results
                st.success(f"**Prediction:** {prediction}")
                st.bar_chart(dict(zip(classifier.classes_, probability)))

if __name__ == "__main__":
    main()

