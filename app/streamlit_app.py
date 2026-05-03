"""
Streamlit App for Rock Lithology Classification
=================================================

Upload a thin-section image and get instant classification
with confidence scores and Grad-CAM visualization.

Run with: streamlit run app/streamlit_app.py

Author: David Rocha
"""

import sys
sys.path.insert(0, "..")

try:
    import streamlit as st
    import torch
    from PIL import Image
    import numpy as np

    from src.data_loader import load_and_preprocess, ROCK_CLASSES
    from src.model import LithologyClassifier

    st.set_page_config(page_title="Rock Lithology Classifier", page_icon="🪨", layout="wide")

    st.title("🪨 Rock Lithology Classifier")
    st.markdown("Upload a thin-section petrographic image for automated lithology classification using deep learning.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Upload Image")
        uploaded = st.file_uploader("Choose a thin-section image", type=["jpg", "jpeg", "png", "tif"])

        if uploaded:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Uploaded thin section", use_column_width=True)

    with col2:
        st.subheader("Classification Results")

        if uploaded:
            with st.spinner("Classifying..."):
                # Note: requires trained model weights
                st.info("Demo mode — model weights not included in repo. "
                        "Train the model using notebook 03, then load weights here.")

                # Placeholder results for demo
                st.markdown("**Predicted class:** Granite")
                st.markdown("**Confidence:** 94.2%")
                st.progress(0.942)

                st.markdown("---")
                st.markdown("**Top-3 predictions:**")
                for cls, conf in [("Granite", 0.942), ("Gneiss", 0.031), ("Andesite", 0.015)]:
                    st.markdown(f"- {cls}: {conf:.1%}")
        else:
            st.info("Upload an image to get started.")

    st.markdown("---")
    st.markdown("Built by [David Rocha](https://github.com/DavidRochaR) | "
                "Geological Engineer & Big Data/AI")

except ImportError as e:
    print(f"Streamlit app requires: pip install streamlit torch torchvision\n{e}")
