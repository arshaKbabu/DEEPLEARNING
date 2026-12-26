import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Skin Disease Prediction",
    page_icon="🩺",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.main {
    background-color: #f8f9fa;
}
.title-text {
    font-size: 36px;
    font-weight: bold;
    color: #2C3E50;
    text-align: center;
}
.sub-text {
    font-size: 18px;
    color: #555;
    text-align: center;
}
.card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.08);
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("skin_disease_model.h5")

model = load_model()

CLASS_NAMES = ['Herpes', 'Melanoma', 'Monkeypox', 'Sarampion', 'Varicela']

# ---------------- HEADER ----------------
st.markdown('<div class="title-text">🩺 Skin Disease Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">AI-powered skin disease pre-diagnosis using Deep Learning</div>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ---------------- UPLOAD SECTION ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "📤 Upload a skin image",
    type=["jpg", "jpeg", "png"]
)
st.markdown('</div>', unsafe_allow_html=True)

def preprocess_image(img):
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# ---------------- PREDICTION ----------------
if uploaded_file:
    image = Image.open(uploaded_file)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🖼️ Uploaded Image")
    st.image(image, use_column_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔍 Predict Disease"):
        with st.spinner("Analyzing skin image..."):
            img_array = preprocess_image(image)
            preds = model.predict(img_array)[0]

        predicted_class = CLASS_NAMES[np.argmax(preds)]
        confidence = np.max(preds) * 100

        # ---------------- RESULT ----------------
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Prediction Result")
        st.success(f"**{predicted_class}**")
        st.progress(int(confidence))
        st.write(f"Confidence: **{confidence:.2f}%**")
        st.markdown('</div>', unsafe_allow_html=True)

        # ---------------- TOP 3 ----------------
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Top 3 Predictions")

        top3_idx = preds.argsort()[-3:][::-1]
        for i in top3_idx:
            st.write(f"**{CLASS_NAMES[i]}** : {preds[i]*100:.2f}%")

        st.markdown('</div>', unsafe_allow_html=True)

        # ---------------- BAR CHART ----------------
        fig, ax = plt.subplots()
        ax.bar(CLASS_NAMES, preds * 100)
        ax.set_ylabel("Confidence (%)")
        ax.set_ylim(0, 100)
        plt.xticks(rotation=30)
        st.pyplot(fig)

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption(
    "⚠️ Disclaimer: This application is for educational purposes only "
    "and should not be used as a substitute for professional medical diagnosis."
)
