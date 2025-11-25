import streamlit as st
from deepface import DeepFace
from PIL import Image
import numpy as np
import tempfile, os, tensorflow as tf
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input
from tensorflow.keras.preprocessing import image

# ------------------------------------------------------
# ⚙️ Streamlit Page Setup + DARKER Gradient Background
# ------------------------------------------------------
st.set_page_config(page_title="Mood Detector 🧠", page_icon="🧠", layout="centered")

dark_bg = """
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #141E30 0%, #243B55 100%);
    background-attachment: fixed;
}
[data-testid="stHeader"] {background: rgba(0,0,0,0);}
[data-testid="stSidebar"] {
    background: linear-gradient(135deg, #1A2980 0%, #26D0CE 100%);
    color: white;
}
div.block-container {
    background: rgba(255, 255, 255, 0.12);
    border-radius: 20px;
    padding: 2rem;
    box-shadow: 0 4px 25px rgba(0,0,0,0.5);
    backdrop-filter: blur(15px);
}
h1, h2, h3, h4, h5, h6 {
    text-align: center;
    color: #F1F1F1;
    font-family: "Poppins", sans-serif;
}
p, label, .stMarkdown, .stTextInput, .stFileUploader {
    color: #E6E6E6 !important;
}
</style>
"""
st.markdown(dark_bg, unsafe_allow_html=True)

# ------------------------------------------------------
# 🏷️ Header
# ------------------------------------------------------
st.markdown(
    "<h1 style='text-align:center;'>🧠 Mood Detector</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<h4 style='text-align:center; color:#D0D0D0;'>Upload an image — the app detects if your mood is Happy 😀 or Sad 😞</h4>",
    unsafe_allow_html=True
)

# ------------------------------------------------------
# 🧠 Build compatible CNN
# ------------------------------------------------------
def build_new_model():
    model = Sequential([
        Input(shape=(48, 48, 3)),
        Conv2D(16, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(2, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


@st.cache_resource
def ensure_model():
    model_path = os.path.join(os.path.dirname(__file__), "model.h5")
    if os.path.exists(model_path):
        try:
            return load_model(model_path)
        except Exception:
            os.remove(model_path)
    model = build_new_model()
    model.save(model_path)
    return model


backup_model = ensure_model()

# ------------------------------------------------------
# 🧩 Image Preprocessing
# ------------------------------------------------------
def preprocess_image(img):
    img = img.convert("RGB").resize((48, 48))
    arr = image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0) / 255.0
    return arr

# ------------------------------------------------------
# 📤 Upload + Prediction
# ------------------------------------------------------
uploaded_file = st.file_uploader("📸 Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img = Image.open(uploaded_file)
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg
    else:
        img = img.convert("RGB")

    st.image(img, caption="Uploaded Image", use_container_width=True)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        img.save(tmp.name, format="JPEG")
        temp_path = tmp.name

    with st.spinner("🔍 Analyzing your mood..."):
        try:
            result = DeepFace.analyze(img_path=temp_path, actions=['emotion'], enforce_detection=False)
            emotion_scores = result[0]['emotion']
            happy = float(emotion_scores.get('happy', 0))
            sad = float(emotion_scores.get('sad', 0))
            total = happy + sad + 1e-6
            happy_ratio = happy / total
            label = "Happy 😀" if happy_ratio >= 0.5 else "Sad 😞"
            conf = happy_ratio * 100 if happy_ratio >= 0.5 else (1 - happy_ratio) * 100
        except Exception as e:
            st.warning(f"⚠️ DeepFace failed ({e}); using backup CNN…")
            arr = preprocess_image(img)
            preds = backup_model.predict(arr)
            conf = float(np.max(preds) * 100)
            label = "Happy 😀" if np.argmax(preds) == 0 else "Sad 😞"

    st.markdown(
        f"""
        <div style='background: rgba(255,255,255,0.1);
                    border-radius: 20px;
                    padding: 25px;
                    margin-top:20px;
                    text-align:center;
                    box-shadow: 0px 4px 20px rgba(0,0,0,0.6);'>
            <h2 style='color:#FDFDFD;'>Mood: <b>{label}</b></h2>
            <h3 style='color:#E1E1E1;'>Confidence: {conf:.2f}%</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.progress(float(min(conf / 100, 1.0)))

    if "Happy" in label:
        st.success("🌞 You look cheerful today! Keep smiling!")
    else:
        st.info("💙 You seem a bit sad. Hope your day gets better!")

    os.remove(temp_path)
else:
    st.info("Please upload an image to start mood detection.")

# ------------------------------------------------------
# 🪶 Footer
# ------------------------------------------------------
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#CCCCCC;'>Developed by <b>Sanket Kshirsagar</b> — Powered by TensorFlow & DeepFace 💡</p>",
    unsafe_allow_html=True
)
