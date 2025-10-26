

import streamlit as st
import numpy as np
import librosa
from tensorflow.keras.models import load_model

# ===== Configuration =====
MODEL_PATH = "audio_classifier.h5"
SAMPLE_RATE = 16000
DURATION = 5
N_MELS = 128
MAX_TIME_STEPS = 109

# ===== Load model =====
@st.cache_resource
def load_audio_model():
    return load_model(MODEL_PATH)


model = load_audio_model()

# ===== UI =====
st.title("🎙️ Deepfake Audio Detection")
st.write("Upload an audio file (.wav or .flac) to check if it is **Real** or **Fake**.")

uploaded_file = st.file_uploader("Choose an audio file", type=["wav", "flac"])

def preprocess_audio(file_path):
    audio, _ = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)
    mel_spec = librosa.feature.melspectrogram(y=audio, sr=SAMPLE_RATE, n_mels=N_MELS)
    mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    if mel_spec.shape[1] < MAX_TIME_STEPS:
        mel_spec = np.pad(mel_spec, ((0, 0), (0, MAX_TIME_STEPS - mel_spec.shape[1])), mode='constant')
    else:
        mel_spec = mel_spec[:, :MAX_TIME_STEPS]
    mel_spec = mel_spec[np.newaxis, :, :, np.newaxis]
    return mel_spec

if uploaded_file is not None:
    with open("temp_audio.flac", "wb") as f:
        f.write(uploaded_file.read())

    st.audio("temp_audio.flac")

    X_input = preprocess_audio("temp_audio.flac")
    y_pred = model.predict(X_input)
    pred_class = np.argmax(y_pred, axis=1)[0]
    confidence = float(np.max(y_pred)) * 100

    label = "🟢 Real (Bonafide)" if pred_class == 1 else "🔴 Fake (Spoof)"
    st.subheader(label)
    st.write(f"**Confidence:** {confidence:.2f}%")
