import streamlit as st
import torch
import numpy as np
import librosa
import torch.nn.functional as F
import sounddevice as sd
import tempfile
import pickle
import scipy.io.wavfile as wav

# -----------------------------
# INIT SESSION STATE
# -----------------------------
if "prediction" not in st.session_state:
    st.session_state["prediction"] = None

# -----------------------------
# Load model
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from model import MusicGenreCNN

model = MusicGenreCNN(num_classes=10)
model.load_state_dict(torch.load("music_genre_model.pth", map_location=device))
model.to(device)
model.eval()

with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# -----------------------------
# Preprocessing
# -----------------------------
def preprocess_audio(file_path, sr=22050, duration=4):
    y, sr = librosa.load(file_path, sr=sr)
    samples_per_segment = sr * duration

    segments = []

    for start in range(0, len(y) - samples_per_segment + 1, samples_per_segment):
        segment = y[start:start + samples_per_segment]

        mel_spec = librosa.feature.melspectrogram(
            y=segment, sr=sr, n_fft=2048, hop_length=512, n_mels=128
        )

        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        tensor = torch.tensor(mel_spec_db).unsqueeze(0).unsqueeze(0)
        tensor = F.interpolate(tensor, size=(150,150), mode='bilinear', align_corners=False)

        segments.append(tensor)

    return segments

# -----------------------------
# Prediction
# -----------------------------
def predict(file_path):
    segments = preprocess_audio(file_path)

    predictions = []

    with torch.no_grad():
        for segment in segments:
            segment = segment.to(device)

            output = model(segment)
            probs = torch.softmax(output, dim=1)

            pred = torch.argmax(probs, dim=1).item()
            confidence = torch.max(probs).item()

            predictions.append((pred, confidence))

    preds = [p[0] for p in predictions]
    final_pred = max(set(preds), key=preds.count)

    genre = label_encoder.inverse_transform([final_pred])[0]

    return genre

# -----------------------------
# Record audio
# -----------------------------
def record_audio(duration=4, sr=22050):
    import time

    st.session_state["prediction"] = None

    status = st.empty()
    status.info("🎤 Recording will start...")

    time.sleep(1)

    status.info("🎤 Recording NOW...")

    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1)
    sd.wait()

    status.success("✅ Recording complete!")

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    wav.write(temp_file.name, sr, audio)

    return temp_file.name

# -----------------------------
# UI
# -----------------------------
st.set_page_config(
    page_title="Music Genre Classifier",
    page_icon="🎵"
)
st.title("🎧 Music Genre Classifier")
st.write("Upload audio or record from microphone")

col1, col2, col3 = st.columns([1, 0.2, 1])

# -------- Upload option --------
with col1:
    st.subheader("📂 Upload Audio")
    uploaded_file = st.file_uploader("Upload any audio file here", type=["wav", "mp3"])

    if uploaded_file is not None:
        st.session_state["prediction"] = None

        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        temp_file.write(uploaded_file.read())

        # st.audio(temp_file.name)

        with st.spinner("Analyzing uploaded audio..."):
            st.session_state["prediction"] = predict(temp_file.name)

with col2:
    st.markdown("<h2 style='text-align: center;'>OR</h2>", unsafe_allow_html=True)

# -------- Record option --------
with col3:
    st.subheader("🎤 Record Audio")
    status = st.empty()

    audio_data = st.audio_input("Click the microphone to start/stop")

    # When recording is submitted
    if audio_data is not None:
        status.info("🎙️ Recording complete. Analyzing...")

        st.session_state["prediction"] = None

        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        temp_file.write(audio_data.getbuffer())

        # st.audio(temp_file.name)

        # Predict
        with st.spinner("Analyzing..."):
            st.session_state["prediction"] = predict(temp_file.name)

        # Clear status message after prediction
        status.empty()

# -------- Show result --------
if st.session_state["prediction"] is not None:
    st.success(f"🎶 Predicted Genre: {st.session_state['prediction']}")