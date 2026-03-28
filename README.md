# 🎧 Music Genre Classification System

A deep learning-based application that classifies music into genres using audio signals. The system converts audio into Mel spectrograms and uses a Convolutional Neural Network (CNN) to predict the genre.

---

## 🚀 Features

- 🎤 Real-time audio recording via microphone
- 📂 Upload audio files (`.wav`, `.mp3`)
- 🧠 Deep learning-based genre classification
- 🎯 High accuracy model
- 🌐 Interactive web UI built with Streamlit

---

## 📊 Model Performance

- **Dataset Used:** GTZAN Music Genre Dataset
- **Model Type:** Convolutional Neural Network (CNN)
- **Accuracy:** **94.71%**

---

## 🧠 How It Works

1. Audio input (uploaded or recorded)
2. Audio is split into 4-second segments
3. Each segment is converted into a **Mel spectrogram**
4. Spectrograms are resized to `(150, 150)`
5. CNN extracts features and predicts genre
6. Final genre is decided using **majority voting**

---

## 🏗️ Project Structure

```
├── src/
│   ├── app.py                  # Streamlit app
│   ├── model.py                # CNN architecture
│
├── dataset/                    # Dataset (not included)
├── requirements.txt            # Dependencies
├── train.py                    # Training script
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/yuashi/music_genre_classifier.git
cd music_genre_classifier
```

---

### 2. Create virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/Mac
.venv\Scripts\activate      # Windows
```

---

### 3. Install dependencies

```bash
pip install -r requirements.txt
# pytorch gpu
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# or cpu version
pip install torch
```

---

## 🧪 Training the Model

### Step 1: Prepare Dataset

- Download the [**GTZAN Music Genre Dataset**](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification)
- Place it inside:

```
dataset/
```

---

### Step 2: Preprocess Audio and Train the Model

- Run the cells in order in train.ipynb :

This will:

- Preprocess the dataset
- Train CNN model
- Save model as `music_genre_model.pth`
- Save label encoder as `label_encoder.pkl`

---

## ▶️ Running the Application

```bash
streamlit run src/app.py
```

---

## 🎮 How to Use

- Upload an audio file OR
- Record audio using microphone
- Click predict
- View predicted genre instantly 🎶

---

## 🧠 Model Architecture

- 5 Convolutional blocks
- Increasing filters: 32 → 64 → 128 → 256 → 512
- MaxPooling + Dropout for regularization
- Fully connected dense layers for classification

---

## 📦 Tech Stack

- Python
- PyTorch
- Librosa
- NumPy
- Streamlit

---

## ⚠️ Notes

- Ensure audio preprocessing during inference matches training
- Model expects input shape `(1, 150, 150)`
- Use GPU for faster training (optional but recommended)

---

## 🚀 Future Roadmap

- 🔄 Implement **CRNN (Convolutional Recurrent Neural Network)** for improved temporal modeling
- 🎨 Enhance UI with better visualizations
- 🌐 Deploy application online
- 🎧 Real-time streaming classification

---

## 💡 Author

https://github.com/yuashi
