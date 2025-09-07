import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image

# Load model yang sudah dilatih (misal: model klasifikasi gambar komponen e-waste)
MODEL_PATH = "model_ewaste.h5"
LABELS = ["PCB", "Circuit Board", "CPU", "Plastik"]

model = load_model(MODEL_PATH)

def preprocess_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def classify_component(image_path):
    img_array = preprocess_image(image_path)
    predictions = model.predict(img_array)
    label_idx = np.argmax(predictions)
    label = LABELS[label_idx]
    confidence = float(predictions[0][label_idx])
    return label, confidence

# Contoh penggunaan
if __name__ == "__main__":
    image_path = "contoh_gambar.jpg"
    label, confidence = classify_component(image_path)
    print(f"Komponen terdeteksi: {label} (confidence: {confidence:.2f})")