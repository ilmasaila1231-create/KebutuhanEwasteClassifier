from ultralytics import YOLO

# Load model YOLO bawaan (pretrained)
model = YOLO("yolov8n.pt")

# Tes prediksi ke gambar contoh dari internet
results = model.predict(source="https://ultralytics.com/images/bus.jpg", show=True)

print("Deteksi selesai! Hasil tersimpan di folder runs/detect/predict")

