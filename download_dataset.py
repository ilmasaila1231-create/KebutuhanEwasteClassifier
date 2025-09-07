from roboflow import Roboflow

# Ganti API_KEY_KAMU dengan API Key yang kamu dapat di dashboard Roboflow
rf = Roboflow(api_key="sIO2J6l1LC93eKixYbfU")

# Pilih workspace & project sesuai dataset
# Contoh: Electronic-waste-dataset di Roboflow Universe
project = rf.workspace("electronic-waste").project("electronic-waste-dataset")

# Ambil versi dataset (misalnya versi 1)
dataset = project.version(1).download("yolov8")

print("Dataset berhasil diunduh!")
print("Folder dataset:", dataset.location)
