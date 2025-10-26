import os
import shutil
import pandas as pd

# ===== Corrected paths for DEV =====
ASVSPOOF_PATH = r"D:\Datasets\LA\LA\ASVspoof2019_LA_dev"
OUTPUT_PATH = r"C:\Users\PRADEEP\Downloads\NEW_PRO\audio-deepfake-detection\dataset\dev"
PROTOCOL_FOLDER = r"D:\Datasets\LA\LA\ASVspoof2019_LA_cm_protocols"
# ===========================

# Create output folders
os.makedirs(os.path.join(OUTPUT_PATH, "bonafide"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_PATH, "spoof"), exist_ok=True)

# Read the dev protocol file
protocol_file = os.path.join(PROTOCOL_FOLDER, "ASVspoof2019.LA.cm.dev.trl.txt")
df = pd.read_csv(protocol_file, sep=" ", header=None)
df.columns = ["speaker_id", "file_name", "system_id", "attack_id", "label"]

# Audio folder
audio_folder = os.path.join(ASVSPOOF_PATH, "flac")

# Copy files
missing_files = []
for _, row in df.iterrows():
    src = os.path.join(audio_folder, f"{row.file_name}.flac")
    if not os.path.exists(src):
        missing_files.append(row.file_name)
        continue
    dst_dir = "bonafide" if row.label == "bonafide" else "spoof"
    dst = os.path.join(OUTPUT_PATH, dst_dir, f"{row.file_name}.flac")
    shutil.copy(src, dst)

print(f"✅ Files copied successfully into bonafide/ and spoof/ folders for DEV set.")
if missing_files:
    print(f"⚠️ {len(missing_files)} files missing in DEV set (skipped).")
