import os
import shutil
import pandas as pd

# ===== Corrected paths for EVAL =====
ASVSPOOF_PATH = r"D:\Datasets\LA\LA\ASVspoof2019_LA_eval"
OUTPUT_PATH = r"C:\Users\PRADEEP\Downloads\NEW_PRO\audio-deepfake-detection\dataset\eval"
PROTOCOL_FOLDER = r"D:\Datasets\LA\LA\ASVspoof2019_LA_cm_protocols"
# ===========================

# Create output folders
os.makedirs(os.path.join(OUTPUT_PATH, "bonafide"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_PATH, "spoof"), exist_ok=True)

# Read the eval protocol file
protocol_file = os.path.join(PROTOCOL_FOLDER, "ASVspoof2019.LA.cm.eval.trl.txt")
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

print(f"✅ Files copied successfully into bonafide/ and spoof/ folders for EVAL set.")
if missing_files:
    print(f"⚠️ {len(missing_files)} files missing in EVAL set (skipped).")
