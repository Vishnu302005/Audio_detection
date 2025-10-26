import os
import shutil
import pandas as pd

# ===== Corrected paths for TRAIN set =====
ASVSPOOF_PATH = r"D:\Datasets\LA\LA\ASVspoof2019_LA_train"  # ✅ Train audio folder
OUTPUT_PATH = r"C:\Users\PRADEEP\Downloads\NEW_PRO\audio-deepfake-detection\dataset\train"
PROTOCOL_FOLDER = r"D:\Datasets\LA\LA\ASVspoof2019_LA_cm_protocols"
PROTOCOL_FILE = os.path.join(PROTOCOL_FOLDER, "ASVspoof2019.LA.cm.train.trn.txt")  # ✅ Train protocol file
# =========================================

# Create output folders
os.makedirs(os.path.join(OUTPUT_PATH, "bonafide"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_PATH, "spoof"), exist_ok=True)

# Verify protocol file
if not os.path.exists(PROTOCOL_FILE):
    print(f"❌ Protocol file not found: {PROTOCOL_FILE}")
    exit()

# Read the TRAIN protocol file
df = pd.read_csv(PROTOCOL_FILE, sep=" ", header=None)
df.columns = ["speaker_id", "file_name", "system_id", "attack_id", "label"]

# Audio folder (contains .flac files)
audio_folder = os.path.join(ASVSPOOF_PATH, "flac")

if not os.path.exists(audio_folder):
    print(f"❌ Audio folder not found: {audio_folder}")
    exit()

# Copy files
missing_files = []
copied_count = 0

print("🔹 Preparing TRAIN set...")

for _, row in df.iterrows():
    src = os.path.join(audio_folder, f"{row.file_name}.flac")
    if not os.path.exists(src):
        missing_files.append(row.file_name)
        continue

    dst_dir = "bonafide" if row.label.lower() == "bonafide" else "spoof"
    dst = os.path.join(OUTPUT_PATH, dst_dir, f"{row.file_name}.flac")

    shutil.copy(src, dst)
    copied_count += 1

# Summary
print(f"✅ {copied_count} files copied successfully into bonafide/ and spoof/ folders for TRAIN set.")
if missing_files:
    print(f"⚠️ {len(missing_files)} files missing in TRAIN set (skipped).")
