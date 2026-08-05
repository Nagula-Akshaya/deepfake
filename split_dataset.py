import os
import json
import shutil

source = "train_sample_videos"
real_path = "dataset/real"
fake_path = "dataset/fake"

os.makedirs(real_path, exist_ok=True)
os.makedirs(fake_path, exist_ok=True)

with open(os.path.join(source, "metadata.json")) as f:
    data = json.load(f)

for video, info in data.items():
    src = os.path.join(source, video)

    if info["label"] == "REAL":
        shutil.copy(src, os.path.join(real_path, video))
    else:
        shutil.copy(src, os.path.join(fake_path, video))

print("Done splitting dataset")