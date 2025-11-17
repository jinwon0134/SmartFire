# create_labels_rgb.py
import os
import json

# -----------------------------
# 1️⃣ 설정
# -----------------------------
DATASET_ROOT = "dataset"   # dataset 폴더
OUTPUT_JSON = "labels.json"

# 폴더 이름 -> 라벨 이름 매핑
LABEL_MAP = {
    "good": "good",
    "Bad_low": "Bad_low",
    "Bad_high": "Bad_high",
}

# -----------------------------
# 2️⃣ 라벨 생성
# -----------------------------
data_list = []

for folder_name, label in LABEL_MAP.items():
    folder_path = os.path.join(DATASET_ROOT, folder_name)

    if not os.path.isdir(folder_path):
        print(f"⚠️ 폴더 없음: {folder_path} (스킵)")
        continue

    for fname in sorted(os.listdir(folder_path)):
        if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        img_path = os.path.join(folder_path, fname)
        img_path_json = img_path.replace("\\", "/")

        data_list.append({
            "image_path": img_path_json,
            "label": label
        })

        print(f"{fname}: {label}")

# -----------------------------
# 3️⃣ JSON 저장
# -----------------------------
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(data_list, f, indent=2, ensure_ascii=False)

print(f"\n✅ 완료! 총 {len(data_list)}개 라벨 생성 → {OUTPUT_JSON}")
