# predict_folder.py
import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model

MODEL_PATH = "smoking_zone_classifier.h5"
IMG_SIZE = (224, 224)

# 모델 로드
model = load_model(MODEL_PATH)

def preprocess_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError("이미지를 읽을 수 없습니다: " + img_path)
    img = cv2.resize(img, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def predict_image(img_path):
    x = preprocess_image(img_path)
    prob = model.predict(x)[0]
    pred_idx = np.argmax(prob)
    label_map = ["good", "Bad_low", "Bad_high"]
    pred_label = label_map[pred_idx]
    return pred_label, prob

# -------------------------------
# 폴더 단위 예측
# -------------------------------
if __name__ == "__main__":
    test_folder = "images/"  # 예측할 이미지 폴더

    for fname in os.listdir(test_folder):
        if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        img_path = os.path.join(test_folder, fname)
        try:
            pred, prob = predict_image(img_path)
            print(f"{fname}: 상태={pred}, 확률={prob}")
        except Exception as e:
            print(f"❌ 예측 실패: {fname} ({e})")
