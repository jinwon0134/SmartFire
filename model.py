# train_classifier.py
import json
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models

LABEL_JSON = "labels.json"
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10

# 1) 라벨 JSON 불러오기
with open(LABEL_JSON, "r", encoding="utf-8") as f:
    data_list = json.load(f)

image_paths = []
labels = []

label_to_idx = {"good": 0, "Bad_low": 1, "Bad_high": 2}

for item in data_list:
    image_paths.append(item["image_path"])
    labels.append(label_to_idx[item["label"]])

# 2) 이미지 로딩 함수
def load_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img / 255.0

# 3) 전체 이미지 배열 만들기
images = np.array([load_image(p) for p in image_paths])
labels = np.array(labels)

# 4) Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    images, labels, test_size=0.2, random_state=42
)

# 5) 모델 구성 (MobileNetV2 Transfer Learning)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # Feature extractor로만 사용

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dense(3, activation="softmax")  # good / Bad_low / Bad_high
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# 6) 모델 학습
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

# 7) 모델 저장
model.save("smoking_zone_classifier.h5")

print("\n🎉 학습 완료! 모델 저장됨 → smoking_zone_classifier.h5")
