import os
import cv2
import numpy as npE

from sklearn.utils import class_weight
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, TimeDistributed, GlobalAveragePooling2D
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint

#frame extraction function
def extract_frames(video_path, max_frames=30):
    cap = cv2.VideoCapture(video_path)
    frames = []
    count = 0

    while True:
        ret, frame = cap.read()
        if not ret or count >= max_frames:
            break
        frame = cv2.resize(frame, (224, 224))
        frames.append(frame)
        count += 1

    cap.release()
    frames = np.array(frames) / 255.0  # normalize
    return frames

#feature extraction usinf CNN
cnn_model = VGG16(include_top=False, weights='imagenet', input_shape=(224, 224, 3))
cnn_model.trainable = False  # Freeze CNN

def extract_features(frames):
    features = cnn_model.predict(frames)
    pooled_features = np.mean(features, axis=(1, 2))  # shape: (num_frames, feature_dim)
    return pooled_features

#learn dataset and prepare sequences
def load_data(data_dir):
    sequences = []
    labels = []

    classes = ['Normal', 'Abnormal']
    for label_idx, class_name in enumerate(classes):
        class_path = os.path.join(data_dir, class_name)
        for file in os.listdir(class_path):
            video_path = os.path.join(class_path, file)
            frames = extract_frames(video_path)
            if len(frames) < 10:
                continue
            features = extract_features(frames)
            sequences.append(features)
            labels.append(label_idx)

    return np.array(sequences), to_categorical(labels, num_classes=2)


# Load data
X, y = load_data('videos/')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 1. Compute class weights for imbalanced data
y_train = np.array(y_train)
weights = class_weight.compute_class_weight(class_weight='balanced',
                                             classes=np.unique(y_train),
                                             y=y_train)
class_weights = {0: weights[0], 1: weights[1]}


model = Sequential([
    LSTM(64, return_sequences=False, input_shape=(X.shape[1], X.shape[2])),
    Dense(32, activation='relu'),
    Dense(2, activation='softmax')
])

model.compile(optimizer=Adam(learning_rate = 0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

#train the model
# 3. Train the model with class weights
checkpoint = ModelCheckpoint('activity_model.h5', save_best_only=True, monitor='val_loss', mode='min')
model.fit(X_train, y_train,
          epochs=10,
          batch_size=4,
          validation_data=(X_test, y_test),
          class_weight=class_weights,
          callbacks=[checkpoint])

model.save("anomaly_detector_new.h5")

#4.probability on validation
y_val_probs = model.predict(X_test)

# 5. Tune threshold using F1-score
best_thresh = 0.5
best_f1 = 0

for t in np.arange(0.1, 0.9, 0.01):
    y_pred = (y_val_probs > t).astype(int)
    f1 = f1_score(y_test, y_pred)
    if f1 > best_f1:
        best_f1 = f1
        best_thresh = t

print(f"best threshold value is : {best_thresh:.4f}")

#evaluate the model
loss, acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {acc * 100:.2f}%")

