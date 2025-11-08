import cv2
import numpy as np
from collections import deque
from tensorflow.keras.models import load_model
from tensorflow.keras.applications import VGG16

# Load trained model
model = load_model("anomaly_detector_new_1.h5")

# Load CNN feature extractor
cnn_model = VGG16(include_top=False, weights='imagenet', input_shape=(224, 224, 3))
cnn_model.trainable = False

# Parameters
frame_window_size = 30
threshold = 0.5  # Change based on your best threshold
frame_queue = deque(maxlen=frame_window_size)

# Feature extractor
def extract_features(frames):
    frames = np.array(frames) / 255.0
    features = cnn_model.predict(frames)
    pooled_features = np.mean(features, axis=(1, 2))
    return pooled_features

# Open webcam or video file
cap = cv2.VideoCapture(r"video_test_2.mp4")  # For webcam, or use: cv2.VideoCapture("video.mp4")

# Get video properties for saving
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25  # fallback fps
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('real_time_labeled_output.mp4', fourcc, fps, (width, height))
count = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    resized = cv2.resize(frame, (224, 224))
    frame_queue.append(resized)

    # Predict when enough frames collected
    if len(frame_queue) == frame_window_size:
        features = extract_features(list(frame_queue))
        features_sequence = np.expand_dims(features, axis=0)
        
        probs = model.predict(features_sequence)[0]
        predicted_label = "Normal" if probs[0] > probs[1] else "Abnormal"
        color = (0, 255, 0) if predicted_label == "Normal" else (0, 0, 255)
        label_text = f"{predicted_label} ({max(probs)*100:.1f}%)"
    else:
        label_text = "Loading..."  # Until buffer is filled
        color = (255, 255, 0)

    # Display label
    cv2.putText(frame, label_text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    #cv2.imshow("Live Anomaly Detection", frame)
    out.write(frame)

    #complete percentage
    count += 1
    print(f"{count/cap.get(cv2.CAP_PROP_FRAME_COUNT)*100:.3f}% LOADED")

    
    # if cv2.waitKey(1) & 0xFF == ord('q'):
    #     break

cap.release()
cv2.destroyAllWindows()
