import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications import VGG16
import os

# === LOAD MODEL AND CNN ===
model = load_model("anomaly_detector_new_1.h5")
cnn_model = VGG16(include_top=False, weights='imagenet', input_shape=(224, 224, 3))
cnn_model.trainable = False

# === EXTRACT FRAMES ===
def extract_frames(video_path, max_frames=30):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total_frames // max_frames)
    
    frames = []
    count = 0
    frame_id = 0

    while cap.isOpened() and count < max_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (224, 224))
        frames.append(frame)
        frame_id += step
        count += 1

    cap.release()
    frames = np.array(frames) / 255.0
    return frames

# === EXTRACT FEATURES ===
def extract_features(frames):
    features = cnn_model.predict(frames)
    pooled_features = np.mean(features, axis=(1, 2))
    return pooled_features

# === PREDICT VIDEO CLASS ===
def predict_video_class(video_path, threshold):
    frames = extract_frames(video_path)
    features = extract_features(frames)
    sequence = np.expand_dims(features, axis=0)
    probs = model.predict(sequence)[0]

    pred_label = "Normal" if probs[0] > probs[1] else "Abnormal"
    confidence = max(probs[0], probs[1])

    return pred_label, confidence

# === OVERLAY AND OUTPUT VIDEO ===
def label_and_display_video(input_path, output_path, label):
    cap = cv2.VideoCapture(input_path)

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Define codec and create VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Draw label
        cv2.putText(frame, f"{label}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 0, 255) if label == "Abnormal" else (0, 255, 0), 3)

        cv2.imshow('Labeled Video', frame)
        out.write(frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

# === MAIN EXECUTION ===
if __name__ == "__main__":
    input_video = r'C:\Users\Yuvanesh\Desktop\detection\video_test_2.mp4'  # Replace with your input
    output_video = 'output_labeled.mp4'

    predicted_label, conf = predict_video_class(input_video, threshold=0.5)
    print(f"Prediction: {predicted_label} (Confidence: {conf:.2f})")

    label_and_display_video(input_video, output_video, predicted_label)
