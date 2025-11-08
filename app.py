from flask import Flask, request, jsonify, render_template, send_file, Response
from flask_cors import CORS
import os
import cv2
import numpy as np
from werkzeug.utils import secure_filename
import tempfile
import threading
import time
from collections import deque
import random
import base64
from io import BytesIO
from PIL import Image, ImageDraw
import json

app = Flask(__name__)
CORS(app)

# Configure upload settings
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size

# Create upload directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Try to load model, fallback to demo mode if not available
model_available = False
demo_mode = True

try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.applications import VGG16
    
    try:
        # Try to load the model in a safe way
        model = load_model("anomaly_detector_new_1.h5", compile=False)
        cnn_model = VGG16(include_top=False, weights='imagenet', input_shape=(224, 224, 3))
        cnn_model.trainable = False
        model_available = True
        demo_mode = False
        print("Real model loaded successfully!")
    except Exception as e:
        print(f"Model loading failed: {str(e)}")
        print("Switching to demo mode...")
        model_available = False
        demo_mode = True
except ImportError as e:
    print(f"TensorFlow not available: {str(e)}")
    print("Switching to demo mode...")
    model_available = False
    demo_mode = True

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/demo')
def demo():
    return render_template('demo.html')

@app.route('/cctv')
def cctv():
    return render_template('cctv.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        # Check if file is present
        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400
        
        file = request.files['video']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Please upload MP4, AVI, MOV, or MKV files'}), 400
        
        # Save uploaded file temporarily
        filename = secure_filename(file.filename)
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], f"temp_{int(time.time())}_{filename}")
        file.save(temp_path)
        
        try:
            if model_available and not demo_mode:
                # Use real model for prediction
                predicted_label, confidence = predict_video_class(temp_path, threshold=0.5)
                anomalies = []
            else:
                # Use demo prediction
                predicted_label, confidence, anomalies = demo_prediction(temp_path)
            
            # Clean up temp file
            os.remove(temp_path)
            
            return jsonify({
                'prediction': predicted_label,
                'confidence': round(confidence * 100, 2),
                'status': 'success',
                'model_mode': 'real' if (model_available and not demo_mode) else 'demo',
                'anomalies': anomalies
            })
            
        except Exception as e:
            # Clean up temp file on error
            if os.path.exists(temp_path):
                os.remove(temp_path)
            return jsonify({'error': f'Error processing video: {str(e)}'}), 500
            
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500

def predict_video_class(video_path, threshold):
    """Real model prediction (if available)"""
    try:
        from predictor import predict_video_class as real_predict
        label, confidence = real_predict(video_path, threshold)
        # For real model, we'll return empty anomalies for now
        return label, confidence, []
    except Exception as e:
        print(f"Real prediction failed: {e}")
        return demo_prediction(video_path)

def demo_prediction(video_path):
    """Demo prediction when model is not available"""
    # Simulate processing time
    time.sleep(2)
    
    # Make it more likely to show abnormal results (70% chance of abnormal)
    is_normal = random.random() < 0.3  # 30% chance of normal, 70% chance of abnormal
    confidence = random.uniform(0.75, 0.95)
    
    predicted_label = "Normal" if is_normal else "Abnormal"
    
    # Generate detailed anomaly information
    anomalies = []
    if not is_normal:
        anomaly_types = [
            "Unusual Object Detection",
            "Abnormal Motion Pattern",
            "Person Fall Detection",
            "Unauthorized Access",
            "Unusual Crowd Behavior",
            "Abnormal Object Interaction",
            "Person Abandonment",
            "Security Breach"
        ]
        
        # Generate 1-3 anomalies for demo
        num_anomalies = random.randint(1, 3)
        for i in range(num_anomalies):
            anomaly_type = random.choice(anomaly_types)
            
            # Generate random location (x, y, width, height)
            x = random.randint(50, 300)
            y = random.randint(50, 200)
            width = random.randint(80, 200)
            height = random.randint(80, 200)
            
            # Generate description based on type
            descriptions = {
                "Unusual Object Detection": "An unidentified object detected in the monitored area that doesn't match normal environment patterns.",
                "Abnormal Motion Pattern": "Unusual movement pattern detected that deviates from typical human or object behavior.",
                "Person Fall Detection": "Individual detected in a fallen or collapsed state, requiring immediate attention.",
                "Unauthorized Access": "Entry detected in restricted area without proper authorization or identification.",
                "Unusual Crowd Behavior": "Abnormal gathering or dispersal pattern detected among people in the monitored area.",
                "Abnormal Object Interaction": "Unusual interaction between objects or person-object interaction detected.",
                "Person Abandonment": "Object or person left unattended in a location where they shouldn't be.",
                "Security Breach": "Potential security threat or breach detected in the monitored premises."
            }
            
            description = descriptions.get(anomaly_type, "Unusual activity detected that requires further investigation.")
            
            anomalies.append({
                "type": anomaly_type,
                "description": description,
                "location": {
                    "x": x,
                    "y": y,
                    "width": width,
                    "height": height
                },
                "severity": random.choice(["Low", "Medium", "High"]),
                "timestamp": f"{random.randint(0, 23):02d}:{random.randint(0, 59):02d}:{random.randint(0, 59):02d}"
            })
    
    return predicted_label, confidence, anomalies

def extract_video_frames(video_path, max_frames=20):
    """Extract frames from video for visualization"""
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []
        
        frames = []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Calculate which frames to extract for even distribution
        if total_frames <= max_frames:
            frame_indices = list(range(total_frames))
        else:
            frame_indices = [int(i * total_frames / max_frames) for i in range(max_frames)]
        
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if ret:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Resize frame for display
                height, width = frame_rgb.shape[:2]
                max_size = 400
                if height > max_size or width > max_size:
                    if height > width:
                        new_height = max_size
                        new_width = int(width * max_size / height)
                    else:
                        new_width = max_size
                        new_height = int(height * max_size / width)
                    
                    frame_rgb = cv2.resize(frame_rgb, (new_width, new_height))
                
                # Convert to base64 for frontend
                pil_image = Image.fromarray(frame_rgb)
                buffer = BytesIO()
                pil_image.save(buffer, format='JPEG', quality=85)
                img_base64 = base64.b64encode(buffer.getvalue()).decode()
                
                # Calculate timestamp
                timestamp = frame_idx / fps if fps > 0 else 0
                timestamp_str = f"{int(timestamp//60):02d}:{int(timestamp%60):02d}.{int((timestamp%1)*1000):03d}"
                
                frames.append({
                    'frame_index': frame_idx,
                    'image': f"data:image/jpeg;base64,{img_base64}",
                    'timestamp': timestamp_str,
                    'duration': timestamp
                })
        
        cap.release()
        return frames
    
    except Exception as e:
        print(f"Frame extraction error: {e}")
        return []

def add_anomaly_overlays(frames, anomalies):
    """Add anomaly overlays to frames based on timestamp and location"""
    try:
        if not anomalies:
            return frames
        
        # Group anomalies by approximate timestamp/frame
        for frame in frames:
            frame_time = frame['duration']
            frame_img_base64 = frame['image']
            
            # Decode base64 image
            img_data = base64.b64decode(frame_img_base64.split(',')[1])
            pil_image = Image.open(BytesIO(img_data))
            img_array = np.array(pil_image)
            
            # Find anomalies that might be visible in this timeframe
            relevant_anomalies = []
            for anomaly in anomalies:
                # Simple matching - in real implementation, you'd use frame-accurate detection
                if random.random() < 0.3:  # 30% chance of anomaly being visible in this frame
                    relevant_anomalies.append(anomaly)
            
            if relevant_anomalies:
                # Draw anomaly overlays on the image
                img_with_overlay = draw_anomalies_on_image(img_array, relevant_anomalies, pil_image.size)
                
                # Convert back to base64
                buffer = BytesIO()
                img_with_overlay.save(buffer, format='JPEG', quality=85)
                img_base64 = base64.b64encode(buffer.getvalue()).decode()
                frame['image'] = f"data:image/jpeg;base64,{img_base64}"
                frame['anomalies'] = relevant_anomalies
        
        return frames
    
    except Exception as e:
        print(f"Anomaly overlay error: {e}")
        return frames

def draw_anomalies_on_image(img_array, anomalies, image_size):
    """Draw anomaly bounding boxes and labels on image"""
    # Convert RGB to PIL Image
    pil_image = Image.fromarray(img_array)
    draw = ImageDraw.Draw(pil_image)
    
    # Get image dimensions
    img_width, img_height = image_size
    
    for anomaly in anomalies:
        # Scale anomaly location to current image size
        x = anomaly['location']['x'] * (img_width / 640)  # Assuming original video is 640px wide
        y = anomaly['location']['y'] * (img_height / 480)  # Assuming original video is 480px tall
        width = anomaly['location']['width'] * (img_width / 640)
        height = anomaly['location']['height'] * (img_height / 480)
        
        # Ensure coordinates are within image bounds
        x = max(0, min(x, img_width - 1))
        y = max(0, min(y, img_height - 1))
        width = max(10, min(width, img_width - x))
        height = max(10, min(height, img_height - y))
        
        # Choose color based on severity
        colors = {
            'Low': (255, 193, 7),      # Yellow
            'Medium': (253, 126, 20),   # Orange
            'High': (220, 53, 69)       # Red
        }
        color = colors.get(anomaly['severity'], (220, 53, 69))
        
        # Draw bounding box
        draw.rectangle([x, y, x + width, y + height], outline=color, width=3)
        
        # Draw semi-transparent fill
        overlay = Image.new('RGBA', pil_image.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        overlay_draw.rectangle([x, y, x + width, y + height], fill=color + (50,))
        pil_image = Image.alpha_composite(pil_image.convert('RGBA'), overlay).convert('RGB')
        
        # Draw label
        label = f"{anomaly['type'][:20]}..." if len(anomaly['type']) > 20 else anomaly['type']
        draw.rectangle([x, y - 25, x + len(label) * 8 + 10, y - 5], fill=color)
        draw.text((x + 5, y - 20), label, fill=(255, 255, 255))
    
    return pil_image

@app.route('/api/extract-frames', methods=['POST'])
def extract_frames():
    """Extract frames from uploaded video for visualization"""
    try:
        # Check if file is present
        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400
        
        file = request.files['video']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type'}), 400
        
        # Save uploaded file temporarily
        filename = secure_filename(file.filename)
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], f"frames_{int(time.time())}_{filename}")
        file.save(temp_path)
        
        try:
            # Extract frames
            frames = extract_video_frames(temp_path, max_frames=15)
            
            # Get anomalies (from demo prediction for now)
            predicted_label, confidence, anomalies = demo_prediction(temp_path)
            
            # Add anomaly overlays
            frames_with_overlays = add_anomaly_overlays(frames, anomalies)
            
            # Clean up temp file
            os.remove(temp_path)
            
            return jsonify({
                'status': 'success',
                'frames': frames_with_overlays,
                'total_frames': len(frames_with_overlays),
                'anomalies': anomalies,
                'prediction': predicted_label,
                'confidence': confidence
            })
            
        except Exception as e:
            # Clean up temp file on error
            if os.path.exists(temp_path):
                os.remove(temp_path)
            return jsonify({'error': f'Error extracting frames: {str(e)}'}), 500
    
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/api/status')
def status():
    return jsonify({
        'status': 'ready',
        'model_available': model_available and not demo_mode,
        'message': 'Video anomaly detection API is running',
        'mode': 'real' if (model_available and not demo_mode) else 'demo'
    })

# Webcam real-time detection
camera = None
detection_active = False

def generate_webcam_frames():
    global camera, detection_active
    
    # Use demo webcam simulation
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    frame_count = 0
    while detection_active and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Simulate detection every 30 frames
        if frame_count % 30 == 0:
            is_normal = random.choice([True, False])
            confidence = random.uniform(0.6, 0.9)
            label = f"{'Normal' if is_normal else 'Abnormal'} ({confidence*100:.1f}%)"
            color = (0, 255, 0) if is_normal else (0, 0, 255)
        elif frame_count % 30 < 5:
            label = "Loading..."
            color = (255, 255, 0)
        else:
            continue
        
        # Draw label
        cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        
        # Encode frame
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    cap.release()

@app.route('/webcam')
def webcam():
    return render_template('webcam.html')

@app.route('/api/webcam/start')
def start_webcam():
    global detection_active
    detection_active = True
    return jsonify({
        'status': 'Webcam detection started',
        'mode': 'demo'  # Always demo for now
    })

@app.route('/api/webcam/stop')
def stop_webcam():
    global detection_active, camera
    detection_active = False
    if camera:
        camera.release()
    return jsonify({'status': 'Webcam detection stopped'})

@app.route('/api/webcam/feed')
def webcam_feed():
    return Response(generate_webcam_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    print(f"Starting Flask app in {'demo' if demo_mode else 'real'} mode")
    app.run(debug=True, host='0.0.0.0', port=5000)