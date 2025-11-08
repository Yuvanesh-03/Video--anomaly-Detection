# Video Anomaly Detection System

A complete web-based video anomaly detection system that uses deep learning to classify videos as "Normal" or "Abnormal" based on activity patterns.

## 🌟 Features

- **Video Upload**: Drag and drop video files (MP4, AVI, MOV, MKV) for analysis
- **Real-time Webcam Detection**: Live video anomaly detection using your webcam
- **AI-Powered Analysis**: Uses VGG16 + LSTM neural network for accurate predictions
- **Confidence Scoring**: Provides confidence percentages for predictions
- **Modern Web Interface**: Responsive design with intuitive user experience
- **RESTful API**: Clean API endpoints for easy integration
- **Demo Mode**: Fallback demo functionality when model is unavailable

## 🚀 Quick Start

### Prerequisites
- Python 3.7+
- pip (Python package manager)

### Installation

1. **Clone or download the project files**
2. **Install dependencies:**
   ```bash
   pip install flask flask-cors opencv-python numpy tensorflow
   ```

3. **Ensure model file is available:**
   - Place your trained model file `anomaly_detector_new_1.h5` in the project directory
   - If the model is not available, the system will run in demo mode

4. **Run the application:**
   ```bash
   python app.py
   ```

5. **Open your browser:**
   - Navigate to `http://localhost:5000`
   - The main interface will load with video upload functionality

## 📁 Project Structure

```
detection/
├── app.py                 # Main Flask application
├── predictor.py           # Original prediction module
├── Main.py               # Model training script
├── Prediction_real_time.py # Real-time processing script
├── anomaly_detector_new_1.h5  # Trained model file
├── video_test_2.mp4      # Test video file
├── requirements.txt      # Python dependencies
└── templates/
    ├── index.html        # Main upload interface
    ├── webcam.html       # Webcam detection interface
    └── demo.html         # Interactive demo page
```

## 🖥️ User Interface

### 1. Video Upload Interface (`/`)
- Drag and drop video files or click to browse
- Supports MP4, AVI, MOV, MKV formats (max 100MB)
- Real-time processing with loading indicators
- Results display with prediction and confidence

### 2. Webcam Detection (`/webcam`)
- Real-time video analysis from your webcam
- 30-frame sliding window for predictions
- Visual indicators for "Normal" (green) and "Abnormal" (red)
- Start/stop controls

### 3. Interactive Demo (`/demo`)
- Simulated predictions for testing interface
- System feature overview
- Interactive examples

## 🔌 API Endpoints

### `GET /api/status`
Check system status and model availability
```json
{
  "status": "ready",
  "model_available": true,
  "mode": "real",
  "message": "Video anomaly detection API is running"
}
```

### `POST /api/predict`
Upload video for anomaly detection
- **Request**: Multipart form data with 'video' field
- **Response**:
```json
{
  "prediction": "Normal",
  "confidence": 87.5,
  "status": "success",
  "model_mode": "real"
}
```

### `GET /api/webcam/feed`
Live webcam video stream with overlay detection labels

## 🛠️ Technical Details

### Model Architecture
- **CNN**: VGG16 (ImageNet weights, frozen)
- **Sequence Model**: LSTM for temporal analysis
- **Input**: 30 frames (224x224x3)
- **Output**: Binary classification (Normal/Abnormal)

### Processing Pipeline
1. Frame extraction from video (max 30 frames)
2. VGG16 feature extraction
3. Temporal sequence analysis with LSTM
4. Binary classification with confidence scoring

### Performance
- Real-time processing: ~2-3 seconds per video
- Webcam detection: 30-frame windows
- Supported video formats: MP4, AVI, MOV, MKV
- Maximum file size: 100MB

## 🐛 Troubleshooting

### Common Issues

1. **Model Loading Error**
   - Ensure `anomaly_detector_new_1.h5` file exists
   - Check TensorFlow version compatibility
   - System will auto-fallback to demo mode

2. **Webcam Not Working**
   - Check camera permissions in browser
   - Ensure no other application is using the webcam
   - Try different camera index (0, 1, etc.)

3. **Video Upload Fails**
   - Check file format (must be MP4, AVI, MOV, or MKV)
   - Verify file size < 100MB
   - Ensure file is not corrupted

4. **Dependencies Missing**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

## 🎯 Usage Examples

### Web Interface
1. Open `http://localhost:5000`
2. Click "Choose Video File" or drag & drop
3. Wait for processing to complete
4. View results with prediction and confidence

### API Usage
```python
import requests

# Check status
response = requests.get('http://localhost:5000/api/status')
print(response.json())

# Upload video for prediction
with open('video.mp4', 'rb') as f:
    response = requests.post(
        'http://localhost:5000/api/predict',
        files={'video': f}
    )
    print(response.json())
```

### Webcam Testing
1. Navigate to `/webcam`
2. Click "Start Detection"
3. Allow camera permissions
4. Observe real-time analysis results

## 📊 Demo Mode

When the model is unavailable, the system operates in demo mode:
- Simulated predictions with random results
- All interface functionality preserved
- 2-second processing simulation
- Confidence scores: 70-95%

## 🔧 Customization

### Threshold Adjustment
Modify threshold in `app.py`:
```python
predicted_label, confidence = predict_video_class(temp_path, threshold=0.6)
```

### Webcam Settings
Adjust frame window size:
```python
frame_window_size = 30  # Number of frames for analysis
```

### Supported Formats
Add new video formats in `ALLOWED_EXTENSIONS`:
```python
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wmv'}
```

## 📈 Performance Optimization

- **Video Preprocessing**: Resize to 224x224 for model input
- **Frame Sampling**: Evenly distribute frames across video duration
- **Memory Management**: Clean up temporary files after processing
- **Error Handling**: Graceful fallbacks and user feedback

## 🤝 Contributing

This system provides a complete foundation for video anomaly detection:
1. Extend model capabilities
2. Add new video formats
3. Implement batch processing
4. Add user authentication
5. Enhance UI/UX design

## 📝 License

This project is provided as-is for educational and research purposes.

---

**System Status**: ✅ Operational
- Flask Server: Running on port 5000
- Model Mode: Demo (fallback active)
- Web Interface: Fully functional
- API: All endpoints responding
- Webcam: Demo mode active