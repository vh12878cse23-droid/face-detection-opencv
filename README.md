# Face Detection using OpenCV

A complete face detection solution using OpenCV's Haar Cascade Classifiers for detecting faces, eyes, and smiles in images and real-time video streams.

## Features

- ✅ **Static Image Detection** - Detect faces in saved images
- ✅ **Real-time Webcam** - Live face detection from webcam
- ✅ **Eyes Detection** - Identify eyes within detected faces
- ✅ **Smile Detection** - Recognize smiling faces
- ✅ **Easy-to-use API** - Simple command-line interface
- ✅ **Fast Performance** - Uses pre-trained Haar Cascade models

## Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Setup

```bash
# Clone the repository
git clone https://github.com/vh12878cse23-droid/face-detection-opencv.git
cd face-detection-opencv

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Basic Face Detection (Image)

```bash
python face_detection.py image.jpg
```

This will:
1. Load the image
2. Detect all faces
3. Draw rectangles around detected faces
4. Display the result
5. Save the annotated image as `image_detected.jpg`

### Real-time Webcam Detection

```bash
python face_detection.py
```

This will:
1. Open your default webcam
2. Show live face detection
3. Display face count in real-time
4. Press 'q' to quit

### Advanced Detection (Faces, Eyes, and Smiles)

```bash
# Static image with all features
python advanced_face_detection.py image.jpg

# Real-time webcam with all features
python advanced_face_detection.py
```

## How It Works

### Haar Cascade Classifiers

The project uses OpenCV's pre-trained **Haar Cascade** classifiers:

- `haarcascade_frontalface_default.xml` - Detects frontal faces
- `haarcascade_eye.xml` - Detects eyes
- `haarcascade_smile.xml` - Detects smiles

### Detection Pipeline

```
1. Load Image/Webcam Frame
   ↓
2. Convert to Grayscale (faster processing)
   ↓
3. Apply Cascade Classifier
   ↓
4. Draw Rectangles around Detections
   ↓
5. Display/Save Results
```

## Parameter Tuning

You can adjust detection sensitivity by modifying these parameters in the code:

```python
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.3,      # Image pyramid scaling (1.1-1.4)
    minNeighbors=5,       # Quality filter (4-6 typical)
    minSize=(30, 30)      # Minimum face size in pixels
)
```

### Parameter Guide

| Parameter | Effect | Adjust When |
|-----------|--------|-------------|
| `scaleFactor` | Speed & accuracy trade-off | Increase for speed, decrease for accuracy |
| `minNeighbors` | Reduce false positives | Increase to be more strict |
| `minSize` | Minimum detection size | Increase if detecting small objects |

## Project Structure

```
face-detection-opencv/
├── face_detection.py           # Basic face detection
├── advanced_face_detection.py  # Advanced with eyes & smiles
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Example Output

### Image Detection
```
Detected 3 face(s)
Result saved to image_detected.jpg
```

### Webcam Detection
```
Webcam face detection. Press 'q' to quit.
Faces: 2
Eyes: 4
Smiles: 2
```

## Performance Tips

1. **Use grayscale** - Faster than color images
2. **Adjust minSize** - Skip small faces if not needed
3. **Optimize scaleFactor** - Affects detection speed
4. **Lower resolution** - Resize input for real-time performance

## Limitations

- Works best with frontal faces
- Requires good lighting conditions
- May have false positives/negatives
- Not suitable for profile or angled faces

## Improving Accuracy

For better results, consider:
1. Using **Deep Learning** (YOLO, R-CNN)
2. Using **dlib** library for more accurate detection
3. Combining multiple cascade classifiers
4. Using face recognition (not just detection)

## Dependencies

- **opencv-python** - Computer vision library
- **numpy** - Numerical computing

## License

This project is provided as-is for educational purposes.

## Troubleshooting

### Webcam not detected
```bash
# Check if webcam is available
python -c "import cv2; cap = cv2.VideoCapture(0); print('Webcam OK' if cap.isOpened() else 'Webcam failed')"
```

### Image file not found
- Ensure the image path is correct
- Use absolute paths if relative paths don't work
- Supported formats: JPG, PNG, BMP

### No faces detected
- Ensure good lighting conditions
- Try adjusting `scaleFactor` and `minNeighbors`
- Test with a clear frontal face image

## Future Enhancements

- [ ] Face recognition (identify individuals)
- [ ] Emotion detection
- [ ] Face count statistics
- [ ] Batch processing
- [ ] Web interface
- [ ] TensorFlow/PyTorch models

## Contributing

Feel free to fork this repository and submit pull requests!

---

**Happy coding! 🚀**
