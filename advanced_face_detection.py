import cv2
import numpy as np
from pathlib import Path

class FaceDetector:
    """Advanced face detection with multiple cascade classifiers."""
    
    def __init__(self):
        """Initialize face detector with multiple cascade classifiers."""
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        self.smile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_smile.xml'
        )
    
    def detect_faces_with_features(self, image_path):
        """
        Detect faces and facial features (eyes, smile).
        
        Args:
            image_path (str): Path to the image file
        
        Returns:
            tuple: (annotated image, detection results)
        """
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"Error: Could not read image from {image_path}")
            return None, {}
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray, 1.3, 5, minSize=(30, 30)
        )
        
        results = {
            'faces': len(faces),
            'eyes': 0,
            'smiles': 0,
            'face_regions': []
        }
        
        # Process each detected face
        for (x, y, w, h) in faces:
            # Draw face rectangle
            cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), 2)
            
            roi_gray = gray[y:y + h, x:x + w]
            roi_color = image[y:y + h, x:x + w]
            
            # Detect eyes within face region
            eyes = self.eye_cascade.detectMultiScale(roi_gray)
            results['eyes'] += len(eyes)
            
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)
            
            # Detect smile within face region
            smiles = self.smile_cascade.detectMultiScale(
                roi_gray, scaleFactor=1.8, minNeighbors=20, minSize=(25, 25)
            )
            results['smiles'] += len(smiles)
            
            for (sx, sy, sw, sh) in smiles:
                cv2.rectangle(roi_color, (sx, sy), (sx + sw, sy + sh), (0, 0, 255), 2)
            
            results['face_regions'].append({'x': x, 'y': y, 'w': w, 'h': h})
        
        return image, results
    
    def detect_faces_webcam_advanced(self):
        """Real-time detection with faces and facial features."""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("Advanced webcam detection. Press 'q' to quit.")
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(
                gray, 1.3, 5, minSize=(30, 30)
            )
            
            face_count = len(faces)
            eye_count = 0
            smile_count = 0
            
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                
                roi_gray = gray[y:y + h, x:x + w]
                roi_color = frame[y:y + h, x:x + w]
                
                # Detect eyes
                eyes = self.eye_cascade.detectMultiScale(roi_gray)
                eye_count += len(eyes)
                
                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)
                
                # Detect smile
                smiles = self.smile_cascade.detectMultiScale(
                    roi_gray, scaleFactor=1.8, minNeighbors=20, minSize=(25, 25)
                )
                smile_count += len(smiles)
                
                for (sx, sy, sw, sh) in smiles:
                    cv2.rectangle(roi_color, (sx, sy), (sx + sw, sy + sh), (0, 0, 255), 2)
            
            # Display statistics
            cv2.putText(frame, f'Faces: {face_count}', (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            cv2.putText(frame, f'Eyes: {eye_count}', (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f'Smiles: {smile_count}', (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            cv2.imshow('Advanced Face Detection', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    import sys
    
    detector = FaceDetector()
    
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        result_image, results = detector.detect_faces_with_features(image_path)
        
        if result_image is not None:
            print(f"\nDetection Results:")
            print(f"  Faces detected: {results['faces']}")
            print(f"  Eyes detected: {results['eyes']}")
            print(f"  Smiles detected: {results['smiles']}")
            
            cv2.imshow('Advanced Face Detection', result_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            output_path = image_path.replace('.', '_advanced.')
            cv2.imwrite(output_path, result_image)
            print(f"\nResult saved to {output_path}")
    else:
        detector.detect_faces_webcam_advanced()
