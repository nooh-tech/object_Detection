"""
YOLOv8 Manufacturing Defect Detection System
Specialized for real-time camera feed processing in industrial environments
"""

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import time
import json
from datetime import datetime
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional
import threading
import queue

class ManufacturingDefectDetector:
    """
    Advanced YOLOv8-based defect detection system for manufacturing quality control
    """
    
    def __init__(self, model_path: str = 'yolov8x.pt', device: str = 'auto'):
        """
        Initialize the defect detection system
        
        Args:
            model_path: Path to YOLOv8 model weights (use custom trained model for best results)
            device: Device for inference ('cpu', 'cuda', 'auto')
        """
        self.setup_logging()
        
        # Detection configuration optimized for manufacturing defects
        self.config = {
            'confidence_threshold': 0.6,  # High confidence for critical defects
            'iou_threshold': 0.5,         # Precise defect boundary detection
            'max_detections': 20,         # Maximum defects per frame
            'image_size': 640,            # Input image size for YOLOv8
            'agnostic_nms': False,        # Class-aware NMS for better defect classification
            'augment': False,             # Disable augmentation for consistent results
        }
        
        # Initialize model
        self.model = self.load_model(r"C:\Users\kamal\OneDrive\Documents\object\yolov8x.pt", device)


        
        # Performance tracking
        self.fps_counter = 0
        self.last_fps_time = time.time()
        self.avg_fps = 0
        self.detection_history = []
        
        # Thread-safe result storage
        self.result_queue = queue.Queue(maxsize=100)
        self.is_running = False
        
        self.logger.info(f"Manufacturing Defect Detector initialized with device: {self.model.device}")
    
    def setup_logging(self):
        """Setup logging for defect detection monitoring"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('defect_detection.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def load_model(self, model_path: str, device: str) -> YOLO:
        """
        Load and configure YOLOv8 model for manufacturing defect detection
        
        Args:
            model_path: Path to model weights
            device: Inference device
            
        Returns:
            Configured YOLO model
        """
        try:
            # Load YOLOv8 model
            model = YOLO(model_path)
            
            # Auto-detect optimal device
            if device == 'auto':
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
            
            # Move model to device
            model.to(device)
            
            self.logger.info(f"Model loaded successfully on {device}")
            return model
            
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise
    
    def configure_detection_parameters(self, **kwargs):
        """
        Update detection configuration parameters
        
        Args:
            **kwargs: Configuration parameters to update
        """
        self.config.update(kwargs)
        self.logger.info(f"Detection parameters updated: {kwargs}")
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess camera frame for optimal defect detection
        
        Args:
            frame: Raw camera frame
            
        Returns:
            Preprocessed frame
        """
        # Ensure frame is in correct format
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            # Convert BGR to RGB for YOLOv8
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Optional: Apply noise reduction for better detection
        # frame = cv2.bilateralFilter(frame, 9, 75, 75)
        
        return frame
    
    def detect_defects(self, frame: np.ndarray) -> Dict:
        """
        Perform defect detection on a single frame
        
        Args:
            frame: Input frame for detection
            
        Returns:
            Detection results dictionary
        """
        try:
            start_time = time.time()
            
            # Preprocess frame
            processed_frame = self.preprocess_frame(frame)
            
            # Run inference
            results = self.model(
                processed_frame,
                conf=self.config['confidence_threshold'],
                iou=self.config['iou_threshold'],
                max_det=self.config['max_detections'],
                imgsz=self.config['image_size'],
                agnostic_nms=self.config['agnostic_nms'],
                augment=self.config['augment'],
                verbose=False
            )
            
            # Process results
            detection_result = self.process_detection_results(results[0], frame)
            
            # Calculate inference time
            inference_time = time.time() - start_time
            detection_result['inference_time'] = inference_time
            
            # Update FPS counter
            self.update_fps_counter()
            detection_result['fps'] = self.avg_fps
            
            return detection_result
            
        except Exception as e:
            self.logger.error(f"Detection failed: {e}")
            return {'error': str(e), 'detections': [], 'timestamp': datetime.now().isoformat()}
    
    def process_detection_results(self, result, original_frame: np.ndarray) -> Dict:
        """
        Process and format detection results
        
        Args:
            result: YOLOv8 detection result
            original_frame: Original input frame
            
        Returns:
            Formatted detection results
        """
        detections = []
        
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
            confidences = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            
            # Get class names (customize these for your specific defects)
            class_names = self.model.names
            
            for i, (box, conf, cls) in enumerate(zip(boxes, confidences, classes)):
                x1, y1, x2, y2 = box.astype(int)
                
                # Calculate defect properties
                width = x2 - x1
                height = y2 - y1
                area = width * height
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                
                detection = {
                    'id': i,
                    'class_name': class_names[int(cls)],
                    'class_id': int(cls),
                    'confidence': float(conf),
                    'bbox': {
                        'x1': int(x1), 'y1': int(y1),
                        'x2': int(x2), 'y2': int(y2),
                        'width': int(width), 'height': int(height)
                    },
                    'center': {'x': int(center_x), 'y': int(center_y)},
                    'area': int(area),
                    'severity': self.classify_defect_severity(conf, area)
                }
                
                detections.append(detection)
        
        result_dict = {
            'timestamp': datetime.now().isoformat(),
            'frame_shape': original_frame.shape,
            'total_defects': len(detections),
            'detections': detections,
            'critical_defects': [d for d in detections if d['severity'] == 'critical'],
            'config': self.config.copy()
        }
        
        # Log critical defects
        if result_dict['critical_defects']:
            self.logger.warning(f"Critical defects detected: {len(result_dict['critical_defects'])}")
        
        return result_dict
    
    def classify_defect_severity(self, confidence: float, area: int) -> str:
        """
        Classify defect severity based on confidence and size
        
        Args:
            confidence: Detection confidence
            area: Defect area in pixels
            
        Returns:
            Severity level: 'low', 'medium', 'high', 'critical'
        """
        if confidence >= 0.9 or area > 10000:
            return 'critical'
        elif confidence >= 0.8 or area > 5000:
            return 'high'
        elif confidence >= 0.7 or area > 2000:
            return 'medium'
        else:
            return 'low'
    
    def update_fps_counter(self):
        """Update FPS calculation"""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.last_fps_time >= 1.0:
            self.avg_fps = self.fps_counter / (current_time - self.last_fps_time)
            self.fps_counter = 0
            self.last_fps_time = current_time
    
    def visualize_detections(self, frame: np.ndarray, detections: Dict) -> np.ndarray:
        """
        Visualize defect detections on frame
        
        Args:
            frame: Input frame
            detections: Detection results
            
        Returns:
            Annotated frame
        """
        annotated_frame = frame.copy()
        
        # Define colors for different severity levels
        severity_colors = {
            'low': (0, 255, 0),        # Green
            'medium': (0, 165, 255),   # Orange
            'high': (0, 0, 255),       # Red
            'critical': (255, 0, 255)  # Magenta
        }
        
        for detection in detections['detections']:
            bbox = detection['bbox']
            severity = detection['severity']
            color = severity_colors.get(severity, (255, 255, 255))
            
            # Draw bounding box
            cv2.rectangle(
                annotated_frame,
                (bbox['x1'], bbox['y1']),
                (bbox['x2'], bbox['y2']),
                color, 2
            )
            
            # Create label
            label = f"{detection['class_name']} ({detection['confidence']:.2f}) - {severity.upper()}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            
            # Draw label background
            cv2.rectangle(
                annotated_frame,
                (bbox['x1'], bbox['y1'] - label_size[1] - 10),
                (bbox['x1'] + label_size[0], bbox['y1']),
                color, -1
            )
            
            # Draw label text
            cv2.putText(
                annotated_frame, label,
                (bbox['x1'], bbox['y1'] - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2
            )
        
        # Add summary information
        summary = f"Defects: {detections['total_defects']} | Critical: {len(detections['critical_defects'])} | FPS: {detections.get('fps', 0):.1f}"
        cv2.putText(annotated_frame, summary, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        return annotated_frame
    
    def process_camera_stream(self, camera_index: int = 0, save_results: bool = True):
        """
        Process real-time camera stream for defect detection
        
        Args:
            camera_index: Camera device index
            save_results: Whether to save detection results
        """
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            self.logger.error(f"Failed to open camera {camera_index}")
            return
        
        # Set camera properties for optimal performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        self.is_running = True
        self.logger.info("Starting real-time defect detection...")
        
        try:
            while self.is_running:
                ret, frame = cap.read()
                if not ret:
                    self.logger.warning("Failed to read frame from camera")
                    break
                
                # Detect defects
                detections = self.detect_defects(frame)
                
                # Store results in queue for processing
                if save_results:
                    try:
                        self.result_queue.put_nowait(detections)
                    except queue.Full:
                        # Remove oldest result if queue is full
                        try:
                            self.result_queue.get_nowait()
                            self.result_queue.put_nowait(detections)
                        except queue.Empty:
                            pass
                
                # Visualize detections
                annotated_frame = self.visualize_detections(frame, detections)
                
                # Display frame (comment out for headless operation)
                cv2.imshow('Manufacturing Defect Detection', annotated_frame)
                
                # Check for exit condition
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        except KeyboardInterrupt:
            self.logger.info("Detection interrupted by user")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.is_running = False
            self.logger.info("Camera stream processing stopped")
    
    def process_video_file(self, video_path: str, output_path: Optional[str] = None):
        """
        Process video file for defect detection
        
        Args:
            video_path: Path to input video file
            output_path: Path to save annotated video (optional)
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            self.logger.error(f"Failed to open video file: {video_path}")
            return
        
        # Get video properties
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Setup video writer if output path is specified
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        
        self.logger.info(f"Processing video: {video_path}")
        
        frame_count = 0
        total_detections = []
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Detect defects
                detections = self.detect_defects(frame)
                detections['frame_number'] = frame_count
                total_detections.append(detections)
                
                # Visualize and save if requested
                annotated_frame = self.visualize_detections(frame, detections)
                
                if writer:
                    writer.write(annotated_frame)
                
                # Log progress every 100 frames
                if frame_count % 100 == 0:
                    self.logger.info(f"Processed {frame_count} frames")
        
        except Exception as e:
            self.logger.error(f"Error processing video: {e}")
        
        finally:
            cap.release()
            if writer:
                writer.release()
        
        # Save detection results
        results_file = f"video_detection_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        self.save_detection_results(total_detections, results_file)
        
        self.logger.info(f"Video processing completed. {frame_count} frames processed.")
        return total_detections
    
    def save_detection_results(self, detections: List[Dict], filename: str):
        """
        Save detection results to JSON file
        
        Args:
            detections: List of detection results
            filename: Output filename
        """
        try:
            with open(filename, 'w') as f:
                json.dump(detections, f, indent=2, default=str)
            self.logger.info(f"Detection results saved to {filename}")
        except Exception as e:
            self.logger.error(f"Failed to save results: {e}")
    
    def get_detection_statistics(self, detections: List[Dict]) -> Dict:
        """
        Calculate detection statistics
        
        Args:
            detections: List of detection results
            
        Returns:
            Statistics dictionary
        """
        if not detections:
            return {}
        
        total_frames = len(detections)
        total_defects = sum(len(d['detections']) for d in detections)
        frames_with_defects = sum(1 for d in detections if d['detections'])
        
        # Severity statistics
        severity_counts = {'low': 0, 'medium': 0, 'high': 0, 'critical': 0}
        class_counts = {}
        
        for detection in detections:
            for defect in detection['detections']:
                severity_counts[defect['severity']] += 1
                class_name = defect['class_name']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        # Calculate average inference time
        avg_inference_time = np.mean([d.get('inference_time', 0) for d in detections if 'inference_time' in d])
        avg_fps = np.mean([d.get('fps', 0) for d in detections if 'fps' in d])
        
        stats = {
            'total_frames': total_frames,
            'total_defects': total_defects,
            'frames_with_defects': frames_with_defects,
            'defect_rate': frames_with_defects / total_frames if total_frames > 0 else 0,
            'average_defects_per_frame': total_defects / total_frames if total_frames > 0 else 0,
            'severity_distribution': severity_counts,
            'class_distribution': class_counts,
            'performance': {
                'avg_inference_time': float(avg_inference_time),
                'avg_fps': float(avg_fps)
            }
        }
        
        return stats
    
    def stop_detection(self):
        """Stop the detection process"""
        self.is_running = False
        self.logger.info("Detection stop requested")

def main():
    """
    Main function to demonstrate the defect detection system
    """
    # Initialize detector with custom model (replace with your trained model)
    detector = ManufacturingDefectDetector(
        model_path='yolov8n.pt',  # Replace with your custom trained model
        device='auto'
    )
    
    # Configure detection parameters for manufacturing environment
    detector.configure_detection_parameters(
        confidence_threshold=0.6,  # High confidence for critical defects
        iou_threshold=0.5,         # Precise boundary detection
        max_detections=20          # Reasonable limit for manufacturing line
    )
    
    print("Manufacturing Defect Detection System")
    print("1. Real-time camera detection")
    print("2. Process video file")
    print("3. Exit")
    
    choice = input("Select option (1-3): ").strip()
    
    if choice == '1':
        print("Starting real-time camera detection...")
        print("Press 'q' to quit")
        detector.process_camera_stream(camera_index=0, save_results=True)
        
    elif choice == '2':
        video_path = input("Enter video file path: ").strip()
        output_path = input("Enter output video path (optional, press Enter to skip): ").strip()
        if not output_path:
            output_path = None
        
        results = detector.process_video_file(video_path, output_path)
        
        # Display statistics
        stats = detector.get_detection_statistics(results)
        print("\nDetection Statistics:")
        print(json.dumps(stats, indent=2))
        
    elif choice == '3':
        print("Exiting...")
    else:
        print("Invalid choice")

if __name__ == "__main__":
    main()
