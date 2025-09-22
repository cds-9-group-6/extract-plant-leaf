# Create a ready-to-use inference script for the pre-trained Hugging Face model

huggingface_inference_code = '''
"""
Ready-to-Use Plant Leaf Detection with Pre-trained YOLOv8 Model
Using the Hugging Face foduucom/plant-leaf-detection-and-classification model
No training required - Direct inference!
"""

import cv2
import numpy as np
import requests
from PIL import Image
import torch
from ultralytics import YOLO
import matplotlib.pyplot as plt
import os

class ReadyLeafDetector:
    def __init__(self):
        """
        Initialize with pre-trained model from Hugging Face
        Model: foduucom/plant-leaf-detection-and-classification
        """
        self.model_url = "https://huggingface.co/foduucom/plant-leaf-detection-and-classification/resolve/main/best.pt"
        self.model_path = "pretrained_leaf_detection.pt"
        self.model = None
        
        # Plant classes supported by the pre-trained model
        self.plant_classes = [
            'ginger', 'banana', 'tobacco', 'ornamental', 'rose', 'soyabean', 
            'papaya', 'garlic', 'raspberry', 'mango', 'cotton', 'corn', 
            'pomegranate', 'strawberry', 'blueberry', 'brinjal', 'potato', 
            'wheat', 'olive', 'rice', 'lemon', 'cabbage', 'guava', 'chilli', 
            'capsicum', 'sunflower', 'cherry', 'cassava', 'apple', 'tea', 
            'sugarcane', 'groundnut', 'weed', 'peach', 'coffee', 'cauliflower', 
            'tomato', 'onion', 'gram', 'chiku', 'jamun', 'castor', 'pea', 
            'cucumber', 'grape', 'cardamom'
        ]
        
        self.download_model()
    
    def download_model(self):
        """
        Download pre-trained model if not exists
        """
        if not os.path.exists(self.model_path):
            print("Downloading pre-trained YOLOv8 leaf detection model...")
            try:
                response = requests.get(self.model_url)
                with open(self.model_path, 'wb') as f:
                    f.write(response.content)
                print("Model downloaded successfully!")
            except Exception as e:
                print(f"Error downloading model: {e}")
                print("Please download manually from: https://huggingface.co/foduucom/plant-leaf-detection-and-classification")
                return False
        
        # Load the model
        try:
            self.model = YOLO(self.model_path)
            print("Model loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def detect_leaves(self, image_path, confidence=0.5, save_result=True):
        """
        Detect multiple leaves in an image
        
        Args:
            image_path: Path to input image
            confidence: Confidence threshold (0.0 to 1.0)
            save_result: Whether to save annotated image
        
        Returns:
            List of detections with bounding boxes and classifications
        """
        if not self.model:
            print("Model not loaded properly!")
            return []
        
        # Run inference
        results = self.model(image_path, conf=confidence)
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for i, box in enumerate(boxes):
                    # Extract detection information
                    coords = box.xyxy[0].cpu().numpy()  # x1, y1, x2, y2
                    conf = box.conf[0].cpu().numpy()
                    cls_id = int(box.cls[0].cpu().numpy())
                    
                    # Get class name
                    class_name = self.plant_classes[cls_id] if cls_id < len(self.plant_classes) else 'unknown'
                    
                    detection = {
                        'bbox': coords,
                        'confidence': float(conf),
                        'class_id': cls_id,
                        'class_name': class_name,
                        'area': (coords[2] - coords[0]) * (coords[3] - coords[1])
                    }
                    detections.append(detection)
        
        # Save annotated image if requested
        if save_result and detections:
            self.save_annotated_image(image_path, detections)
        
        return detections
    
    def save_annotated_image(self, image_path, detections, output_path=None):
        """
        Save image with bounding boxes and labels
        """
        # Load image
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Draw bounding boxes
        for det in detections:
            x1, y1, x2, y2 = det['bbox'].astype(int)
            conf = det['confidence']
            class_name = det['class_name']
            
            # Draw rectangle
            cv2.rectangle(image_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Add label
            label = f"{class_name}: {conf:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(image_rgb, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), (0, 255, 0), -1)
            cv2.putText(image_rgb, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        # Save result
        if output_path is None:
            name, ext = os.path.splitext(image_path)
            output_path = f"{name}_detected{ext}"
        
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, image_bgr)
        print(f"Annotated image saved to: {output_path}")
        
        return output_path
    
    def analyze_image(self, image_path, confidence=0.5):
        """
        Comprehensive analysis of leaf detection results
        """
        detections = self.detect_leaves(image_path, confidence)
        
        if not detections:
            print("No leaves detected in the image.")
            return None
        
        # Analysis
        analysis = {
            'total_leaves': len(detections),
            'plant_types': {},
            'average_confidence': np.mean([d['confidence'] for d in detections]),
            'detection_details': detections
        }
        
        # Count plant types
        for det in detections:
            plant_type = det['class_name']
            if plant_type not in analysis['plant_types']:
                analysis['plant_types'][plant_type] = 0
            analysis['plant_types'][plant_type] += 1
        
        # Print summary
        print(f"\n=== Leaf Detection Analysis ===")
        print(f"Total leaves detected: {analysis['total_leaves']}")
        print(f"Average confidence: {analysis['average_confidence']:.2f}")
        print(f"Plant types found:")
        for plant_type, count in analysis['plant_types'].items():
            print(f"  - {plant_type}: {count} leaf(s)")
        
        return analysis
    
    def batch_process(self, images_directory, confidence=0.5, output_dir="results"):
        """
        Process multiple images in a directory
        """
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend([f for f in os.listdir(images_directory) 
                              if f.lower().endswith(ext.lower())])
        
        results = []
        for img_file in image_files:
            img_path = os.path.join(images_directory, img_file)
            print(f"\nProcessing: {img_file}")
            
            analysis = self.analyze_image(img_path, confidence)
            if analysis:
                analysis['filename'] = img_file
                results.append(analysis)
        
        # Save batch results
        self.save_batch_results(results, output_dir)
        return results
    
    def save_batch_results(self, results, output_dir):
        """
        Save batch processing results to CSV and text files
        """
        import pandas as pd
        
        # Prepare data for CSV
        csv_data = []
        for result in results:
            for det in result['detection_details']:
                csv_data.append({
                    'filename': result['filename'],
                    'plant_type': det['class_name'],
                    'confidence': det['confidence'],
                    'bbox_x1': det['bbox'][0],
                    'bbox_y1': det['bbox'][1],
                    'bbox_x2': det['bbox'][2],
                    'bbox_y2': det['bbox'][3],
                    'area': det['area']
                })
        
        # Save to CSV
        if csv_data:
            df = pd.DataFrame(csv_data)
            csv_path = os.path.join(output_dir, 'detection_results.csv')
            df.to_csv(csv_path, index=False)
            print(f"\nDetailed results saved to: {csv_path}")
        
        # Save summary
        summary_path = os.path.join(output_dir, 'summary.txt')
        with open(summary_path, 'w') as f:
            f.write("Batch Leaf Detection Summary\\n")
            f.write("=" * 30 + "\\n\\n")
            
            total_images = len(results)
            total_leaves = sum(r['total_leaves'] for r in results)
            
            f.write(f"Total images processed: {total_images}\\n")
            f.write(f"Total leaves detected: {total_leaves}\\n")
            f.write(f"Average leaves per image: {total_leaves/total_images:.2f}\\n\\n")
            
            # Plant type summary
            all_plant_types = {}
            for result in results:
                for plant_type, count in result['plant_types'].items():
                    if plant_type not in all_plant_types:
                        all_plant_types[plant_type] = 0
                    all_plant_types[plant_type] += count
            
            f.write("Plant Types Summary:\\n")
            for plant_type, count in sorted(all_plant_types.items()):
                f.write(f"  {plant_type}: {count}\\n")
        
        print(f"Summary saved to: {summary_path}")


# Example usage
def main():
    # Initialize the ready-to-use detector
    detector = ReadyLeafDetector()
    
    # Example 1: Detect leaves in a single image
    print("\\n=== Single Image Detection ===")
    image_path = "sample_plant_image.jpg"  # Replace with your image path
    
    # If you don't have an image, you can download a sample
    # (This is just an example - replace with actual image path)
    
    analysis = detector.analyze_image(image_path, confidence=0.5)
    
    # Example 2: Batch process multiple images
    print("\\n=== Batch Processing ===")
    images_dir = "plant_images"  # Replace with your images directory
    batch_results = detector.batch_process(images_dir, confidence=0.5)
    
    print("\\nProcessing completed!")

# Ready-to-use functions for quick testing
def quick_detect(image_path):
    """Quick detection function"""
    detector = ReadyLeafDetector()
    return detector.analyze_image(image_path)

def process_folder(folder_path):
    """Quick folder processing function"""
    detector = ReadyLeafDetector()
    return detector.batch_process(folder_path)

if __name__ == "__main__":
    main()
'''

# Save the ready-to-use inference script
with open('ready_leaf_detector.py', 'w') as f:
    f.write(huggingface_inference_code)

print("Ready-to-use leaf detector script saved to 'ready_leaf_detector.py'")
print("This script uses the pre-trained model from Hugging Face - no training required!")
print(f"File size: {len(huggingface_inference_code)} characters")