# Create comprehensive Python implementation examples for leaf detection

yolov8_training_code = '''
"""
Complete YOLOv8 Leaf Detection Implementation
Training and Inference Pipeline
"""

# Installation requirements
"""
pip install ultralytics
pip install roboflow
pip install opencv-python
pip install pillow
pip install torch torchvision
"""

import os
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import torch

class LeafDetectionYOLOv8:
    def __init__(self, model_size='s'):
        """
        Initialize YOLOv8 model for leaf detection
        Args:
            model_size: 'n', 's', 'm', 'l', 'x' for nano, small, medium, large, extra-large
        """
        self.model_size = model_size
        self.model = None
        self.best_weights = None
        
    def setup_dataset(self, dataset_path=None, roboflow_api_key=None):
        """
        Setup dataset for training - supports both local and Roboflow datasets
        """
        if roboflow_api_key:
            # Download dataset from Roboflow
            from roboflow import Roboflow
            rf = Roboflow(api_key=roboflow_api_key)
            project = rf.workspace("your-workspace").project("plant-leaf-detection")
            dataset = project.version(1).download("yolov8")
            return dataset.location
        
        elif dataset_path:
            # Use local dataset
            return dataset_path
        else:
            # Use sample PlantVillage dataset
            print("Downloading PlantVillage dataset in YOLO format...")
            # This would download from a public source
            return "data/plantvillage-yolo"
    
    def train_model(self, data_yaml_path, epochs=100, imgsz=640, batch=16, 
                   save_dir='runs/detect/train', device='auto'):
        """
        Train YOLOv8 model on leaf detection dataset
        """
        # Load pre-trained YOLOv8 model
        model_name = f'yolov8{self.model_size}.pt'
        self.model = YOLO(model_name)
        
        # Configure training parameters
        training_args = {
            'data': data_yaml_path,
            'epochs': epochs,
            'imgsz': imgsz,
            'batch': batch,
            'save_dir': save_dir,
            'device': device,
            'patience': 50,  # Early stopping patience
            'save': True,
            'save_period': 10,  # Save checkpoint every 10 epochs
            'cache': True,  # Cache images for faster training
            'cos_lr': True,  # Cosine learning rate scheduler
            'augment': True,  # Use data augmentation
        }
        
        # Start training
        print(f"Starting training with YOLOv8{self.model_size}...")
        results = self.model.train(**training_args)
        
        # Save best weights path
        self.best_weights = f"{save_dir}/weights/best.pt"
        
        return results
    
    def validate_model(self, data_yaml_path=None):
        """
        Validate trained model
        """
        if self.best_weights:
            model = YOLO(self.best_weights)
        else:
            model = self.model
            
        # Run validation
        metrics = model.val(data=data_yaml_path)
        
        # Print key metrics
        print(f"mAP@0.5: {metrics.box.map50:.3f}")
        print(f"mAP@0.5:0.95: {metrics.box.map:.3f}")
        print(f"Precision: {metrics.box.mp:.3f}")
        print(f"Recall: {metrics.box.mr:.3f}")
        
        return metrics
    
    def load_trained_model(self, weights_path):
        """
        Load a trained model for inference
        """
        self.model = YOLO(weights_path)
        self.best_weights = weights_path
        return self.model
    
    def predict_single_image(self, image_path, conf_threshold=0.25, 
                           save_results=True, show_labels=True):
        """
        Perform inference on a single image
        """
        if not self.model and not self.best_weights:
            raise ValueError("No model loaded. Train a model or load weights first.")
        
        model = YOLO(self.best_weights) if self.best_weights else self.model
        
        # Run inference
        results = model.predict(
            source=image_path,
            conf=conf_threshold,
            save=save_results,
            show_labels=show_labels,
            save_txt=True,  # Save results as txt
            save_conf=True  # Save confidence scores
        )
        
        return results
    
    def predict_batch(self, images_dir, conf_threshold=0.25, save_results=True):
        """
        Perform batch inference on multiple images
        """
        model = YOLO(self.best_weights) if self.best_weights else self.model
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join(images_dir, f"*{ext}")))
            image_files.extend(glob.glob(os.path.join(images_dir, f"*{ext.upper()}")))
        
        results = []
        for img_path in image_files:
            result = model.predict(
                source=img_path,
                conf=conf_threshold,
                save=save_results
            )
            results.append(result)
            
        return results
    
    def real_time_inference(self, source=0, conf_threshold=0.25):
        """
        Real-time inference from webcam or video
        Args:
            source: 0 for webcam, or path to video file
        """
        model = YOLO(self.best_weights) if self.best_weights else self.model
        
        # Stream inference
        results = model.predict(
            source=source,
            conf=conf_threshold,
            stream=True,  # Enable streaming
            show=True     # Display results
        )
        
        # Process results
        for result in results:
            # Get detection info
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Extract box coordinates and confidence
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = box.cls[0].cpu().numpy()
                    
                    print(f"Detected leaf: confidence={conf:.2f}, "
                          f"bbox=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")
    
    def export_model(self, format='onnx', optimize=True):
        """
        Export trained model to different formats
        """
        if not self.best_weights:
            raise ValueError("No trained model to export. Train a model first.")
        
        model = YOLO(self.best_weights)
        
        # Export model
        exported_model = model.export(
            format=format,
            optimize=optimize,
            half=True if format in ['onnx', 'engine'] else False
        )
        
        print(f"Model exported to: {exported_model}")
        return exported_model


# Example usage and training script
def main():
    # Initialize detector
    detector = LeafDetectionYOLOv8(model_size='s')  # Use YOLOv8s
    
    # Setup dataset (replace with your dataset path)
    data_yaml = "path/to/your/data.yaml"
    
    # Example data.yaml content:
    yaml_content = """
    # Plant Leaf Detection Dataset
    train: train/images
    val: val/images
    test: test/images
    
    # Number of classes
    nc: 46
    
    # Class names (example)
    names: ['apple_leaf', 'banana_leaf', 'corn_leaf', 'grape_leaf', 
            'mango_leaf', 'potato_leaf', 'rice_leaf', 'soybean_leaf',
            'strawberry_leaf', 'tomato_leaf', 'wheat_leaf', 'cotton_leaf',
            'tea_leaf', 'coffee_leaf', 'tobacco_leaf', 'ginger_leaf',
            'garlic_leaf', 'onion_leaf', 'cabbage_leaf', 'cauliflower_leaf',
            'brinjal_leaf', 'chilli_leaf', 'cucumber_leaf', 'pea_leaf',
            'groundnut_leaf', 'sunflower_leaf', 'sugarcane_leaf', 'cherry_leaf',
            'peach_leaf', 'pomegranate_leaf', 'guava_leaf', 'lemon_leaf',
            'orange_leaf', 'olive_leaf', 'raspberry_leaf', 'blueberry_leaf',
            'cassava_leaf', 'cardamom_leaf', 'castor_leaf', 'gram_leaf',
            'jamun_leaf', 'papaya_leaf', 'rose_leaf', 'ornamental_leaf',
            'weed_leaf', 'unknown_leaf']
    """
    
    # Train the model
    print("Starting training...")
    results = detector.train_model(
        data_yaml_path=data_yaml,
        epochs=100,
        imgsz=640,
        batch=16
    )
    
    # Validate the model
    print("Validating model...")
    metrics = detector.validate_model(data_yaml)
    
    # Test inference on single image
    print("Testing inference...")
    test_results = detector.predict_single_image(
        image_path="path/to/test/image.jpg",
        conf_threshold=0.25
    )
    
    # Export model for deployment
    print("Exporting model...")
    detector.export_model(format='onnx')
    
    print("Training and testing completed!")

if __name__ == "__main__":
    main()
'''

# Save the comprehensive implementation
with open('yolov8_leaf_detection_complete.py', 'w') as f:
    f.write(yolov8_training_code)

print("Comprehensive YOLOv8 implementation saved to 'yolov8_leaf_detection_complete.py'")
print(f"File size: {len(yolov8_training_code)} characters")