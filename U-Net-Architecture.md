I'll provide you with a comprehensive solution for plant leaf segmentation using deep learning. This implementation uses TensorFlow/Keras with a U-Net architecture, which is excellent for image segmentation tasks.

## Complete Plant Leaf Segmentation System

```python
import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from PIL import Image
import glob

class PlantLeafSegmenter:
    def __init__(self, img_height=256, img_width=256, num_classes=2):
        self.img_height = img_height
        self.img_width = img_width
        self.num_classes = num_classes
        self.model = None
        
    def build_unet_model(self):
        """Build U-Net model for semantic segmentation"""
        inputs = keras.Input(shape=(self.img_height, self.img_width, 3))
        
        # Encoder (Downsampling)
        # Block 1
        x = layers.Conv2D(64, 3, activation='relu', padding='same')(inputs)
        x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
        residual_1 = x
        x = layers.MaxPooling2D(2)(x)
        
        # Block 2
        x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
        x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
        residual_2 = x
        x = layers.MaxPooling2D(2)(x)
        
        # Block 3 (Bottleneck)
        x = layers.Conv2D(256, 3, activation='relu', padding='same')(x)
        x = layers.Conv2D(256, 3, activation='relu', padding='same')(x)
        
        # Decoder (Upsampling)
        # Block 4
        x = layers.Conv2DTranspose(128, 2, strides=2, padding='same')(x)
        x = layers.concatenate([x, residual_2])
        x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
        x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
        
        # Block 5
        x = layers.Conv2DTranspose(64, 2, strides=2, padding='same')(x)
        x = layers.concatenate([x, residual_1])
        x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
        x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
        
        # Output layer
        outputs = layers.Conv2D(self.num_classes, 1, activation='softmax')(x)
        
        model = keras.Model(inputs, outputs)
        return model
    
    def preprocess_image(self, image_path):
        """Preprocess input image"""
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.img_width, self.img_height))
        image = image.astype('float32') / 255.0
        return image
    
    def create_mask(self, pred_mask):
        """Create binary mask from prediction"""
        pred_mask = tf.argmax(pred_mask, axis=-1)
        pred_mask = pred_mask[..., tf.newaxis]
        return pred_mask[0]
    
    def segment_leaves(self, image_path):
        """Segment leaves from plant image"""
        if self.model is None:
            raise ValueError("Model not loaded. Please train or load a model first.")
        
        # Preprocess image
        image = self.preprocess_image(image_path)
        input_image = np.expand_dims(image, axis=0)
        
        # Predict
        prediction = self.model.predict(input_image)
        mask = self.create_mask(prediction)
        
        return image, mask.numpy()
    
    def extract_individual_leaves(self, image_path, output_dir="extracted_leaves"):
        """Extract individual leaves from segmented image"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Segment the image
        original_image, mask = self.segment_leaves(image_path)
        
        # Convert mask to binary
        binary_mask = (mask > 0.5).astype(np.uint8) * 255
        
        # Find contours
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        extracted_leaves = []
        
        for i, contour in enumerate(contours):
            # Filter small contours
            area = cv2.contourArea(contour)
            if area < 500:  # Minimum leaf area threshold
                continue
            
            # Create mask for individual leaf
            leaf_mask = np.zeros_like(binary_mask)
            cv2.drawContours(leaf_mask, [contour], -1, 255, -1)
            
            # Extract leaf using mask
            leaf_image = cv2.bitwise_and(original_image, original_image, mask=leaf_mask)
            
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Crop leaf
            cropped_leaf = leaf_image[y:y+h, x:x+w]
            
            # Save extracted leaf
            output_path = os.path.join(output_dir, f"leaf_{i+1}.png")
            cv2.imwrite(output_path, cv2.cvtColor(cropped_leaf, cv2.COLOR_RGB2BGR))
            
            extracted_leaves.append({
                'path': output_path,
                'contour': contour,
                'bbox': (x, y, w, h)
            })
        
        return extracted_leaves, original_image, mask
    
    def train(self, image_dir, mask_dir, epochs=50, batch_size=8):
        """Train the segmentation model"""
        # Load and preprocess training data
        image_paths = sorted(glob.glob(os.path.join(image_dir, "*.jpg")) + 
                           glob.glob(os.path.join(image_dir, "*.png")))
        mask_paths = sorted(glob.glob(os.path.join(mask_dir, "*.jpg")) + 
                          glob.glob(os.path.join(mask_dir, "*.png")))
        
        images = []
        masks = []
        
        for img_path, mask_path in zip(image_paths, mask_paths):
            # Load and preprocess image
            img = self.preprocess_image(img_path)
            images.append(img)
            
            # Load and preprocess mask
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, (self.img_width, self.img_height))
            mask = (mask > 128).astype(np.uint8)  # Binarize mask
            masks.append(mask)
        
        images = np.array(images)
        masks = np.array(masks)
        masks = np.expand_dims(masks, axis=-1)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            images, masks, test_size=0.2, random_state=42
        )
        
        # Build model
        self.model = self.build_unet_model()
        
        # Compile model
        self.model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Train model
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size
        )
        
        return history
    
    def save_model(self, model_path):
        """Save trained model"""
        if self.model:
            self.model.save(model_path)
    
    def load_model(self, model_path):
        """Load pre-trained model"""
        self.model = keras.models.load_model(model_path)

# Example usage and visualization
def main():
    # Initialize segmenter
    segmenter = PlantLeafSegmenter()
    
    # Option 1: Train a new model (requires labeled data)
    # segmenter.train("path/to/images", "path/to/masks")
    # segmenter.save_model("plant_leaf_segmenter.h5")
    
    # Option 2: Load pre-trained model
    # segmenter.load_model("plant_leaf_segmenter.h5")
    
    # For demonstration, we'll use a sample workflow
    print("Plant Leaf Segmentation System")
    print("=" * 40)
    
    # Example image path (replace with your image path)
    image_path = "sample_plant.jpg"
    
    if os.path.exists(image_path):
        # Extract leaves
        extracted_leaves, original_image, mask = segmenter.extract_individual_leaves(image_path)
        
        print(f"Extracted {len(extracted_leaves)} leaves")
        
        # Display results
        plt.figure(figsize=(15, 10))
        
        plt.subplot(1, 3, 1)
        plt.title("Original Image")
        plt.imshow(original_image)
        plt.axis('off')
        
        plt.subplot(1, 3, 2)
        plt.title("Segmentation Mask")
        plt.imshow(mask.squeeze(), cmap='viridis')
        plt.axis('off')
        
        plt.subplot(1, 3, 3)
        plt.title("Extracted Leaves Overview")
        # Show first few extracted leaves in a grid
        if extracted_leaves:
            leaf_images = []
            for leaf_info in extracted_leaves[:4]:  # Show first 4 leaves
                leaf_img = cv2.imread(leaf_info['path'])
                leaf_img = cv2.cvtColor(leaf_img, cv2.COLOR_BGR2RGB)
                leaf_images.append(leaf_img)
            
            if len(leaf_images) >= 4:
                grid_img = np.vstack([
                    np.hstack(leaf_images[:2]),
                    np.hstack(leaf_images[2:4])
                ])
                plt.imshow(grid_img)
        
        plt.axis('off')
        plt.tight_layout()
        plt.show()
        
    else:
        print(f"Image {image_path} not found. Please provide a valid image path.")

# Additional utility functions
def create_sample_dataset():
    """Utility function to create a sample dataset structure"""
    os.makedirs("dataset/images", exist_ok=True)
    os.makedirs("dataset/masks", exist_ok=True)
    os.makedirs("test_images", exist_ok=True)
    
    print("Created dataset directory structure:")
    print("dataset/images/ - Put your plant images here")
    print("dataset/masks/ - Put corresponding segmentation masks here")
    print("test_images/ - Put test images here")

if __name__ == "__main__":
    # Create directory structure
    create_sample_dataset()
    
    # Run main example
    main()
```

## Installation Requirements

Create a `requirements.txt` file:

```txt
tensorflow>=2.8.0
opencv-python>=4.5.0
numpy>=1.21.0
matplotlib>=3.5.0
scikit-learn>=1.0.0
Pillow>=9.0.0
```

Install with:
```bash
pip install -r requirements.txt
```

## Usage Instructions

1. **For Training**:
   - Prepare your dataset with images and corresponding masks
   - Place images in `dataset/images/` and masks in `dataset/masks/`
   - Uncomment and modify the training section in `main()`

2. **For Inference**:
   - Load a pre-trained model or train your own
   - Place test images in the appropriate directory
   - Run the script to extract individual leaves

## Key Features

- **U-Net Architecture**: Excellent for semantic segmentation tasks
- **Individual Leaf Extraction**: Identifies and extracts each leaf separately
- **Contour Detection**: Uses OpenCV to find leaf boundaries
- **Flexible Input**: Handles various image formats and sizes
- **Visualization**: Provides comprehensive result visualization

## Alternative Frameworks

You can also consider these alternatives:

1. **PyTorch with Detectron2**: For instance segmentation
2. **MMDetection**: Comprehensive detection framework
3. **YOLO**: For real-time object detection
4. **Mask R-CNN**: For instance segmentation tasks

This implementation provides a solid foundation for plant leaf segmentation and extraction. You may need to adjust parameters and train on your specific dataset for optimal results.