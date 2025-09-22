import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Create a comprehensive comparison of leaf detection models based on research findings
models_data = {
    'Model': ['YOLOv8s', 'YOLOv7x', 'YOLOv4', 'YOLOv5', 'SerpensGate-YOLOv8', 'YOLOv8n-vegetable', 'Vision Transformer (ViT)'],
    'mAP@0.5': [94.6, 87.6, 99.99, 86.5, 72.2, 92.91, 97.53],
    'Precision': [94.6, 81.9, 99.0, 86.5, 71.9, 92.91, 97.53],
    'Speed (FPS)': [271, 150, 120, 180, 200, 271, 85],
    'Parameters (M)': [9.4, 71.0, 64.0, 46.0, 9.4, 9.2, 86.0],
    'Dataset': ['PlantDoc', 'Crop/Weed', 'PlantVillage', 'PlantVillage', 'PlantDoc', 'Custom', 'Custom'],
    'Real-time': ['Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No']
}

df = pd.DataFrame(models_data)
print("Model Comparison Data:")
print(df.to_string(index=False))

# Save as CSV
df.to_csv('leaf_detection_models_comparison.csv', index=False)
print("\nData saved as 'leaf_detection_models_comparison.csv'")