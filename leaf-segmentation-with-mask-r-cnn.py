import cv2
import numpy as np
import os
import urllib.request

# --- Configuration ---
# NOTE: These are placeholders. You would need to find and download
# pre-trained model weights for a plant segmentation task.
# For demonstration, we'll use a general-purpose COCO-trained model,
# which won't detect leaves but will show the code's functionality.
# If you train your own model, replace these paths.
CONFIG_URL = "https://raw.githubusercontent.com/opencv/opencv_extra/master/testdata/dnn/mask_rcnn_inception_v2_coco_2018_01_28.pbtxt"
WEIGHTS_URL = "http://download.tensorflow.org/models/object_detection/mask_rcnn_inception_v2_coco_2018_01_28/frozen_inference_graph.pb"
CLASSES_FILE = "object_detection_classes_coco.txt" # List of class names for the COCO dataset
CLASSES_URL = "https://raw.githubusercontent.com/amikelive/coco-labels/master/coco-labels-2014_2017.txt"


# --- Helper Functions ---

def download_files():
    """Downloads the model configuration, weights, and class names if they don't exist."""
    print("Checking for model files...")
    if not os.path.exists("frozen_inference_graph.pb"):
        print("Downloading model weights...")
        urllib.request.urlretrieve(WEIGHTS_URL, "frozen_inference_graph.pb")
    if not os.path.exists("mask_rcnn_inception_v2_coco_2018_01_28.pbtxt"):
        print("Downloading model configuration...")
        urllib.request.urlretrieve(CONFIG_URL, "mask_rcnn_inception_v2_coco_2018_01_28.pbtxt")
    if not os.path.exists(CLASSES_FILE):
        print("Downloading class names...")
        urllib.request.urlretrieve(CLASSES_URL, CLASSES_FILE)
    print("All necessary files are downloaded.")

def load_model():
    """Loads the Mask R-CNN model from disk."""
    print("Loading model from disk...")
    net = cv2.dnn.readNetFromTensorflow("frozen_inference_graph.pb", "mask_rcnn_inception_v2_coco_2018_01_28.pbtxt")
    # Set the preferred backend and target for computation.
    # Use cv2.dnn.DNN_BACKEND_CUDA and cv2.dnn.DNN_TARGET_CUDA for GPU acceleration.
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net

def get_class_names():
    """Loads class names from the classes file."""
    with open(CLASSES_FILE, 'r') as f:
        class_names = f.read().splitlines()
    return class_names

def extract_leaves(image_path, output_dir="extracted_leaves", confidence_threshold=0.7):
    """
    Detects, segments, and extracts individual objects from an image.
    For this demo, it detects COCO objects. For a real application, you would
    replace the model with one trained on leaves.
    """
    # Load image
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return

    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image from {image_path}")
        return
        
    height, width, _ = img.shape
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Pre-process the image and prepare it for the model
    blob = cv2.dnn.blobFromImage(img, swapRB=True, crop=False)
    net.setInput(blob)

    # Perform a forward pass of the model to get detections and masks
    print("Performing inference...")
    boxes, masks = net.forward(["detection_out_final", "detection_masks"])
    num_detections = boxes.shape[2]
    
    print(f"Found {num_detections} potential objects. Processing...")
    
    extracted_count = 0
    # Loop over all detections
    for i in range(num_detections):
        box = boxes[0, 0, i]
        class_id = int(box[1])
        score = box[2]

        # Filter out weak predictions
        if score > confidence_threshold:
            # IMPORTANT: In a real-world scenario, you'd check if the `class_id`
            # corresponds to a 'leaf' class from your custom-trained model.
            # For this demo, we'll just extract any confident detection.
            # class_name = class_names[class_id]
            # print(f"Detected a {class_name} with confidence {score:.2f}")

            # Get the bounding box coordinates
            x1 = int(box[3] * width)
            y1 = int(box[4] * height)
            x2 = int(box[5] * width)
            y2 = int(box[6] * height)

            # Get the mask for the object
            class_mask = masks[i, class_id]
            
            # Resize the mask to the size of the bounding box
            mask_height, mask_width = class_mask.shape
            resized_mask = cv2.resize(class_mask, (x2 - x1, y2 - y1))

            # Threshold the mask to create a binary mask (0 or 255)
            _, binary_mask = cv2.threshold(resized_mask, 0.5, 255, cv2.THRESH_BINARY)
            binary_mask = binary_mask.astype(np.uint8)

            # Create a 4-channel transparent image (RGBA)
            # This allows for a transparent background
            result = np.zeros((y2 - y1, x2 - x1, 4), dtype=np.uint8)
            
            # Get the region of interest (the object) from the original image
            roi = img[y1:y2, x1:x2]
            
            # Use the binary mask to copy the object to the transparent background
            # This applies the mask to all 3 color channels (R, G, B)
            result[:, :, :3] = cv2.bitwise_and(roi, roi, mask=binary_mask)
            
            # Set the alpha channel based on the mask
            result[:, :, 3] = binary_mask

            # Save the extracted leaf with a transparent background
            output_path = os.path.join(output_dir, f"leaf_{extracted_count + 1}.png")
            cv2.imwrite(output_path, result)
            print(f"Saved extracted object to {output_path}")
            
            extracted_count += 1
            
    if extracted_count == 0:
        print("No objects met the confidence threshold. Try lowering the `confidence_threshold` value.")
    else:
        print(f"\nSuccessfully extracted {extracted_count} objects.")


# --- Main Execution ---

if __name__ == "__main__":
    # 1. Download necessary files
    download_files()
    
    # 2. Load the network and class names
    net = load_model()
    class_names = get_class_names()

    # 3. Ask user for image path
    # For demonstration, let's pre-fill a URL and download an image
    IMAGE_URL = "https://i.imgur.com/b40o2aL.jpeg" # An image with a plant
    INPUT_IMAGE = "plant_image.jpg"
    print(f"\nDownloading a sample image from {IMAGE_URL}...")
    try:
        urllib.request.urlretrieve(IMAGE_URL, INPUT_IMAGE)
        print(f"Sample image saved as {INPUT_IMAGE}")

        # 4. Run the extraction function
        # NOTE: The pre-trained COCO model does not have a "leaf" class.
        # It might detect the pot as a "potted plant". This script demonstrates
        # the *process* of extraction. A model trained on leaves would
        # extract each leaf instead.
        extract_leaves(INPUT_IMAGE, confidence_threshold=0.6)
    
    except Exception as e:
        print(f"Could not download the sample image. Please provide a path to your own image. Error: {e}")
        user_image_path = input("Please enter the path to your plant image: ")
        if os.path.exists(user_image_path):
             extract_leaves(user_image_path, confidence_threshold=0.6)
        else:
            print("The file path you entered does not exist.")
