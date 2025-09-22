#!/usr/bin/env python3
"""
Example script demonstrating how to use the PlantLeafExtractor.

This script shows basic usage of the PlantLeafExtractor class to analyze
plant images and extract leaf information using OpenAI GPT-4 Vision.
"""

import os
import sys
from pathlib import Path

# Add src to the Python path so we can import our module
sys.path.insert(0, str(Path(__file__).parent / "src"))

from plant_leaf_extractor import PlantLeafExtractor


def main():
    """Main example function."""
    print("🌿 Plant Leaf Extractor Example")
    print("=" * 40)
    
    # Check if we have any test images
    test_images_dir = Path("test_images")
    if not test_images_dir.exists():
        print(f"Test images directory '{test_images_dir}' not found.")
        print("Please create the directory and add some plant images.")
        return
    
    # Look for image files in test_images directory
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    image_files = [
        f for f in test_images_dir.iterdir()
        if f.is_file() and f.suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"No image files found in '{test_images_dir}'.")
        print("Please add some plant images (.jpg, .png, etc.) to the test_images directory.")
        return
    
    print(f"Found {len(image_files)} image file(s):")
    for img in image_files:
        print(f"  - {img.name}")
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\n❌ OpenAI API key not found!")
        print("Please set your OPENAI_API_KEY environment variable:")
        print("  export OPENAI_API_KEY='your-api-key-here'")
        print("\nOr create a .env file with:")
        print("  OPENAI_API_KEY=your-api-key-here")
        return
    
    try:
        # Initialize the extractor with default model (gpt-4o)
        print("\n🤖 Initializing PlantLeafExtractor with GPT-4o...")
        extractor = PlantLeafExtractor()
        
        # Use the first image for demonstration
        test_image = image_files[0]
        print(f"📸 Analyzing image: {test_image.name}")
        print("⏳ Sending to OpenAI API...")
        
        # Extract leaves from the image
        result = extractor.extract_leaves(test_image)
        
        print("\n🎉 Analysis complete!")
        print("=" * 40)
        print("OpenAI Response:")
        print(result)
        
        # Example of using a different model
        print(f"\n🔄 Switching to GPT-4 model...")
        extractor.set_model("gpt-4")
        print(f"Current model: {extractor.get_model()}")
        
        # Example with custom prompt
        print(f"\n🎯 Using custom prompt...")
        custom_prompt = (
            "Please identify the plant species and describe the leaf characteristics "
            "visible in this image. Focus on leaf shape, size, and any unique features."
        )
        
        result2 = extractor.extract_leaves(test_image, prompt=custom_prompt)
        print("=" * 40)
        print("Custom Analysis:")
        print(result2)
        
    except ValueError as e:
        print(f"\n❌ Configuration Error: {e}")
    except FileNotFoundError as e:
        print(f"\n❌ File Error: {e}")
    except RuntimeError as e:
        print(f"\n❌ API Error: {e}")
    except Exception as e:
        print(f"\n❌ Unexpected Error: {e}")


if __name__ == "__main__":
    main()
