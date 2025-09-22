#!/usr/bin/env python3
"""
Plant Leaf Extractor

A Python application that extracts plant leaves using OpenAI GPT-4 Vision.
Configuration is loaded from environment variables (.env file).
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Add src to the Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from plant_leaf_extractor import PlantLeafExtractor


def call_plant_leaf_extractor(image_path: str):
    """Main function - reads configuration from .env file."""
    # Load environment variables from .env file
    # load_dotenv()

    # Read configuration from environment variables

    # Validate required configuration
    if not image_path:
        print("❌ Error: IMAGE_PATH must be set in .env file", file=sys.stderr)
        print(
            "Please create a .env file with IMAGE_PATH=path/to/your/image.jpg",
            file=sys.stderr,
        )
        sys.exit(1)

    # Check if image file exists
    if not Path(image_path).exists():
        print(f"❌ Error: Image file not found: {image_path}", file=sys.stderr)
        sys.exit(1)

    try:
        # Initialize extractor
        print("🤖 Initializing PlantLeafExtractor...")
        extractor = PlantLeafExtractor()

        # Display configuration
        print(f"📸 Analyzing: {image_path}")
        print(f"🎯 Model: {extractor.model}")
        print(f"🔢 Max tokens: {extractor.model_max_tokens}")
        if extractor.user_prompt:
            print(
                f"💬 Custom prompt: {extractor.user_prompt[:50]}{'...' if len(extractor.user_prompt) > 50 else ''}"
            )
        print("⏳ Processing...")

        # Analyze the image
        result = extractor.extract_leaves(
            image_path=image_path,
            # prompt=,
        )

        print("\n🎉 Analysis complete!")
        print("=" * 50)
        print(result)

    except Exception as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    # call_plant_leaf_extractor("test_images/Potato_fungi_2_leaves.jpg")
    # call_plant_leaf_extractor("test_images/leaf_1.jpg")
    # call_plant_leaf_extractor("test_images/potato_healthy_multi_2.JPG")
    # call_plant_leaf_extractor("test_images/apple_alternaria_Early_blight_multi_leaves_1.jpeg")
    call_plant_leaf_extractor("test_images/apple_healthy_multi_leaves_1.jpeg")
    