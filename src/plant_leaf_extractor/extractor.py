"""Plant Leaf Extractor class using OpenAI GPT-4 Vision."""

import os
import sys
import io
import base64
import re
from pathlib import Path
from typing import Optional, Union
from PIL import Image, ImageDraw
from openai import OpenAI
from dotenv import load_dotenv


class PlantLeafExtractor:
    """
    A class for extracting plant leaves from plant images using OpenAI GPT-4 Vision.

    This class sends plant images to OpenAI's GPT-4 model with vision capabilities
    to identify and extract the clearest leaf images from the plant.
    """

    def _check_env_variables(self) -> None:
        """
        Check if all required environment variables are loaded.

        Raises:
            ValueError: If any required environment variables are missing.
        """
        required_vars = {
            "OPENAI_API_KEY": "OpenAI API key for authentication",
            "LEAF_EXTRACTOR_MODEL": "Model specific to leaf extraction",
            "LEAF_EXTRACTOR_USER_PROMPT": "Custom prompt for analysis",
            "LEAF_EXTRACTOR_SYSTEM_PROMPT": "System prompt for analysis",
        }

        optional_vars = {
            "LEAF_EXTRACTOR_MODEL_MAX_TOKENS": "Model-specific max tokens setting",
        }

        missing_required = []
        for var_name, description in required_vars.items():
            if not os.getenv(var_name):
                missing_required.append(f"{var_name} ({description})")

        if missing_required:
            raise ValueError(
                "Missing required environment variables:\n"
                + "\n".join(f"  - {var}" for var in missing_required)
                + "\n\nPlease set these in your .env file."
            )

        # Log optional variables that are not set (for debugging)
        missing_optional = []
        for var_name, description in optional_vars.items():
            if not os.getenv(var_name):
                missing_optional.append(f"{var_name} ({description})")

        if missing_optional:
            print("ℹ️  Optional environment variables not set:")
            for var in missing_optional:
                print(f"  - {var}")

    def __init__(self):
        """
        Initialize the PlantLeafExtractor.
        Loads environment variables from .env file.
        Raises ValueError if any required environment variables are missing.
        Sets up OpenAI client.
        """
        # Load environment variables
        load_dotenv()
        self._check_env_variables()

        # Set up OpenAI client
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.user_prompt = os.getenv("LEAF_EXTRACTOR_USER_PROMPT")
        self.system_prompt = os.getenv("LEAF_EXTRACTOR_SYSTEM_PROMPT")
        self.model = os.getenv("LEAF_EXTRACTOR_MODEL")
        self.model_max_tokens = os.getenv("LEAF_EXTRACTOR_MODEL_MAX_TOKENS")
        self.client = OpenAI(api_key=self.api_key)

    def _encode_image(self, image_path: Union[str, Path]) -> str:
        """
        Encode image to base64 string.

        Uses PIL to open image and read it as binary.
        Encodes binary data to base64 string.

        Args:
            image_path: Path to the image file.

        Returns:
            str: Base64 encoded image string.
        """
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    def _validate_image(self, image_path: Union[str, Path]) -> None:
        """
        Validate that the image file exists and is a valid image.

        Uses PIL to open image and verify it is a valid image.
        Raises FileNotFoundError if image file doesn't exist.
        Raises ValueError if image file is not a valid image.

        Args:
            image_path: Path to the image file.

        Raises:
            FileNotFoundError: If the image file doesn't exist.
            ValueError: If the file is not a valid image.
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        try:
            with Image.open(path) as img:
                img.verify()
        except Exception as e:
            raise ValueError(f"Invalid image file: {image_path}. Error: {e}")

    def extract_leaves(
        self,
        image_path: Optional[Union[str, Path]] = None,
        image_base64: Optional[str] = None,
        prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Extract leaves from a plant image using OpenAI GPT-4 Vision.

        Uses provided prompt or default prompt.
        Uses provided max tokens or default max tokens.
        Uses provided image path or base64 encoded image.

        Args:
            image_path: Path to the plant image. Either this or image_base64 must be provided.
            image_base64: Base64 encoded image string. Either this or image_path must be provided.
            prompt: Custom prompt to use. If None, uses default prompt.
            max_tokens: Maximum tokens for the response.

        Returns:
            str: Response from OpenAI containing instructions or descriptions
                 of the extracted leaves.

        Raises:
            ValueError: If neither or both image_path and image_base64 are provided.
        """
        # Validate that exactly one image input is provided
        if not image_path and not image_base64:
            raise ValueError("Either image_path or image_base64 must be provided")
        if image_path and image_base64:
            raise ValueError(
                "Only one of image_path or image_base64 should be provided, not both"
            )

        # Handle image input
        if image_path:
            self._validate_image(image_path)
            base64_image = self._encode_image(image_path)
            base64_image = self.preprocess_image(base64_image, max_size=512)
        else:
            base64_image = image_base64

        # Use provided prompt or default
        user_prompt = prompt or self.user_prompt

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                },
                            },
                        ],
                    },
                ],
                max_tokens=int(max_tokens or self.model_max_tokens),
            )

            # Print the raw response for debugging
            raw_response = response.choices[0].message.content
            print(f"🔍 Raw OpenAI Response:\n{raw_response}\n")
            
            leaf_data = self.parse_leaf_boundaries_direct(raw_response)
            post_processed_images = self.process_image_with_leaf_data(
                base64_image,
                leaf_data,
                is_base64=True,
                original_filename=str(image_path) if image_path else "processed_image",
                save_to_folder=True,
                return_images=True,
            )
            return post_processed_images

        except Exception as e:
            raise RuntimeError(f"Error calling OpenAI API: {e}")

    def parse_leaf_boundaries_direct(self, text: str) -> list:
        """
        Parses leaf boundary data from a string in direct bounding box format.
        Expects data in the format: leaf=[x_min, y_min, x_max, y_max]

        Args:
            text: Response text from OpenAI containing leaf boundary data

        Returns:
            list: List of tuples, where each tuple is ("leaf", [x_min, y_min, x_max, y_max])
        """
        if text is None or text.lower() == "none":
            return []

        # Regex to find: leaf=[number, number, number, number]
        pattern = r"leaf\s*=\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]"
        matches = re.findall(pattern, text)

        leaf_data = []
        for i, match in enumerate(matches):
            x_min = int(match[0])
            y_min = int(match[1])
            x_max = int(match[2])
            y_max = int(match[3])

            # Validate coordinates (x_max > x_min, y_max > y_min)
            if x_max <= x_min or y_max <= y_min:
                print(
                    f"⚠️  Warning: Invalid coordinates for leaf {i + 1}: [{x_min}, {y_min}, {x_max}, {y_max}]"
                )
                continue

            # Return in format compatible with existing processing function
            leaf_data.append((f"leaf_{i + 1}", [x_min, y_min, x_max, y_max]))

        return leaf_data

    def parse_leaf_data(self, text: str) -> list:
        """
        Parses leaf data from a string.
        Expects data in the format: ["status", [x_min, y_min, x_max, y_max]].
        Returns a list of tuples, where each tuple is (status, [coordinates]).
        """
        if text is None or text.lower() == "none":
            return []

        # Regex to find a string in quotes and a list of 4 numbers
        pattern = r"\[\s*\"(.*?)\"\s*,\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\s*\]"
        matches = re.findall(pattern, text)

        leaf_data = []
        for match in matches:
            status = match[0]
            # Convert coordinate strings to integers
            coords = [int(p) for p in match[1:]]
            leaf_data.append((status, coords))

        return leaf_data

    def process_image_with_leaf_data(
        self,
        image_data: Union[str, Path],
        leaf_data: list,
        is_base64: bool = False,
        original_filename: str = "image_from_base64",
        save_to_folder: bool = True,
        return_images: bool = False,
    ) -> Optional[dict]:
        """
        Draws colored bounding boxes on an image and saves cropped versions.
        The input can be an image path or a base64 encoded string.

        Args:
            image_data: Path to image file or base64 encoded string
            leaf_data: List of tuples containing (status, [x_min, y_min, x_max, y_max])
            is_base64: Whether image_data is base64 encoded
            original_filename: Filename to use when saving (used when is_base64=True)
            save_to_folder: Whether to save images to local folder
            return_images: Whether to return images as PIL Image objects

        Returns:
            Dictionary containing PIL Image objects if return_images=True, None otherwise
        """
        if is_base64:
            try:
                # Decode the base64 string into bytes
                image_bytes = base64.b64decode(image_data)
                # Open the image from the bytes buffer
                original_image = Image.open(io.BytesIO(image_bytes))
            except Exception as e:
                print(
                    f"❌ Error: Failed to decode or open base64 image. Error: {e}",
                    file=sys.stderr,
                )
                return None if return_images else None
        else:
            try:
                original_image = Image.open(image_data)
                original_filename = Path(image_data).name
            except FileNotFoundError:
                print(
                    f"❌ Error: Could not open image at {image_data}", file=sys.stderr
                )
                return None if return_images else None

        # 1. Create the image with boundary overlays
        image_with_boxes = original_image.copy()
        draw = ImageDraw.Draw(image_with_boxes)
        for status, box in leaf_data:
            outline_color = "green" if status.lower() == "healthy" else "red"
            draw.rectangle(box, outline=outline_color, width=5)

        # Initialize return dictionary if needed
        result_images = {} if return_images else None

        base_filename = Path(original_filename).stem

        # Save to folder if requested
        if save_to_folder:
            output_dir = Path("./output")
            output_dir.mkdir(exist_ok=True)

            # Save the image with overlays
            overlay_path = output_dir / f"{base_filename}_with_boxes.jpg"
            image_with_boxes.save(overlay_path)
            print(f"✅ Saved image with bounding boxes to: {overlay_path}")

        # Add to return dictionary if requested
        if return_images:
            result_images["image_with_boxes"] = image_with_boxes
            result_images["cropped_leaves"] = []

        # 2. Crop and save individual leaf images
        for i, (status, box) in enumerate(leaf_data):
            cropped_image = original_image.crop(box)

            # Save to folder if requested
            if save_to_folder:
                cropped_path = output_dir / f"{base_filename}_leaf_{i + 1}_{status}.jpg"
                cropped_image.save(cropped_path)
                print(f"✅ Saved cropped leaf image to: {cropped_path}")

            # Add to return dictionary if requested
            if return_images:
                result_images["cropped_leaves"].append(
                    {
                        "image": cropped_image,
                        "status": status,
                        "coordinates": box,
                        "leaf_number": i + 1,
                    }
                )

        return result_images if return_images else None

    def preprocess_image(self, image_data: str, max_size: int = 1024) -> str:
        """
        Validates, resizes, and encodes a base64 image to a base64 string.

        Args:
            image_data: Base64 encoded image string (with or without data URI prefix).
            max_size: The maximum dimension (width or height) for the image.

        Returns:
            str: Base64 encoded image string.
        """
        try:
            # Handle data URI format (data:image/jpeg;base64,...)
            if image_data.startswith("data:image"):
                base64_data = image_data.split(",")[1]
            else:
                # Assume it's already a base64 string
                base64_data = image_data

            # Decode base64 to image
            image_bytes = base64.b64decode(base64_data)
            img = Image.open(io.BytesIO(image_bytes))

            # Resize the image if it's larger than the max size
            if img.width > max_size or img.height > max_size:
                img.thumbnail((max_size, max_size))

            # Convert to RGB if it's not
            if img.mode != "RGB":
                img = img.convert("RGB")

            # Convert back to base64
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG")
            buffer.seek(0)

            return base64.b64encode(buffer.getvalue()).decode("utf-8")

        except Exception as e:
            print(
                f"❌ Error: Failed to process base64 image. Error: {e}", file=sys.stderr
            )
            return None

    def preprocess_image_old(
        self, image_data: Union[str, Path], max_size: int = 1024
    ) -> str:
        """
        Validates, resizes, and encodes an image to a base64 string.
        Accepts either a file path or base64 encoded image string.

        Args:
            image_data: Path to the image file or base64 encoded image string.
            max_size: The maximum dimension (width or height) for the image.

        Returns:
            str: Base64 encoded image string.
        """
        # Check if input is a base64 string or file path
        if isinstance(image_data, (str, Path)) and not str(image_data).startswith(
            "data:image"
        ):
            # Try to determine if it's a base64 string or file path
            try:
                # If it's a valid base64 string, decode it
                if (
                    len(str(image_data)) > 100
                    and "/" not in str(image_data)
                    and "\\" not in str(image_data)
                ):
                    # Likely base64 string
                    image_bytes = base64.b64decode(str(image_data))
                    img = Image.open(io.BytesIO(image_bytes))
                else:
                    # Likely file path
                    self._validate_image(image_data)
                    img = Image.open(image_data)
            except Exception as e:
                print(
                    f"❌ Error: Failed to decode or open base64 image. Error: {e}",
                    file=sys.stderr,
                )
                return None

        else:
            # Handle data URI format (data:image/jpeg;base64,...)
            if str(image_data).startswith("data:image"):
                base64_data = str(image_data).split(",")[1]
                image_bytes = base64.b64decode(base64_data)
                img = Image.open(io.BytesIO(image_bytes))
            else:
                # Assume it's a base64 string
                image_bytes = base64.b64decode(str(image_data))
                img = Image.open(io.BytesIO(image_bytes))

        with img:
            # Resize the image if it's larger than the max size
            if img.width > max_size or img.height > max_size:
                img.thumbnail((max_size, max_size))

            # Convert to RGB if it's not
            if img.mode != "RGB":
                img = img.convert("RGB")

            # Save the processed image to an in-memory buffer
            buffered = io.BytesIO()
            img.save(buffered, format="JPEG")

            # Encode the bytes to base64
            return base64.b64encode(buffered.getvalue()).decode("utf-8")

    def preprocess_image_ol_(
        self, image_path: Union[str, Path], max_size: int = 1024
    ) -> str:
        """
        Validates, resizes, and encodes an image to a base64 string.

        Args:
            image_path: Path to the image file.
            max_size: The maximum dimension (width or height) for the image.

        Returns:
            str: Base64 encoded image string.
        """
        self._validate_image(image_path)

        with Image.open(image_path) as img:
            # Resize the image if it's larger than the max size
            if img.width > max_size or img.height > max_size:
                img.thumbnail((max_size, max_size))

            # Convert to RGB if it's not
            if img.mode != "RGB":
                img = img.convert("RGB")

            # Save the processed image to an in-memory buffer
            buffered = io.BytesIO()
            img.save(buffered, format="JPEG")

            # Encode the bytes to base64
            return base64.b64encode(buffered.getvalue()).decode("utf-8")

    def set_model(self, model: str) -> None:
        """
        Set the OpenAI model to use.

        Sets the OpenAI model to use.

        Args:
            model (str): Model name to use.
        """
        self.model = model

    def get_model(self) -> str:
        """
        Get the current OpenAI model being used.

        Gets the current OpenAI model being used.

        Returns:
            str: Current model name.
        """
        return self.model
