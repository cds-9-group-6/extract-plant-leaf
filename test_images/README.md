# Test Images Directory

This directory is for storing plant images that you want to test with the PlantLeafExtractor.

## Adding Test Images

Place your plant images in this directory. Supported formats include:
- `.jpg` / `.jpeg`
- `.png`
- `.bmp`
- `.tiff`

## Image Guidelines

For best results with the OpenAI GPT-4 Vision model:

1. **Clear Images**: Use high-resolution, well-lit images
2. **Focus on Plants**: Images should primarily contain the plant you want to analyze
3. **Leaf Visibility**: Ensure leaves are clearly visible and not heavily obscured
4. **File Size**: Keep images under 20MB for API compatibility

## Example Usage

Once you have images in this directory, you can test them using:

```bash
# Using the example script
python example.py

# Using the CLI
python main.py test_images/your_plant.jpg

# Using the class directly in Python
from src.plant_leaf_extractor import PlantLeafExtractor
extractor = PlantLeafExtractor()
result = extractor.extract_leaves("test_images/your_plant.jpg")
```

## Sample Images

Consider adding various types of plant images:
- Houseplants
- Garden plants
- Trees with distinct leaf patterns
- Plants with different leaf shapes and sizes
