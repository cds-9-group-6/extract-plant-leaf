# 🌿 Plant Leaf Extractor

A Python application that uses OpenAI's GPT-4 Vision API to analyze plant images and extract information about leaves. This tool leverages artificial intelligence to identify and describe plant leaves with botanical expertise.

## ✨ Features

- **AI-Powered Analysis**: Uses OpenAI GPT-4 Vision for intelligent plant analysis
- **Flexible Model Selection**: Support for different GPT models (GPT-4o, GPT-4, etc.)
- **Custom Prompts**: Ability to provide custom analysis prompts
- **Easy Integration**: Simple Python class interface and CLI tool
- **Comprehensive Testing**: Full test suite with pytest
- **Modern Python**: Built with uv package manager and modern Python practices

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or higher
- OpenAI API key (get one from [OpenAI Platform](https://platform.openai.com/api-keys))
- `uv` package manager (install from [uv docs](https://docs.astral.sh/uv/))

### Installation

1. **Clone and navigate to the project**:
   ```bash
   cd extract-plant-leaf
   ```

2. **Install dependencies**:
   ```bash
   uv sync
   ```

3. **Set up configuration**:
   Copy the example environment file and customize it:
   ```bash
   cp env.example .env
   ```
   
   Edit `.env` file with your settings:
   ```
   OPENAI_API_KEY=your-openai-api-key-here
   IMAGE_PATH=test_images/your_plant.jpg
   MODEL=gpt-4o
   MAX_TOKENS=4000
   # PROMPT=Custom analysis prompt (optional)
   ```

4. **Add test images**:
   Place your plant images in the `test_images/` directory.

## 📖 Usage

### Main Application

The application reads configuration from your `.env` file. Make sure you've set it up properly:

```bash
# Run the main application
uv run python main.py
```

The application will automatically use the configuration from your `.env` file:
- `IMAGE_PATH`: Path to the plant image to analyze
- `MODEL`: OpenAI model (default: gpt-4o)
- `MAX_TOKENS`: Maximum tokens for response (default: 4000)
- `PROMPT`: Custom prompt (optional)
- `OPENAI_API_KEY`: Your OpenAI API key

### Configuration Examples

Edit your `.env` file for different scenarios:

```bash
# Basic usage
IMAGE_PATH=test_images/plant.jpg
MODEL=gpt-4o
MAX_TOKENS=4000

# With different model
MODEL=gpt-4

# With custom prompt
PROMPT=Identify the plant species and describe leaf characteristics in detail

# Analyzing different image
IMAGE_PATH=test_images/another_plant.png
```

### Python API

```python
from src.plant_leaf_extractor import PlantLeafExtractor

# Initialize with default settings
extractor = PlantLeafExtractor()

# Analyze a plant image
result = extractor.extract_leaves("test_images/plant.jpg")
print(result)

# Use a different model
extractor.set_model("gpt-4")

# Custom prompt
custom_result = extractor.extract_leaves(
    "test_images/plant.jpg",
    prompt="Describe the leaf venation patterns in detail"
)
```

### Example Script

Run the provided example script (still uses programmatic approach):

```bash
uv run python example.py
```

This script will:
- Check for test images in the `test_images/` directory
- Analyze the first available image using direct API calls
- Demonstrate different usage patterns
- Show both default and custom prompts

**Note**: The example script doesn't use .env configuration - it demonstrates direct API usage for development and testing purposes.

## 🧪 Testing

Run the test suite:

```bash
# Install test dependencies
uv sync --extra test

# Run tests
uv run pytest

# Run tests with coverage
uv run pytest --cov=src

# Run specific test file
uv run pytest tests/test_extractor.py -v
```

## 🏗️ Project Structure

```
extract-plant-leaf/
├── src/
│   └── plant_leaf_extractor/
│       ├── __init__.py
│       ├── __main__.py
│       └── extractor.py          # Main PlantLeafExtractor class
├── tests/
│   ├── __init__.py
│   └── test_extractor.py         # Unit tests
├── test_images/
│   └── README.md                 # Instructions for test images
├── main.py                       # Main application (uses .env config)
├── example.py                    # Example usage script (programmatic)
├── env.example                   # Environment configuration template
├── pyproject.toml               # Project configuration
└── README.md                    # This file
```

## 📋 API Reference

### PlantLeafExtractor Class

#### Constructor
```python
PlantLeafExtractor(api_key=None, model="gpt-4o")
```

- `api_key` (str, optional): OpenAI API key. Uses environment variable if not provided.
- `model` (str): OpenAI model to use. Defaults to "gpt-4o".

#### Methods

**`extract_leaves(image_path, prompt=None, max_tokens=4000)`**
- Analyzes plant image and extracts leaf information
- Returns: AI-generated analysis as string
- Raises: `FileNotFoundError`, `ValueError`, `RuntimeError`

**`set_model(model)`**
- Changes the OpenAI model
- `model` (str): Model name (e.g., "gpt-4", "gpt-4o")

**`get_model()`**
- Returns: Current model name

### Default Prompts

**User Prompt**:
```
A plant's picture is attached. Can you separate leaves from the plant and return three images that is most clear to you? All returned images should be separate files.
```

**System Prompt**:
```
You are an agriculture expert with deep understanding of botany.
```

## 🛠️ Development

### Setting up Development Environment

```bash
# Clone the repository
git clone <repository-url>
cd extract-plant-leaf

# Install development dependencies
uv sync --extra test

# Install pre-commit hooks (if using)
uv run pre-commit install
```

### Adding New Features

1. Create feature branch
2. Add code in `src/plant_leaf_extractor/`
3. Add tests in `tests/`
4. Update documentation
5. Run tests: `uv run pytest`

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass: `uv run pytest`
6. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Troubleshooting

### Common Issues

**Configuration Errors**:
```
ValueError: OpenAI API key is required
```
- Ensure `OPENAI_API_KEY` is set in your `.env` file

```
Error: IMAGE_PATH must be set in .env file
```
- Make sure you have a `.env` file with `IMAGE_PATH=path/to/your/image.jpg`
- Copy `env.example` to `.env` and customize it

**Invalid Image Error**:
```
ValueError: Invalid image file
```
- Check image format (JPG, PNG, BMP, TIFF supported)
- Ensure image file is not corrupted

**API Rate Limit**:
```
RuntimeError: Error calling OpenAI API: Rate limit exceeded
```
- Wait and retry, or upgrade your OpenAI plan

### Getting Help

- Check the `example.py` script for usage patterns
- Review test files in `tests/` for implementation examples
- Ensure your OpenAI API key has sufficient credits
- Verify image files are in supported formats and under 20MB

## 📊 Supported Models

- `gpt-4o` (default, recommended)
- `gpt-4`
- `gpt-4-turbo`
- Any OpenAI vision-capable model