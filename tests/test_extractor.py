"""Unit tests for PlantLeafExtractor."""

import os
import pytest
from unittest.mock import Mock, patch, mock_open
from pathlib import Path

from src.plant_leaf_extractor.extractor import PlantLeafExtractor


class TestPlantLeafExtractor:
    """Test cases for PlantLeafExtractor class."""
    
    def test_init_with_api_key(self):
        """Test initialization with API key provided."""
        extractor = PlantLeafExtractor(api_key="test-key")
        assert extractor.api_key == "test-key"
        assert extractor.model == "gpt-4o"  # default model
    
    def test_init_without_api_key_env_var(self):
        """Test initialization without API key should raise ValueError."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError) as exc_info:
                PlantLeafExtractor()
            assert "OpenAI API key is required" in str(exc_info.value)
    
    @patch.dict(os.environ, {"OPENAI_API_KEY": "env-test-key"})
    def test_init_with_env_var(self):
        """Test initialization with API key from environment."""
        extractor = PlantLeafExtractor()
        assert extractor.api_key == "env-test-key"
    
    def test_set_model(self):
        """Test setting a custom model."""
        extractor = PlantLeafExtractor(api_key="test-key")
        extractor.set_model("gpt-4-turbo")
        assert extractor.get_model() == "gpt-4-turbo"
    
    def test_validate_image_file_not_found(self):
        """Test validation with non-existent file."""
        extractor = PlantLeafExtractor(api_key="test-key")
        with pytest.raises(FileNotFoundError):
            extractor._validate_image("non_existent_file.jpg")
    
    @patch("pathlib.Path.exists")
    @patch("PIL.Image.open")
    def test_validate_image_invalid_file(self, mock_open, mock_exists):
        """Test validation with invalid image file."""
        mock_exists.return_value = True
        mock_open.side_effect = Exception("Invalid image")
        
        extractor = PlantLeafExtractor(api_key="test-key")
        with pytest.raises(ValueError) as exc_info:
            extractor._validate_image("invalid_image.jpg")
        assert "Invalid image file" in str(exc_info.value)
    
    @patch("pathlib.Path.exists")
    @patch("PIL.Image.open")
    @patch("builtins.open", new_callable=mock_open, read_data=b"fake image data")
    def test_encode_image(self, mock_file, mock_pil_open, mock_exists):
        """Test image encoding to base64."""
        mock_exists.return_value = True
        mock_img = Mock()
        mock_pil_open.return_value.__enter__.return_value = mock_img
        
        extractor = PlantLeafExtractor(api_key="test-key")
        result = extractor._encode_image("test_image.jpg")
        
        # Check that result is base64 encoded
        import base64
        expected = base64.b64encode(b"fake image data").decode('utf-8')
        assert result == expected
    
    @patch("pathlib.Path.exists")
    @patch("PIL.Image.open")
    @patch("builtins.open", new_callable=mock_open, read_data=b"fake image data")
    @patch("src.plant_leaf_extractor.extractor.OpenAI")
    def test_extract_leaves_success(self, mock_openai, mock_file, mock_pil_open, mock_exists):
        """Test successful leaf extraction."""
        # Setup mocks
        mock_exists.return_value = True
        mock_img = Mock()
        mock_pil_open.return_value.__enter__.return_value = mock_img
        
        mock_response = Mock()
        mock_response.choices[0].message.content = "Extracted leaf analysis"
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client
        
        # Test extraction
        extractor = PlantLeafExtractor(api_key="test-key")
        result = extractor.extract_leaves("test_image.jpg")
        
        assert result == "Extracted leaf analysis"
        mock_client.chat.completions.create.assert_called_once()
    
    @patch("pathlib.Path.exists")
    @patch("PIL.Image.open")
    @patch("builtins.open", new_callable=mock_open, read_data=b"fake image data")
    @patch("src.plant_leaf_extractor.extractor.OpenAI")
    def test_extract_leaves_api_error(self, mock_openai, mock_file, mock_pil_open, mock_exists):
        """Test leaf extraction with API error."""
        # Setup mocks
        mock_exists.return_value = True
        mock_img = Mock()
        mock_pil_open.return_value.__enter__.return_value = mock_img
        
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = Exception("API Error")
        mock_openai.return_value = mock_client
        
        # Test extraction with error
        extractor = PlantLeafExtractor(api_key="test-key")
        with pytest.raises(RuntimeError) as exc_info:
            extractor.extract_leaves("test_image.jpg")
        assert "Error calling OpenAI API" in str(exc_info.value)
    
    def test_custom_prompt(self):
        """Test using custom prompt."""
        extractor = PlantLeafExtractor(api_key="test-key")
        custom_prompt = "Custom analysis prompt"
        
        with patch.object(extractor, '_validate_image'), \
             patch.object(extractor, '_encode_image', return_value="base64data"), \
             patch.object(extractor.client.chat.completions, 'create') as mock_create:
            
            mock_response = Mock()
            mock_response.choices[0].message.content = "Custom response"
            mock_create.return_value = mock_response
            
            result = extractor.extract_leaves("test.jpg", prompt=custom_prompt)
            
            # Check that custom prompt was used
            call_args = mock_create.call_args
            messages = call_args[1]['messages']
            user_message = messages[1]['content'][0]['text']
            assert user_message == custom_prompt
