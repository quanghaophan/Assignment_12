# Satellite Image Cloud Detection via Azure OpenAI Inference

## 📋 Overview

This project implements a comprehensive satellite image cloud detection system using Azure OpenAI's GPT-4o-mini model. The system can classify satellite images as either "Cloudy" or "Clear" with confidence scores, and **visually displays results with labeled images**. It leverages the power of Large Language Models (LLMs) for visual scene analysis through multimodal input processing.

## 🎯 Objective

To build a complete cloud detection solution that can:
- Accept satellite images as input (via URLs)
- Use LLM for inference through Azure OpenAI with **multimodal data support**
- Return classification labels: "Cloudy" or "Clear" with confidence scores
- **Visually present images with predicted labels overlaid**
- Save result images with color-coded predictions
- Enable fast, API-driven cloud detection without complex ML model setup

## 🚀 Problem Solved

- **Manual Inspection Issues**: Eliminates time-consuming manual inspection of satellite imagery
- **Technical Complexity**: Removes the need for complex deep learning model deployment
- **Scalability**: Provides instant classification suitable for large datasets
- **Accessibility**: Offers a code-free solution for non-technical users
- **Visual Verification**: Allows users to visually verify results with labeled images
- **Integration**: Enables easy integration into operational pipelines

## 📁 Project Structure

```
Assignment_12/
├── Assignment_12.py          # Main application file
├── README.md                 # This documentation file
└── result_image_*.jpg        # Generated result images with labels
```

## ✨ Key Features

### 🔧 Core Functionality
- **Multimodal LLM Processing**: Uses LangChain format for text + image inputs
- **Automated Image Download**: Fetches images from web URLs automatically
- **Structured Output**: Pydantic models ensure consistent API responses
- **Error Handling**: Robust error management with graceful degradation

### �️ Visual Features  
- **Image Labeling**: Automatically overlays predictions on original images
- **Color-Coded Results**: Red background for "Cloudy", green for "Clear"
- **Smart Resizing**: Automatically resizes images while maintaining aspect ratio
- **Dynamic Font Sizing**: Adapts text size based on image dimensions
- **High-Quality Output**: Saves results as JPEG with optimized quality

### 📊 Analytics
- **Batch Processing**: Handles multiple images (currently 7 sample images)
- **Statistical Summary**: Provides accuracy metrics and category counts
- **Progress Tracking**: Real-time processing status with numbered progress
- **Confidence Scoring**: Each prediction includes accuracy percentage

## �🛠️ Installation & Setup

### Prerequisites

1. **Python 3.8+** installed on your system
2. **Azure OpenAI API access** (API key and endpoint)
3. **Internet connection** for downloading images and API calls

### Step 1: Install Required Dependencies

```bash
pip install langchain-openai pillow requests pydantic
```

**Package Breakdown:**
- `langchain-openai`: Azure OpenAI integration with LangChain
- `pillow`: Python Imaging Library for image processing and labeling
- `requests`: HTTP library for downloading images from URLs
- `pydantic`: Data validation and settings management

### Step 2: Configure Azure OpenAI Credentials

Before running the application, you need to set up your Azure OpenAI credentials in the code:

1. Open `Assignment_12.py`
2. Locate line 13: `os.environ["AZURE_OPENAI_API_KEY"] = ""`
3. Replace the empty string with your actual Azure OpenAI API key

```python
os.environ["AZURE_OPENAI_API_KEY"] = "your-actual-api-key-here"
```

**Note:** The endpoint and deployment name are pre-configured for the course environment.

## 🏃‍♂️ How to Run

### Method 1: Direct Execution
```bash
cd "AI Course/Assignment_12"
python Assignment_12.py
```

### Method 2: Using Python Module
```bash
python -m Assignment_12
```

## 📊 Expected Output

The application will process 7 satellite images and provide both **text results** and **visual outputs**:

### Console Output Example:
```
SATELLITE IMAGE CLOUD DETECTION SYSTEM
============================================================
Processing 7 satellite images...

IMAGE 1/7
----------------------------------------
Description: Blue sky with fluffy white clouds
URL: https://images.pexels.com/photos/53594/...
Loading image from: https://images.pexels.com/...
Image loaded successfully (Size: 403755 bytes)
Sending image to Azure OpenAI for analysis...
PREDICTION: Cloudy
ACCURACY: 75.0%
RESULT: Cloudy (75.0% confidence)
📸 Creating visual result...
Image with label saved as: result_image_1_cloudy.jpg
Original size: 800x600
```

### Visual Output Files:
```
result_image_1_cloudy.jpg    ← Cloudy prediction with red label
result_image_2_clear.jpg     ← Clear prediction with green label
result_image_3_clear.jpg     ← Clear prediction with green label
result_image_4_clear.jpg     ← Clear prediction with green label
result_image_5_cloudy.jpg    ← Cloudy prediction with red label
result_image_6_cloudy.jpg    ← Cloudy prediction with red label
result_image_7_clear.jpg     ← Clear prediction with green label
```

### Final Summary
```
CLASSIFICATION SUMMARY
============================================================
Successfully processed: 7/7 images

DETAILED RESULTS:
------------------------------------------------------------
[SUCCESS] Image 1: Cloudy (75.0%)
   Description: Blue sky with fluffy white clouds
[SUCCESS] Image 2: Clear (95.0%)
   Description: Clear blue sky
...

STATISTICS:
------------------------------
Cloudy images: 3
Clear images: 4
Average accuracy: 86.4%
```

## 🔧 Technical Implementation

### Core Components

1. **Azure OpenAI Integration**
   - Uses `AzureChatOpenAI` from LangChain with multimodal support
   - Configured with structured output using Pydantic models
   - Implements proper error handling and retry mechanisms
   - API version: `2024-05-01-preview` for vision capabilities

2. **Image Processing Pipeline**
   - **Download**: Fetches images from URLs using `requests`
   - **Encoding**: Converts images to base64 encoding for API transmission
   - **Format Support**: Handles various image formats (JPEG, PNG)
   - **Validation**: Checks image size and format before processing

3. **Multimodal Prompting (✅ Assignment Requirement)**
   - **LangChain Format**: Follows official documentation for multimodal inputs
   - **Combined Input**: Text + image in single API call using proper structure
   - **Reference**: `https://python.langchain.com/docs/how_to/multimodal_inputs/`
   - **Format**: `{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,{base64_string}"}}`

4. **Visual Results Generation (✅ Assignment Requirement)**
   - **Image Overlay**: Automatically adds prediction labels to original images  
   - **Color Coding**: Red background for "Cloudy", green for "Clear"
   - **Smart Sizing**: Dynamic font and positioning based on image dimensions
   - **Quality Output**: Saves high-quality JPEG results with descriptive filenames

5. **Result Processing & Analytics**
   - **Structured Parsing**: Uses Pydantic models for consistent LLM responses
   - **Statistics**: Calculates accuracy metrics and category distributions
   - **Batch Handling**: Processes multiple images with progress tracking

### Advanced Features

- **Automatic Input Processing**: Uses 7 predefined image URLs (no manual input required)
- **Comprehensive Logging**: Detailed console output for monitoring progress
- **Error Handling**: Robust error handling for network issues and API failures  
- **Statistical Analysis**: Provides summary statistics and accuracy metrics
- **Image Resizing**: Smart resizing maintaining aspect ratio (max 800px width)
- **Font Adaptation**: Dynamic font sizing based on image dimensions
- **Quality Control**: High-quality JPEG output with optimized compression

## 📚 LangChain Multimodal Documentation & Implementation

### ✅ Assignment Requirement: Multimodal Data Support

This project implements the official LangChain approach for passing multimodal data (text + images) to LLMs:

**Implementation in Code (Lines 175-195):**
```python
# ✅ LANGCHAIN MULTIMODAL DATA FORMAT
# Following LangChain documentation for passing image + text to LLM:
# https://python.langchain.com/docs/how_to/multimodal_inputs/

message = [
    {
        "role": "system",
        "content": "System prompt for image analysis"
    },
    {
        "role": "user", 
        "content": [
            {
                "type": "text",
                "text": "Classify this satellite/sky image as either 'Clear' or 'Cloudy'..."
            },
            {
                # Multimodal: Image data in base64 format
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
            }
        ]
    }
]
```

**Key Implementation Details:**
- **Base64 Encoding**: Images must be base64 encoded for transmission
- **URL Scheme**: Use `data:image/[format];base64,` URL scheme  
- **Combined Context**: Mix text instructions with image data for optimal results
- **Model Support**: Compatible with GPT-4V, GPT-4o, and similar vision models

**Reference Links:**
- [LangChain Multimodal Documentation](https://python.langchain.com/docs/how_to/multimodal_inputs/)
- [Azure OpenAI Vision API Guide](https://learn.microsoft.com/en-us/azure/ai-services/openai/how-to/gpt-with-vision)

## ✅ Assignment Requirements Checklist

### Required Features - **ALL IMPLEMENTED ✅**

1. **✅ Visually present the image back to the user with predicted label shown**
   - **Function**: `display_image_with_label()` (lines 100-158)
   - **Output**: 7 labeled image files with color-coded predictions
   - **Features**: Auto-resize, dynamic fonts, high-quality JPEG output

2. **✅ LangChain document source to support passing multimodal data to LLM**
   - **Implementation**: Lines 175-195 with official LangChain format
   - **Documentation**: Comprehensive comments and references included
   - **Format**: Proper `{"type": "image_url", "image_url": {...}}` structure

3. **✅ Single File Implementation** 
   - **File**: `Assignment_12.py` contains all functionality
   - **Dependencies**: Standard packages only (langchain-openai, pillow, requests, pydantic)

4. **✅ Automated Input (No Manual Input)**
   - **Implementation**: 7 predefined image URLs in `mock_images` list
   - **Processing**: Automatic batch processing of all images

5. **✅ Console Logging & Results**
   - **Progress Tracking**: Real-time processing updates
   - **Detailed Output**: Classification results with confidence scores
   - **Summary Statistics**: Final analytics and success metrics

## 🎓 Knowledge & Experience Gained

### Technical Skills Developed

1. **Multimodal AI Integration**
   - Mastered combining text and image inputs for LLM processing
   - Deep understanding of base64 encoding for image transmission  
   - Advanced experience with structured output parsing using Pydantic
   - **New**: Image processing and overlay techniques with PIL

2. **Azure OpenAI API Usage**
   - Practical experience with enterprise AI services
   - Understanding of API versioning and endpoint management (`2024-05-01-preview`)
   - Knowledge of rate limiting and error handling best practices
   - **New**: Vision model capabilities and multimodal prompt engineering

3. **Computer Vision Applications**
   - **New**: PIL-based image manipulation and labeling
   - **New**: Dynamic image resizing and quality optimization
   - Understanding of when to use LLMs vs traditional CV models
   - Experience with confidence scoring and result interpretation
   - **New**: Color-coded visual feedback systems

### Industry Applications

1. **Agriculture**: Crop monitoring and weather pattern analysis with visual verification
2. **Logistics**: Route planning based on weather conditions with image documentation  
3. **Climate Analytics**: Environmental monitoring and research with automated labeling
4. **Media**: Content categorization and weather reporting with visual evidence
5. **Aviation**: Flight planning and safety assessments with image analysis
6. **Insurance**: Damage assessment with automated image classification

### Best Practices Learned

1. **API Design**: Structured input/output for better integration
2. **Error Handling**: Graceful degradation and user feedback  
3. **Visual UX**: Color-coded results and clear image labeling
4. **Logging**: Comprehensive progress tracking for debugging
5. **Code Organization**: Modular functions for maintainability
6. **Image Processing**: Efficient resizing and quality optimization
7. **Documentation**: Clear setup instructions and feature explanations

## 🔮 Future Enhancements

1. **Web Interface**: Streamlit or Flask web application with drag-drop upload
2. **Batch Processing**: Handle multiple images simultaneously with parallel processing  
3. **Cloud Storage**: Integration with Azure Blob Storage or AWS S3 for large datasets
4. **Advanced Analytics**: Historical trend analysis and reporting dashboards
5. **Real-time Processing**: Webhook integration for automated workflows
6. **Mobile App**: iOS/Android app with camera integration
7. **Custom Models**: Fine-tuning for specific satellite imagery types
8. **Export Options**: PDF reports with embedded labeled images

## ⚠️ Important Notes

- **API Configuration**: Ensure your Azure OpenAI API key is properly configured in line 14
- **Internet Required**: Connection needed for image downloads and API calls
- **Custom Data**: Modify `mock_images` list for your own image URLs
- **Costs**: API costs apply based on Azure OpenAI pricing (vision calls are more expensive)
- **File Output**: Result images saved in current directory with descriptive names
- **Dependencies**: All required packages must be installed via pip
- **Image Limitations**: Maximum image size typically 20MB per Azure OpenAI limits
- Image size limitations may apply (typically 20MB max per image)

## 🤝 Support

For technical issues or questions:
1. Check Azure OpenAI service status
2. Verify API credentials and quotas
3. Ensure all dependencies are properly installed
4. Review error logs for specific issues

---

**Course**: AI Course - Assignment 12  
**Date**: November 9, 2025  
**Technology Stack**: Python, Azure OpenAI, LangChain, Pydantic, PIL  
**Features**: Multimodal AI, Image Classification, Visual Results, Batch Processing