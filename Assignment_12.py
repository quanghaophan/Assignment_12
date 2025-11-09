# Satellite Image Cloud Detection via Azure OpenAI Inference
# Assignment 12 - AI Course

import os
import base64
import requests
from PIL import Image, ImageDraw, ImageFont
from langchain_openai import AzureChatOpenAI
from pydantic import BaseModel, Field
import time
import io

# --- Azure OpenAI Configuration ---
os.environ["AZURE_OPENAI_ENDPOINT"] = "https://aiportalapi.stu-platform.live/jpe"
os.environ["AZURE_OPENAI_API_KEY"] = "sk-h9hNQWLWUQLNhExzhIQWDw"  # Add your API key here
os.environ["AZURE_DEPLOYMENT_NAME"] = "gpt-4o-mini"  

# --- Setup LLM ---
try:
    llm = AzureChatOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        azure_deployment=os.environ["AZURE_DEPLOYMENT_NAME"],
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        api_version="2024-05-01-preview",  
    )
    print("Azure OpenAI connection established successfully")
except Exception as e:
    print(f"Error setting up Azure OpenAI: {e}")
    exit(1)

# --- Output Schema ---
class WeatherResponse(BaseModel):
    accuracy: float = Field(description="The accuracy of the result (0-100)")
    result: str = Field(description="The result of the classification: 'Clear' or 'Cloudy'")

# Setup structured output
llm_with_structured_output = llm.with_structured_output(WeatherResponse)

# --- Mock Input Images (3 sample URLs) ---
mock_images = [
    {
        "url": "https://images.pexels.com/photos/53594/blue-clouds-day-fluffy-53594.jpeg?cs=srgb&dl=pexels-pixabay-53594.jpg&fm=jpg",
        "description": "Blue sky with fluffy white clouds"
    },
    {
        "url": "https://images.pexels.com/photos/281260/pexels-photo-281260.jpeg?cs=srgb&dl=pexels-francesco-ungaro-281260.jpg&fm=jpg",
        "description": "Clear blue sky"
    },
    {
        "url": "https://images.pexels.com/photos/1421903/pexels-photo-1421903.jpeg?cs=srgb&dl=pexels-suliman-sallehi-1421903.jpg&fm=jpg",
        "description": "Dramatic storm clouds"
    },
    {
        "url": "https://images.unsplash.com/photo-1572003818138-19cf96ee15e7?ixlib=rb-4.1.0&ixid=M3wxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8fA%3D%3D&auto=format&fit=crop&q=80&w=987",
        "description": "Partly cloudy sky over mountains"
    },
    {
        "url": "https://images.unsplash.com/photo-1428908728789-d2de25dbd4e2?ixlib=rb-4.1.0&ixid=M3wxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8fA%3D%3D&auto=format&fit=crop&q=80&w=2070",
        "description": "Overcast sky with thick clouds"
    },
    {
        "url": "https://plus.unsplash.com/premium_photo-1675098654728-ad113d7db26e?ixlib=rb-4.1.0&ixid=M3wxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8fA%3D%3D&auto=format&fit=crop&q=80&w=2072",
        "description": "Clear sky with a few scattered clouds"
    },
    {
        "url": "https://images.unsplash.com/photo-1460186136353-977e9d6085a1?ixlib=rb-4.1.0&ixid=M3wxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8fA%3D%3D&auto=format&fit=crop&q=80&w=2070",
        "description": "spacex"
    }
]

def load_image_from_url(image_url):
    """
    Load image from URL and convert to base64
    
    Args:
        image_url (str): URL of the image
        
    Returns:
        str: Base64 encoded image data
    """
    try:
        print(f"Loading image from: {image_url}")
        response = requests.get(image_url, timeout=10)
        response.raise_for_status()
        
        image_bytes = response.content
        image_data_base64 = base64.b64encode(image_bytes).decode("utf-8")
        
        print(f"Image loaded successfully (Size: {len(image_bytes)} bytes)")
        return image_data_base64
        
    except requests.exceptions.RequestException as e:
        print(f"Error loading image: {e}")
        return None
    except Exception as e:
        print(f"Unexpected error: {e}")
        return None

def display_image_with_label(image_url, prediction, accuracy, image_number):
    """
    Display image with predicted label overlay
    
    Args:
        image_url (str): URL of the image
        prediction (str): Classification result ('Clear' or 'Cloudy')
        accuracy (float): Confidence score
        image_number (int): Image sequence number
    """
    try:
        # Download image
        response = requests.get(image_url, timeout=10)
        response.raise_for_status()
        
        # Open image with PIL
        image = Image.open(io.BytesIO(response.content))
        
        # Resize image for display (max 800px width)
        max_width = 800
        if image.width > max_width:
            ratio = max_width / image.width
            new_height = int(image.height * ratio)
            image = image.resize((max_width, new_height), Image.Resampling.LANCZOS)
        
        # Create a copy for drawing
        img_with_label = image.copy()
        draw = ImageDraw.Draw(img_with_label)
        
        # Prepare label text
        label_text = f"PREDICTION: {prediction} ({accuracy:.1f}%)"
        
        # Try to use a font, fallback to default if not available
        try:
            font_size = max(20, image.width // 40)  # Dynamic font size
            font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", font_size)
        except:
            font = ImageFont.load_default()
        
        # Calculate text position and background
        bbox = draw.textbbox((0, 0), label_text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        # Position at bottom of image with padding
        padding = 10
        x = padding
        y = image.height - text_height - padding * 2
        
        # Draw background rectangle for text
        bg_color = (255, 0, 0, 180) if prediction == "Cloudy" else (0, 255, 0, 180)
        draw.rectangle([x - padding, y - padding, x + text_width + padding, y + text_height + padding], 
                      fill=bg_color)
        
        # Draw text
        draw.text((x, y), label_text, font=font, fill=(255, 255, 255))
        
        # Save image with label
        output_filename = f"result_image_{image_number}_{prediction.lower()}.jpg"
        img_with_label.save(output_filename, "JPEG", quality=90)
        
        print(f"Image with label saved as: {output_filename}")
        print(f"Original size: {image.width}x{image.height}")
        
    except Exception as e:
        print(f"Error displaying image with label: {e}")
        print("Continuing with text-only results...")

def classify_satellite_image(image_base64):
    """
    Classify satellite image as Clear or Cloudy using Azure OpenAI
    
    Args:
        image_base64 (str): Base64 encoded image data
        
    Returns:
        dict: Classification result with accuracy
    """
    
    # --- Prompt Construction ---
    # LANGCHAIN MULTIMODAL DATA FORMAT
    # Following LangChain documentation for passing image + text to LLM:
    # https://python.langchain.com/docs/how_to/multimodal_inputs/
    message = [
        {
            "role": "system",
            "content": """You are an expert satellite image analyst. Based on the satellite image provided, classify the scene as either:
            'Clear' (no significant clouds, clear sky visible) or 'Cloudy' (visible clouds covering the scene).
            
            Analyze the image carefully and provide:
            1. A classification result: either 'Clear' or 'Cloudy'
            2. An accuracy score (0-100) representing your confidence in the classification
            
            Be precise and consistent in your analysis.""",
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Classify this satellite/sky image as either 'Clear' or 'Cloudy' and provide your confidence accuracy percentage.",
                },
                {
                    # Multimodal: Image data in base64 format
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                },
            ],
        },
    ]
    
    try:
        print("Sending image to Azure OpenAI for analysis...")
        result = llm_with_structured_output.invoke(message)
        
        return {
            "prediction": result.result,
            "accuracy": result.accuracy,
            "status": "success"
        }
        
    except Exception as e:
        print(f"Error during classification: {e}")
        return {
            "prediction": "Error",
            "accuracy": 0.0,
            "status": "error",
            "error": str(e)
        }

def process_satellite_images():
    """
    Process all mock satellite images and display results
    """
    print("SATELLITE IMAGE CLOUD DETECTION SYSTEM")
    print("=" * 60)
    print(f"Processing {len(mock_images)} satellite images...\n")
    
    results = []
    
    for i, image_data in enumerate(mock_images, 1):
        print(f"\nIMAGE {i}/{len(mock_images)}")
        print("-" * 40)
        print(f"Description: {image_data['description']}")
        print(f"URL: {image_data['url']}")
        
        # Load image from URL
        image_base64 = load_image_from_url(image_data['url'])
        
        if image_base64 is None:
            print("WARNING: Skipping this image due to loading error\n")
            continue
        
        # Classify the image
        classification_result = classify_satellite_image(image_base64)
        
        if classification_result['status'] == 'success':
            print(f"PREDICTION: {classification_result['prediction']}")
            print(f"ACCURACY: {classification_result['accuracy']:.1f}%")
            
            # Display result
            print(f"RESULT: {classification_result['prediction']} ({classification_result['accuracy']:.1f}% confidence)")
            
            # VISUALLY PRESENT IMAGE WITH PREDICTED LABEL
            print("Creating visual result...")
            display_image_with_label(
                image_data['url'], 
                classification_result['prediction'], 
                classification_result['accuracy'], 
                i
            )
            
        else:
            print(f"Classification failed: {classification_result.get('error', 'Unknown error')}")
        
        results.append({
            'image_number': i,
            'description': image_data['description'],
            'url': image_data['url'],
            'prediction': classification_result['prediction'],
            'accuracy': classification_result['accuracy'],
            'status': classification_result['status']
        })
        
        # Add small delay between requests
        if i < len(mock_images):
            print("Waiting 2 seconds before next image...")
            time.sleep(2)
    
    return results

def display_summary(results):
    """
    Display summary of all classification results
    
    Args:
        results (list): List of classification results
    """
    print("\n" + "=" * 60)
    print("CLASSIFICATION SUMMARY")
    print("=" * 60)
    
    successful_results = [r for r in results if r['status'] == 'success']
    
    if successful_results:
        print(f"Successfully processed: {len(successful_results)}/{len(results)} images")
        print("\nDETAILED RESULTS:")
        print("-" * 60)
        
        for result in results:
            status_text = "SUCCESS" if result['status'] == 'success' else "FAILED"
            
            print(f"[{status_text}] Image {result['image_number']}: {result['prediction']} ({result['accuracy']:.1f}%)")
            print(f"   Description: {result['description']}")
        
        # Statistics
        cloudy_count = len([r for r in successful_results if r['prediction'] == 'Cloudy'])
        clear_count = len([r for r in successful_results if r['prediction'] == 'Clear'])
        avg_accuracy = sum([r['accuracy'] for r in successful_results]) / len(successful_results) if successful_results else 0
        
        print("\nSTATISTICS:")
        print("-" * 30)
        print(f"Cloudy images: {cloudy_count}")
        print(f"Clear images: {clear_count}")
        print(f"Average accuracy: {avg_accuracy:.1f}%")
        
    else:
        print("No images were successfully processed")

def main():
    """
    Main function to run the satellite image cloud detection system
    """
    try:
        print("Starting Satellite Image Cloud Detection System...")
        print("Using Azure OpenAI GPT-4o-mini model")
        print("Processing images from web URLs\n")
        
        # Process all images
        results = process_satellite_images()
        
        # Display summary
        display_summary(results)
        
        print("\nCloud detection analysis completed!")

    except KeyboardInterrupt:
        print("\nProcess interrupted by user")
    except Exception as e:
        print(f"\nUnexpected error in main execution: {e}")

if __name__ == "__main__":
    main()