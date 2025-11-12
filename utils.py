import os
import numpy as np
from PIL import Image
import cv2

def preprocess_image(image, target_size=(224, 224)):
    """
    Preprocess image for feature extraction.
    
    Args:
        image: PIL Image object
        target_size: Tuple of (width, height) for resizing
    
    Returns:
        Preprocessed image as numpy array
    """
    # Convert PIL to numpy array
    img_array = np.array(image)
    
    # Convert RGB to BGR if needed (for OpenCV)
    if len(img_array.shape) == 3 and img_array.shape[2] == 3:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    # Resize image
    img_resized = cv2.resize(img_array, target_size)
    
    return img_resized

def load_images_from_directory(directory):
    """
    Load all images from a directory.
    
    Args:
        directory: Path to directory containing images
    
    Returns:
        List of image arrays
    """
    images = []
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    
    if not os.path.exists(directory):
        return images
    
    for filename in os.listdir(directory):
        if filename.lower().endswith(valid_extensions):
            img_path = os.path.join(directory, filename)
            try:
                img = Image.open(img_path)
                img_array = preprocess_image(img)
                images.append(img_array)
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
    
    return images
