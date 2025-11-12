import numpy as np
import cv2

def extract_features(image):
    """
    Extract features from a preprocessed image.
    
    Args:
        image: Preprocessed image as numpy array
    
    Returns:
        Feature vector as numpy array
    """
    features = []
    
    # Color features (mean and std for each channel)
    if len(image.shape) == 3:
        for channel in range(3):
            features.append(np.mean(image[:, :, channel]))
            features.append(np.std(image[:, :, channel]))
    else:
        features.append(np.mean(image))
        features.append(np.std(image))
    
    # Texture features using GLCM-like statistics
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    
    # Calculate gradient magnitude
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
    features.append(np.mean(gradient_magnitude))
    features.append(np.std(gradient_magnitude))
    
    # Histogram features
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    features.append(np.mean(hist))
    features.append(np.std(hist))
    
    return np.array(features)

