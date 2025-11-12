import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import sys

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import load_images_from_directory
from model.feature_extractor import extract_features

def prepare_data(data_dir='data'):
    """
    Load and prepare training data from all disease categories.
    
    Args:
        data_dir: Root directory containing disease subdirectories
    
    Returns:
        X: Feature matrix
        y: Label vector
        class_names: List of class names
    """
    X = []
    y = []
    class_names = []
    
    # Define disease categories
    categories = ['healthy', 'brown_spot', 'bacterial_leaf_blight', 'leaf_blast']
    
    for category in categories:
        category_path = os.path.join(data_dir, category)
        if not os.path.exists(category_path):
            print(f"Warning: {category_path} does not exist. Skipping...")
            continue
        
        images = load_images_from_directory(category_path)
        
        if len(images) == 0:
            print(f"Warning: No images found in {category_path}")
            continue
        
        # Extract features for each image
        for img in images:
            features = extract_features(img)
            X.append(features)
            y.append(category)
        
        class_names.append(category)
        print(f"Loaded {len(images)} images from {category}")
    
    if len(X) == 0:
        raise ValueError("No training data found. Please add images to the data directories.")
    
    return np.array(X), np.array(y), class_names

def train_model():
    """
    Train the disease classifier model.
    """
    print("Loading training data...")
    X, y, class_names = prepare_data()
    
    print(f"\nTotal samples: {len(X)}")
    print(f"Feature dimension: {X.shape[1]}")
    print(f"Classes: {class_names}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Train classifier
    print("\nTraining Random Forest classifier...")
    classifier = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    classifier.fit(X_train, y_train)
    
    # Evaluate
    print("\nEvaluating model...")
    y_pred = classifier.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nTest Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    # Save model
    model_path = 'model/classifier.pkl'
    os.makedirs('model', exist_ok=True)
    with open(model_path, 'wb') as f:
        pickle.dump(classifier, f)
    
    print(f"\nModel saved to {model_path}")
    return classifier

if __name__ == "__main__":
    train_model()

