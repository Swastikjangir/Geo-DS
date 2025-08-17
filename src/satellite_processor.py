"""
Satellite Imagery Processing Module
Handles loading, preprocessing, and preparation of satellite imagery data for disaster detection.
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50V2, EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import warnings
warnings.filterwarnings('ignore')

class SatelliteDataProcessor:
    """
    Comprehensive satellite imagery data processor for disaster detection.
    """
    
    def __init__(self, data_dir: str = "data/raw/satellite imagery", 
                 processed_dir: str = "data/processed/satellite",
                 img_size: tuple = (224, 224)):
        """
        Initialize the satellite data processor.
        
        Args:
            data_dir: Directory containing raw satellite imagery
            processed_dir: Directory to save processed data
            img_size: Target image size for processing
        """
        self.data_dir = Path(data_dir)
        self.processed_dir = Path(processed_dir)
        self.img_size = img_size
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # Define disaster categories
        self.categories = {
            'water_disaster': 'Water_Disaster',
            'fire_disaster': 'Fire_Disaster',
            'land_disaster': 'Land_Disaster',
            'human_damage': 'Human_Damage',
            'damaged_infrastructure': 'Damaged_Infrastructure',
            'non_damage': 'Non_Damage'
        }
        
        self.label_encoder = LabelEncoder()
        self.dataset_info = {}
        
    def scan_dataset(self):
        """Scan and analyze the satellite imagery dataset."""
        print("🔍 Scanning satellite imagery dataset...")
        
        dataset_stats = {}
        total_images = 0
        
        for category_key, category_path in self.categories.items():
            category_dir = self.data_dir / category_path
            if not category_dir.exists():
                print(f"⚠️ Warning: Category {category_path} not found")
                continue
                
            category_images = []
            
            # Handle nested directories (like Fire_Disaster/Wild_Fire)
            for img_path in category_dir.rglob("*.png"):
                if img_path.is_file():
                    category_images.append(img_path)
            
            dataset_stats[category_key] = {
                'path': category_path,
                'count': len(category_images),
                'images': category_images
            }
            total_images += len(category_images)
            
            print(f"📁 {category_path}: {len(category_images)} images")
        
        self.dataset_info = dataset_stats
        print(f"📊 Total images found: {total_images}")
        
        return dataset_stats
    
    def preprocess_image(self, image_path: Path):
        """
        Preprocess a single satellite image.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Preprocessed image array
        """
        try:
            # Load image
            img = cv2.imread(str(image_path))
            if img is None:
                return None
            
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize image
            img = cv2.resize(img, self.img_size)
            
            # Normalize pixel values
            img = img.astype(np.float32) / 255.0
            
            return img
            
        except Exception as e:
            print(f"Error preprocessing {image_path}: {e}")
            return None
    
    def create_dataset(self, test_size: float = 0.2, val_size: float = 0.1, max_samples_per_class: int = 1000):
        """
        Create processed dataset with train/validation/test splits.
        
        Args:
            test_size: Proportion of data for testing
            val_size: Proportion of training data for validation
            max_samples_per_class: Maximum samples to process per class to avoid memory issues
        """
        print("🔄 Creating processed dataset...")
        
        # Scan dataset first
        dataset_stats = self.scan_dataset()
        
        # Prepare data with memory management
        images = []
        labels = []
        category_mapping = {}
        
        for category_key, category_info in dataset_stats.items():
            if category_info['count'] == 0:
                continue
                
            category_images = category_info['images']
            
            # Limit samples per class to avoid memory issues
            if len(category_images) > max_samples_per_class:
                import random
                random.seed(42)
                category_images = random.sample(category_images, max_samples_per_class)
                print(f"Processing {category_key}: {len(category_images)} images (limited from {category_info['count']})")
            else:
                print(f"Processing {category_key}: {len(category_images)} images")
            
            # Process images in smaller batches
            batch_size = 100
            for i in range(0, len(category_images), batch_size):
                batch_images = category_images[i:i + batch_size]
                print(f"  Processing batch {i//batch_size + 1}/{(len(category_images) + batch_size - 1)//batch_size}")
                
                for img_path in batch_images:
                    processed_img = self.preprocess_image(img_path)
                    if processed_img is not None:
                        images.append(processed_img)
                        labels.append(category_key)
                        category_mapping[category_key] = category_info['path']
                
                # Clear some memory
                if len(images) % 500 == 0:
                    print(f"    Processed {len(images)} images so far...")
        
        print(f"✅ Processed {len(images)} images total")
        
        # Convert to numpy arrays in batches to avoid memory issues
        print("Converting to numpy arrays...")
        X = np.array(images, dtype=np.float32)
        y = np.array(labels)
        
        print(f"✅ Final dataset shape: {X.shape}")
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Split dataset
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, random_state=42, stratify=y_temp
        )
        
        # Save processed data
        print("Saving processed data...")
        np.save(self.processed_dir / "X_train.npy", X_train)
        np.save(self.processed_dir / "X_val.npy", X_val)
        np.save(self.processed_dir / "X_test.npy", X_test)
        np.save(self.processed_dir / "y_train.npy", y_train)
        np.save(self.processed_dir / "y_val.npy", y_val)
        np.save(self.processed_dir / "y_test.npy", y_test)
        
        # Save metadata
        metadata = {
            'categories': self.categories,
            'category_mapping': category_mapping,
            'label_encoder_classes': self.label_encoder.classes_.tolist(),
            'img_size': self.img_size,
            'total_images': len(X),
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test),
            'num_classes': len(self.label_encoder.classes_),
            'max_samples_per_class': max_samples_per_class
        }
        
        import json
        with open(self.processed_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✅ Dataset created successfully!")
        print(f"   Train: {len(X_train)} samples")
        print(f"   Validation: {len(X_val)} samples")
        print(f"   Test: {len(X_test)} samples")
        print(f"   Classes: {len(self.label_encoder.classes_)}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test, metadata
    
    def create_data_generators(self, batch_size: int = 32):
        """
        Create data generators with augmentation for training.
        
        Args:
            batch_size: Batch size for training
        """
        print("🔄 Creating data generators...")
        
        # Load processed data
        X_train = np.load(self.processed_dir / "X_train.npy")
        X_val = np.load(self.processed_dir / "X_val.npy")
        y_train = np.load(self.processed_dir / "y_train.npy")
        y_val = np.load(self.processed_dir / "y_val.npy")
        
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            vertical_flip=True,
            zoom_range=0.2,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest'
        )
        
        # No augmentation for validation
        val_datagen = ImageDataGenerator()
        
        # Convert labels to categorical
        num_classes = len(self.label_encoder.classes_)
        y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes)
        y_val_cat = tf.keras.utils.to_categorical(y_val, num_classes)
        
        # Create generators
        train_generator = train_datagen.flow(
            X_train, y_train_cat,
            batch_size=batch_size,
            shuffle=True
        )
        
        val_generator = val_datagen.flow(
            X_val, y_val_cat,
            batch_size=batch_size,
            shuffle=False
        )
        
        print("✅ Data generators created successfully!")
        
        return train_generator, val_generator, num_classes
    
    def analyze_dataset(self):
        """Analyze and visualize the satellite dataset."""
        print("📊 Analyzing satellite dataset...")
        
        # Load metadata
        import json
        with open(self.processed_dir / "metadata.json", 'r') as f:
            metadata = json.load(f)
        
        # Load data
        y_train = np.load(self.processed_dir / "y_train.npy")
        y_val = np.load(self.processed_dir / "y_val.npy")
        y_test = np.load(self.processed_dir / "y_test.npy")
        
        # Create analysis directory
        analysis_dir = Path("reports/figures/satellite")
        analysis_dir.mkdir(parents=True, exist_ok=True)
        
        # Class distribution
        plt.figure(figsize=(12, 6))
        
        # Training set distribution
        plt.subplot(1, 3, 1)
        train_counts = np.bincount(y_train)
        plt.bar(range(len(train_counts)), train_counts)
        plt.title('Training Set Distribution')
        plt.xlabel('Class')
        plt.ylabel('Count')
        
        # Validation set distribution
        plt.subplot(1, 3, 2)
        val_counts = np.bincount(y_val)
        plt.bar(range(len(val_counts)), val_counts)
        plt.title('Validation Set Distribution')
        plt.xlabel('Class')
        plt.ylabel('Count')
        
        # Test set distribution
        plt.subplot(1, 3, 3)
        test_counts = np.bincount(y_test)
        plt.bar(range(len(test_counts)), test_counts)
        plt.title('Test Set Distribution')
        plt.xlabel('Class')
        plt.ylabel('Count')
        
        plt.tight_layout()
        plt.savefig(analysis_dir / "dataset_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Sample images from each class
        X_train = np.load(self.processed_dir / "X_train.npy")
        num_classes = len(self.label_encoder.classes_)
        
        plt.figure(figsize=(15, 10))
        for i in range(num_classes):
            # Find first image of this class
            class_indices = np.where(y_train == i)[0]
            if len(class_indices) > 0:
                sample_idx = class_indices[0]
                plt.subplot(2, 3, i + 1)
                plt.imshow(X_train[sample_idx])
                plt.title(f'Class {i}: {self.label_encoder.classes_[i]}')
                plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(analysis_dir / "sample_images.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Dataset analysis saved to {analysis_dir}")
        
        return metadata

def main():
    """Main function to process satellite imagery data."""
    print("🛰️ Starting Satellite Imagery Processing Pipeline")
    print("=" * 60)
    
    # Initialize processor
    processor = SatelliteDataProcessor()
    
    # Scan dataset
    dataset_stats = processor.scan_dataset()
    
    # Create processed dataset
    X_train, X_val, X_test, y_train, y_val, y_test, metadata = processor.create_dataset()
    
    # Create data generators
    train_generator, val_generator, num_classes = processor.create_data_generators()
    
    # Analyze dataset
    analysis_metadata = processor.analyze_dataset()
    
    print("\n🎯 Satellite Data Processing Complete!")
    print(f"📁 Processed data saved to: {processor.processed_dir}")
    print(f"📊 Total images processed: {metadata['total_images']}")
    print(f"🏷️ Number of classes: {metadata['num_classes']}")
    print(f"📈 Train/Val/Test split: {metadata['train_samples']}/{metadata['val_samples']}/{metadata['test_samples']}")

if __name__ == "__main__":
    main()
