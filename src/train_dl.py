"""
Deep Learning Training Module
Implements CNN models for satellite imagery disaster detection and LSTM models for time-series prediction.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras.applications import ResNet50V2, EfficientNetB0, VGG16
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Conv2D, MaxPooling2D, Flatten
from tensorflow.keras.layers import LSTM, Bidirectional, TimeDistributed, Input, Concatenate
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.regularizers import l2

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split

class DisasterCNNModel:
    """
    CNN model for satellite imagery disaster detection.
    """
    
    def __init__(self, num_classes: int, img_size: tuple = (224, 224), model_type: str = 'resnet'):
        """
        Initialize CNN model.
        
        Args:
            num_classes: Number of disaster classes
            img_size: Input image size
            model_type: Type of base model ('resnet', 'efficientnet', 'vgg', 'custom')
        """
        self.num_classes = num_classes
        self.img_size = img_size
        self.model_type = model_type
        self.model = None
        self.history = None
        
    def build_resnet_model(self):
        """Build ResNet50V2 based model."""
        base_model = ResNet50V2(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dense(512, activation='relu', kernel_regularizer=l2(0.01)),
            Dropout(0.5),
            Dense(256, activation='relu', kernel_regularizer=l2(0.01)),
            Dropout(0.3),
            Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def build_efficientnet_model(self):
        """Build EfficientNetB0 based model."""
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dense(512, activation='relu', kernel_regularizer=l2(0.01)),
            Dropout(0.5),
            Dense(256, activation='relu', kernel_regularizer=l2(0.01)),
            Dropout(0.3),
            Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def build_vgg_model(self):
        """Build VGG16 based model."""
        base_model = VGG16(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dense(512, activation='relu', kernel_regularizer=l2(0.01)),
            Dropout(0.5),
            Dense(256, activation='relu', kernel_regularizer=l2(0.01)),
            Dropout(0.3),
            Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def build_custom_cnn(self):
        """Build custom CNN architecture."""
        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=(*self.img_size, 3)),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Conv2D(128, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Conv2D(256, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(512, activation='relu', kernel_regularizer=l2(0.01)),
            Dropout(0.5),
            Dense(256, activation='relu', kernel_regularizer=l2(0.01)),
            Dropout(0.3),
            Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def build_model(self):
        """Build the CNN model based on specified type."""
        if self.model_type == 'resnet':
            self.model = self.build_resnet_model()
        elif self.model_type == 'efficientnet':
            self.model = self.build_efficientnet_model()
        elif self.model_type == 'vgg':
            self.model = self.build_vgg_model()
        elif self.model_type == 'custom':
            self.model = self.build_custom_cnn()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        return self.model
    
    def compile_model(self, learning_rate: float = 0.001):
        """Compile the model."""
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"✅ Model compiled successfully!")
        print(f"   Model type: {self.model_type}")
        print(f"   Number of classes: {self.num_classes}")
        print(f"   Input shape: {(*self.img_size, 3)}")
        print(f"   Total parameters: {self.model.count_params():,}")
    
    def get_callbacks(self, model_save_path: str):
        """Get training callbacks."""
        callbacks = [
            EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                filepath=model_save_path,
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        return callbacks
    
    def train(self, train_generator, val_generator, epochs: int = 50, 
              batch_size: int = 32, model_save_path: str = None):
        """Train the CNN model."""
        if model_save_path is None:
            model_save_path = f"models/dl/cnn_{self.model_type}_model.h5"
        
        # Ensure model directory exists
        Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Get callbacks
        callbacks = self.get_callbacks(model_save_path)
        
        # Train model
        print(f"🚀 Starting training for {self.model_type} model...")
        print(f"   Epochs: {epochs}")
        print(f"   Batch size: {batch_size}")
        print(f"   Model will be saved to: {model_save_path}")
        
        self.history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=1
        )
        
        print(f"✅ Training completed!")
        return self.history
    
    def evaluate(self, X_test, y_test):
        """Evaluate the trained model."""
        print("🔍 Evaluating model performance...")
        
        # Convert labels to categorical if needed
        if len(y_test.shape) == 1:
            y_test_cat = to_categorical(y_test, self.num_classes)
        else:
            y_test_cat = y_test
        
        # Make predictions
        y_pred_proba = self.model.predict(X_test)
        y_pred = np.argmax(y_pred_proba, axis=1)
        y_true = np.argmax(y_test_cat, axis=1)
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        
        print(f"📊 Model Performance:")
        print(f"   Accuracy: {accuracy:.4f}")
        
        # Classification report
        print("\n📋 Classification Report:")
        print(classification_report(y_true, y_pred))
        
        return {
            'accuracy': accuracy,
            'y_pred': y_pred,
            'y_true': y_true,
            'y_pred_proba': y_pred_proba
        }
    
    def plot_training_history(self, save_path: str = None):
        """Plot training history."""
        if self.history is None:
            print("⚠️ No training history available")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Top-3 Accuracy
        if 'top_3_accuracy' in self.history.history:
            axes[1, 0].plot(self.history.history['top_3_accuracy'], label='Training Top-3 Accuracy')
            axes[1, 0].plot(self.history.history['val_top_3_accuracy'], label='Validation Top-3 Accuracy')
            axes[1, 0].set_title('Top-3 Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Top-3 Accuracy')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Learning Rate
        if 'lr' in self.history.history:
            axes[1, 1].plot(self.history.history['lr'], label='Learning Rate')
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Training history saved to: {save_path}")
        
        plt.show()

class DisasterLSTMModel:
    """
    LSTM model for time-series weather prediction.
    """
    
    def __init__(self, sequence_length: int = 24, num_features: int = 10, num_classes: int = 2):
        """
        Initialize LSTM model.
        
        Args:
            sequence_length: Length of time sequence
            num_features: Number of input features
            num_classes: Number of output classes
        """
        self.sequence_length = sequence_length
        self.num_features = num_features
        self.num_classes = num_classes
        self.model = None
        self.history = None
    
    def build_model(self):
        """Build LSTM model."""
        model = Sequential([
            LSTM(128, return_sequences=True, input_shape=(self.sequence_length, self.num_features)),
            Dropout(0.3),
            LSTM(64, return_sequences=False),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dropout(0.2),
            Dense(self.num_classes, activation='softmax')
        ])
        
        self.model = model
        return model
    
    def compile_model(self, learning_rate: float = 0.001):
        """Compile the LSTM model."""
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"✅ LSTM Model compiled successfully!")
        print(f"   Sequence length: {self.sequence_length}")
        print(f"   Number of features: {self.num_features}")
        print(f"   Number of classes: {self.num_classes}")
        print(f"   Total parameters: {self.model.count_params():,}")

def train_satellite_cnn():
    """Train CNN model for satellite imagery classification."""
    print("🛰️ Starting Satellite CNN Training")
    print("=" * 50)
    
    # Load processed satellite data
    processed_dir = Path("data/processed/satellite")
    
    if not processed_dir.exists():
        print("❌ Processed satellite data not found. Run satellite_processor.py first.")
        return None
    
    # Load data
    X_train = np.load(processed_dir / "X_train.npy")
    X_val = np.load(processed_dir / "X_val.npy")
    X_test = np.load(processed_dir / "X_test.npy")
    y_train = np.load(processed_dir / "y_train.npy")
    y_val = np.load(processed_dir / "y_val.npy")
    y_test = np.load(processed_dir / "y_test.npy")
    
    # Load metadata
    with open(processed_dir / "metadata.json", 'r') as f:
        metadata = json.load(f)
    
    num_classes = metadata['num_classes']
    img_size = tuple(metadata['img_size'])
    
    print(f"📊 Dataset loaded:")
    print(f"   Train: {X_train.shape}")
    print(f"   Validation: {X_val.shape}")
    print(f"   Test: {X_test.shape}")
    print(f"   Classes: {num_classes}")
    print(f"   Image size: {img_size}")
    
    # Create data generators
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
    
    val_datagen = ImageDataGenerator()
    
    # Convert labels to categorical
    y_train_cat = to_categorical(y_train, num_classes)
    y_val_cat = to_categorical(y_val, num_classes)
    y_test_cat = to_categorical(y_test, num_classes)
    
    # Create generators
    train_generator = train_datagen.flow(
        X_train, y_train_cat,
        batch_size=32,
        shuffle=True
    )
    
    val_generator = val_datagen.flow(
        X_val, y_val_cat,
        batch_size=32,
        shuffle=False
    )
    
    # Train different model architectures
    model_types = ['resnet', 'efficientnet', 'custom']
    best_model = None
    best_accuracy = 0
    
    for model_type in model_types:
        print(f"\n🏗️ Training {model_type.upper()} model...")
        
        # Build and compile model
        cnn_model = DisasterCNNModel(num_classes, img_size, model_type)
        cnn_model.build_model()
        cnn_model.compile_model()
        
        # Train model
        model_save_path = f"models/dl/cnn_{model_type}_satellite.h5"
        history = cnn_model.train(
            train_generator, val_generator,
            epochs=30, batch_size=32,
            model_save_path=model_save_path
        )
        
        # Evaluate model
        results = cnn_model.evaluate(X_test, y_test_cat)
        
        # Save training history plot
        history_save_path = f"reports/figures/satellite/cnn_{model_type}_training_history.png"
        Path(history_save_path).parent.mkdir(parents=True, exist_ok=True)
        cnn_model.plot_training_history(history_save_path)
        
        # Track best model
        if results['accuracy'] > best_accuracy:
            best_accuracy = results['accuracy']
            best_model = cnn_model
            best_model_type = model_type
        
        print(f"✅ {model_type.upper()} model completed with accuracy: {results['accuracy']:.4f}")
    
    print(f"\n🎯 Best model: {best_model_type.upper()} with accuracy: {best_accuracy:.4f}")
    
    # Save best model info
    best_model_info = {
        'model_type': best_model_type,
        'accuracy': best_accuracy,
        'num_classes': num_classes,
        'img_size': img_size,
        'model_path': f"models/dl/cnn_{best_model_type}_satellite.h5"
    }
    
    with open("models/dl/best_satellite_model_info.json", 'w') as f:
        json.dump(best_model_info, f, indent=2)
    
    return best_model, best_model_info

def main():
    """Main function to train deep learning models."""
    print("🧠 Starting Deep Learning Training Pipeline")
    print("=" * 60)
    
    # Train satellite CNN models
    satellite_model, satellite_info = train_satellite_cnn()
    
    if satellite_model:
        print(f"\n🎯 Satellite CNN Training Complete!")
        print(f"   Best model: {satellite_info['model_type']}")
        print(f"   Accuracy: {satellite_info['accuracy']:.4f}")
        print(f"   Model saved: {satellite_info['model_path']}")
    
    print("\n🚀 Deep Learning Training Pipeline Complete!")

if __name__ == "__main__":
    main()
