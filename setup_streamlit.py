#!/usr/bin/env python3
"""
Setup script for Streamlit Cloud deployment.
This script generates necessary data files and ensures the application is ready for deployment.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_sample_data():
    """Create sample data files for Streamlit deployment."""
    
    # Create processed directory
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # Create sample satellite metadata
    satellite_dir = processed_dir / "satellite"
    satellite_dir.mkdir(exist_ok=True)
    
    metadata = {
        "total_samples": 1000,
        "classes": ["water", "fire", "land", "human", "infrastructure", "non_damage"],
        "img_size": [224, 224, 3],
        "train_samples": 700,
        "val_samples": 150,
        "test_samples": 150
    }
    
    import json
    with open(satellite_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info("✅ Created sample satellite metadata")
    
    # Create sample target files
    sample_target = pd.DataFrame({
        'disaster_risk': np.random.choice([0, 1], size=1000, p=[0.7, 0.3])
    })
    sample_target.to_csv(processed_dir / "target_ml.csv", index=False)
    
    logger.info("✅ Created sample target data")

def check_models():
    """Check if essential model files exist."""
    
    essential_models = [
        "models/best_model_full.joblib",
        "models/feature_names_full.joblib", 
        "models/model_metadata_full.json",
        "models/dl/cnn_resnet_satellite.h5",
        "models/dl/best_satellite_model_info.json"
    ]
    
    missing_models = []
    for model_path in essential_models:
        if not Path(model_path).exists():
            missing_models.append(model_path)
    
    if missing_models:
        logger.warning(f"⚠️ Missing model files: {missing_models}")
        return False
    else:
        logger.info("✅ All essential models found")
        return True

def main():
    """Main setup function."""
    
    logger.info("🚀 Setting up Geo-DS for Streamlit deployment...")
    
    # Check models
    models_ok = check_models()
    
    # Create sample data
    create_sample_data()
    
    if models_ok:
        logger.info("✅ Setup complete! Ready for Streamlit deployment.")
    else:
        logger.warning("⚠️ Setup complete but some models are missing.")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
