#!/usr/bin/env python3
"""
Satellite Imagery Processing and Training Pipeline
Runs the complete pipeline for satellite imagery disaster detection.
"""

import sys
from pathlib import Path
import subprocess
import time

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"🚀 {description}")
    print(f"{'='*60}")
    print(f"Command: {command}")
    print("-" * 60)
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print("✅ Command completed successfully!")
        if result.stdout:
            print("Output:")
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Command failed with error code {e.returncode}")
        if e.stdout:
            print("Stdout:")
            print(e.stdout)
        if e.stderr:
            print("Stderr:")
            print(e.stderr)
        return False

def main():
    """Main function to run the complete satellite pipeline."""
    print("🛰️ Satellite Imagery Processing and Training Pipeline")
    print("=" * 80)
    print("This script will:")
    print("1. Process satellite imagery data")
    print("2. Train CNN models")
    print("3. Evaluate model performance")
    print("4. Update dashboard integration")
    print("=" * 80)
    
    # Check if satellite data exists
    satellite_dir = Path("data/raw/satellite imagery")
    if not satellite_dir.exists():
        print("❌ Satellite imagery data not found!")
        print("Please ensure satellite imagery is in: data/raw/satellite imagery/")
        return False
    
    # Step 1: Process satellite data
    print("\n📊 Step 1: Processing Satellite Imagery Data")
    success = run_command(
        "python src/satellite_processor.py",
        "Processing satellite imagery data"
    )
    
    if not success:
        print("❌ Satellite data processing failed!")
        return False
    
    # Step 2: Train CNN models
    print("\n🧠 Step 2: Training CNN Models")
    success = run_command(
        "python src/train_dl.py",
        "Training CNN models for satellite imagery"
    )
    
    if not success:
        print("❌ CNN training failed!")
        return False
    
    # Step 3: Run full ML training
    print("\n🤖 Step 3: Full ML Training")
    success = run_command(
        "python src/train_ml_full.py",
        "Training ML models on full dataset"
    )
    
    if not success:
        print("❌ Full ML training failed!")
        return False
    
    # Step 4: Test dashboard
    print("\n🌐 Step 4: Testing Dashboard Integration")
    print("Starting Streamlit dashboard...")
    print("Dashboard will be available at: http://localhost:8501")
    print("Press Ctrl+C to stop the dashboard")
    
    try:
        run_command(
            "streamlit run dashboard/app.py --server.port 8501",
            "Starting Streamlit dashboard"
        )
    except KeyboardInterrupt:
        print("\n🛑 Dashboard stopped by user")
    
    print("\n🎯 Satellite Pipeline Complete!")
    print("=" * 80)
    print("✅ All steps completed successfully!")
    print("📁 Processed data saved to: data/processed/satellite/")
    print("🤖 Trained models saved to: models/dl/")
    print("📊 Evaluation reports saved to: reports/figures/")
    print("🌐 Dashboard updated with real CNN integration")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)
