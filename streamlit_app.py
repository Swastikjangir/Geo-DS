"""
Geo-DS: Smart Disaster Prediction System
Main Streamlit application for deployment on Streamlit Cloud.
"""

import streamlit as st
import sys
from pathlib import Path

# Add the dashboard directory to the path
sys.path.append(str(Path(__file__).parent / "dashboard"))

# Import and run the main dashboard
from app import main

if __name__ == "__main__":
    main()
