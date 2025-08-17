"""
Data loader module for natural disaster prediction project.
Handles loading of weather, disaster, and social media datasets.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DisasterDataLoader:
    """
    Data loader class for natural disaster prediction datasets.
    """
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize the data loader.
        
        Args:
            data_dir: Path to data directory
        """
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        
        # Create processed directory if it doesn't exist
        self.processed_dir.mkdir(exist_ok=True)
    
    def load_weather_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load weather history dataset.
        
        Args:
            file_path: Path to weather data file
            
        Returns:
            Weather DataFrame
        """
        if file_path is None:
            file_path = self.raw_dir / "weatherHistory.csv" / "weatherHistory.csv"
        
        logger.info(f"Loading weather data from {file_path}")
        
        try:
            # Load weather data
            weather_df = pd.read_csv(file_path)
            
            # Convert date column with timezone handling
            weather_df['Formatted Date'] = pd.to_datetime(weather_df['Formatted Date'], utc=True)
            
            # Extract date components
            weather_df['year'] = weather_df['Formatted Date'].dt.year
            weather_df['month'] = weather_df['Formatted Date'].dt.month
            weather_df['day'] = weather_df['Formatted Date'].dt.day
            weather_df['hour'] = weather_df['Formatted Date'].dt.hour
            
            logger.info(f"Weather data loaded: {weather_df.shape}")
            return weather_df
            
        except Exception as e:
            logger.error(f"Error loading weather data: {e}")
            raise
    
    def load_disaster_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load EM-DAT disaster dataset.
        
        Args:
            file_path: Path to disaster data file
            
        Returns:
            Disaster DataFrame
        """
        if file_path is None:
            file_path = self.raw_dir / "public_emdat_project.csv" / "public_emdat_project.csv"
        
        logger.info(f"Loading disaster data from {file_path}")
        
        try:
            # Load disaster data with encoding handling
            try:
                disaster_df = pd.read_csv(file_path)
            except UnicodeDecodeError:
                # Try different encodings
                try:
                    disaster_df = pd.read_csv(file_path, encoding='latin-1')
                except:
                    disaster_df = pd.read_csv(file_path, encoding='cp1252')
            
            # Convert date columns to numeric
            date_columns = ['Start Year', 'Start Month', 'Start Day', 'End Year', 'End Month', 'End Day']
            for col in date_columns:
                if col in disaster_df.columns:
                    disaster_df[col] = pd.to_numeric(disaster_df[col], errors='coerce')
            
            # Create start and end dates (simplified approach)
            disaster_df['start_date'] = pd.to_datetime(
                disaster_df['Start Year'].astype(str) + '-' + 
                disaster_df['Start Month'].astype(str) + '-01', 
                errors='coerce'
            )
            disaster_df['end_date'] = pd.to_datetime(
                disaster_df['End Year'].astype(str) + '-' + 
                disaster_df['End Month'].astype(str) + '-01', 
                errors='coerce'
            )
            
            logger.info(f"Disaster data loaded: {disaster_df.shape}")
            return disaster_df
            
        except Exception as e:
            logger.error(f"Error loading disaster data: {e}")
            raise
    
    def load_tweet_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load disaster tweet dataset.
        
        Args:
            file_path: Path to tweet data file
            
        Returns:
            Tweet DataFrame
        """
        if file_path is None:
            file_path = self.raw_dir / "tweets.csv" / "tweets.csv"
        
        logger.info(f"Loading tweet data from {file_path}")
        
        try:
            # Load tweet data - assuming format: id,keyword,location,text,target
            tweet_df = pd.read_csv(file_path, header=None, 
                                 names=['id', 'keyword', 'location', 'text', 'target'])
            
            # Clean text data
            tweet_df['text'] = tweet_df['text'].astype(str)
            tweet_df['text_clean'] = tweet_df['text'].str.replace(r'http\S+|www\S+|https\S+', '', regex=True)
            tweet_df['text_clean'] = tweet_df['text_clean'].str.replace(r'@\w+|#\w+', '', regex=True)
            
            logger.info(f"Tweet data loaded: {tweet_df.shape}")
            return tweet_df
            
        except Exception as e:
            logger.error(f"Error loading tweet data: {e}")
            raise
    
    def load_all_datasets(self) -> Dict[str, pd.DataFrame]:
        """
        Load all datasets.
        
        Returns:
            Dictionary containing all datasets
        """
        datasets = {}
        
        try:
            datasets['weather'] = self.load_weather_data()
            datasets['disaster'] = self.load_disaster_data()
            datasets['tweets'] = self.load_tweet_data()
            
            logger.info("All datasets loaded successfully")
            return datasets
            
        except Exception as e:
            logger.error(f"Error loading datasets: {e}")
            raise
    
    def save_processed_data(self, data: pd.DataFrame, filename: str) -> None:
        """
        Save processed data to processed directory.
        
        Args:
            data: DataFrame to save
            filename: Name of the file
        """
        file_path = self.processed_dir / filename
        data.to_csv(file_path, index=False)
        logger.info(f"Processed data saved to {file_path}")
    
    def get_dataset_info(self, df: pd.DataFrame, name: str) -> Dict:
        """
        Get basic information about a dataset.
        
        Args:
            df: DataFrame to analyze
            name: Name of the dataset
            
        Returns:
            Dictionary with dataset information
        """
        info = {
            'name': name,
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 / 1024
        }
        
        return info
    
    def print_dataset_summary(self, datasets: Dict[str, pd.DataFrame]) -> None:
        """
        Print summary of all datasets.
        
        Args:
            datasets: Dictionary of datasets
        """
        print("\n" + "="*60)
        print("DATASET SUMMARY")
        print("="*60)
        
        for name, df in datasets.items():
            info = self.get_dataset_info(df, name)
            print(f"\n{name.upper()} DATASET:")
            print(f"  Shape: {info['shape']}")
            print(f"  Memory Usage: {info['memory_usage_mb']:.2f} MB")
            print(f"  Columns: {len(info['columns'])}")
            print(f"  Missing Values: {sum(info['missing_values'].values())}")
            
            # Show sample data
            print(f"  Sample Data:")
            print(df.head(3).to_string())
            print("-" * 40)


if __name__ == "__main__":
    # Test the data loader
    loader = DisasterDataLoader()
    datasets = loader.load_all_datasets()
    loader.print_dataset_summary(datasets)
