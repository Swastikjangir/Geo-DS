"""
Data preprocessing module for natural disaster prediction project.
Handles cleaning, normalization, and feature preparation.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
import logging
import re

logger = logging.getLogger(__name__)


class DisasterDataPreprocessor:
    """
    Data preprocessor for natural disaster prediction datasets.
    """
    
    def __init__(self):
        """Initialize the preprocessor."""
        self.scalers = {}
        self.encoders = {}
        self.imputers = {}
    
    def clean_weather_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess weather data.
        
        Args:
            df: Raw weather DataFrame
            
        Returns:
            Cleaned weather DataFrame
        """
        logger.info("Cleaning weather data...")
        
        # Create a copy to avoid modifying original
        weather_clean = df.copy()
        
        # Handle missing values
        numeric_cols = weather_clean.select_dtypes(include=[np.number]).columns
        categorical_cols = weather_clean.select_dtypes(include=['object']).columns
        
        # Impute numeric columns with median
        for col in numeric_cols:
            if weather_clean[col].isnull().sum() > 0:
                median_val = weather_clean[col].median()
                weather_clean[col].fillna(median_val, inplace=True)
        
        # Impute categorical columns with mode
        for col in categorical_cols:
            if weather_clean[col].isnull().sum() > 0:
                mode_val = weather_clean[col].mode()[0] if len(weather_clean[col].mode()) > 0 else 'Unknown'
                weather_clean[col].fillna(mode_val, inplace=True)
        
        # Remove duplicates
        weather_clean = weather_clean.drop_duplicates()
        
        # Handle outliers in numeric columns (using IQR method)
        for col in numeric_cols:
            if col not in ['year', 'month', 'day', 'hour']:  # Skip date components
                Q1 = weather_clean[col].quantile(0.25)
                Q3 = weather_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # Cap outliers instead of removing
                weather_clean[col] = weather_clean[col].clip(lower=lower_bound, upper=upper_bound)
        
        logger.info(f"Weather data cleaned: {weather_clean.shape}")
        return weather_clean
    
    def clean_disaster_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess disaster data.
        
        Args:
            df: Raw disaster DataFrame
            
        Returns:
            Cleaned disaster DataFrame
        """
        logger.info("Cleaning disaster data...")
        
        disaster_clean = df.copy()
        
        # Filter for natural disasters only
        if 'Disaster Group' in disaster_clean.columns:
            disaster_clean = disaster_clean[disaster_clean['Disaster Group'] == 'Natural']
        
        # Handle missing values in key columns
        key_cols = ['Disaster Type', 'Country', 'Region', 'Total Deaths', 'Total Affected']
        for col in key_cols:
            if col in disaster_clean.columns:
                if disaster_clean[col].dtype in ['int64', 'float64']:
                    disaster_clean[col].fillna(0, inplace=True)
                else:
                    disaster_clean[col].fillna('Unknown', inplace=True)
        
        # Convert damage columns to numeric
        damage_cols = ['Total Damage (\'000 US$)', 'Total Affected', 'Total Deaths']
        for col in damage_cols:
            if col in disaster_clean.columns:
                disaster_clean[col] = pd.to_numeric(disaster_clean[col], errors='coerce').fillna(0)
        
        # Remove rows with invalid dates
        if 'start_date' in disaster_clean.columns:
            disaster_clean = disaster_clean.dropna(subset=['start_date'])
        
        # Remove duplicates
        disaster_clean = disaster_clean.drop_duplicates()
        
        logger.info(f"Disaster data cleaned: {disaster_clean.shape}")
        return disaster_clean
    
    def clean_tweet_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess tweet data.
        
        Args:
            df: Raw tweet DataFrame
            
        Returns:
            Cleaned tweet DataFrame
        """
        logger.info("Cleaning tweet data...")
        
        tweet_clean = df.copy()
        
        # Remove rows with missing text
        tweet_clean = tweet_clean.dropna(subset=['text'])
        
        # Remove tweets that are too short or too long
        tweet_clean['text_length'] = tweet_clean['text'].str.len()
        tweet_clean = tweet_clean[
            (tweet_clean['text_length'] >= 10) & 
            (tweet_clean['text_length'] <= 500)
        ]
        
        # Clean text further
        tweet_clean['text_clean'] = tweet_clean['text_clean'].str.lower()
        tweet_clean['text_clean'] = tweet_clean['text_clean'].str.replace(r'[^\w\s]', '', regex=True)
        tweet_clean['text_clean'] = tweet_clean['text_clean'].str.replace(r'\s+', ' ', regex=True)
        tweet_clean['text_clean'] = tweet_clean['text_clean'].str.strip()
        
        # Remove empty tweets after cleaning
        tweet_clean = tweet_clean[tweet_clean['text_clean'].str.len() > 0]
        
        # Handle missing locations
        if 'location' in tweet_clean.columns:
            tweet_clean['location'].fillna('Unknown', inplace=True)
        
        # Remove duplicates
        tweet_clean = tweet_clean.drop_duplicates(subset=['text_clean'])
        
        logger.info(f"Tweet data cleaned: {tweet_clean.shape}")
        return tweet_clean
    
    def encode_categorical_features(self, df: pd.DataFrame, categorical_cols: List[str]) -> pd.DataFrame:
        """
        Encode categorical features using label encoding.
        
        Args:
            df: DataFrame with categorical columns
            categorical_cols: List of categorical column names
            
        Returns:
            DataFrame with encoded categorical features
        """
        df_encoded = df.copy()
        
        for col in categorical_cols:
            if col in df_encoded.columns:
                le = LabelEncoder()
                df_encoded[col + '_encoded'] = le.fit_transform(df_encoded[col].astype(str))
                self.encoders[col] = le
        
        return df_encoded
    
    def scale_numeric_features(self, df: pd.DataFrame, numeric_cols: List[str], 
                             scaler_type: str = 'standard') -> pd.DataFrame:
        """
        Scale numeric features.
        
        Args:
            df: DataFrame with numeric columns
            numeric_cols: List of numeric column names
            scaler_type: Type of scaler ('standard' or 'minmax')
            
        Returns:
            DataFrame with scaled numeric features
        """
        df_scaled = df.copy()
        
        if scaler_type == 'standard':
            scaler = StandardScaler()
        elif scaler_type == 'minmax':
            scaler = MinMaxScaler()
        else:
            raise ValueError("scaler_type must be 'standard' or 'minmax'")
        
        df_scaled[numeric_cols] = scaler.fit_transform(df_scaled[numeric_cols])
        self.scalers[f'{scaler_type}_scaler'] = scaler
        
        return df_scaled
    
    def create_time_features(self, df: pd.DataFrame, date_col: str) -> pd.DataFrame:
        """
        Create time-based features from date column.
        
        Args:
            df: DataFrame with date column
            date_col: Name of the date column
            
        Returns:
            DataFrame with additional time features
        """
        df_time = df.copy()
        
        if date_col in df_time.columns:
            df_time[date_col] = pd.to_datetime(df_time[date_col])
            
            # Extract time components
            df_time[f'{date_col}_year'] = df_time[date_col].dt.year
            df_time[f'{date_col}_month'] = df_time[date_col].dt.month
            df_time[f'{date_col}_day'] = df_time[date_col].dt.day
            df_time[f'{date_col}_dayofweek'] = df_time[date_col].dt.dayofweek
            df_time[f'{date_col}_quarter'] = df_time[date_col].dt.quarter
            df_time[f'{date_col}_is_weekend'] = df_time[date_col].dt.dayofweek.isin([5, 6]).astype(int)
            
            # Create season feature
            df_time[f'{date_col}_season'] = df_time[date_col].dt.month.map({
                12: 'Winter', 1: 'Winter', 2: 'Winter',
                3: 'Spring', 4: 'Spring', 5: 'Spring',
                6: 'Summer', 7: 'Summer', 8: 'Summer',
                9: 'Fall', 10: 'Fall', 11: 'Fall'
            })
        
        return df_time
    
    def create_lag_features(self, df: pd.DataFrame, numeric_cols: List[str], 
                          lag_periods: List[int] = [1, 7, 30]) -> pd.DataFrame:
        """
        Create lag features for time series data.
        
        Args:
            df: DataFrame with time series data
            numeric_cols: List of numeric columns to create lags for
            lag_periods: List of lag periods
            
        Returns:
            DataFrame with lag features
        """
        df_lag = df.copy()
        
        for col in numeric_cols:
            if col in df_lag.columns:
                for lag in lag_periods:
                    df_lag[f'{col}_lag_{lag}'] = df_lag[col].shift(lag)
                    df_lag[f'{col}_rolling_mean_{lag}'] = df_lag[col].rolling(window=lag).mean()
                    df_lag[f'{col}_rolling_std_{lag}'] = df_lag[col].rolling(window=lag).std()
        
        # Remove rows with NaN values from lag features
        df_lag = df_lag.dropna()
        
        return df_lag
    
    def prepare_features_for_ml(self, weather_df: pd.DataFrame, disaster_df: pd.DataFrame, 
                              tweet_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Prepare features for machine learning.
        
        Args:
            weather_df: Cleaned weather DataFrame
            disaster_df: Cleaned disaster DataFrame
            tweet_df: Cleaned tweet DataFrame
            
        Returns:
            Tuple of (X_features, y_target)
        """
        logger.info("Preparing features for machine learning...")
        
        # Weather features
        weather_features = weather_df.copy()
        
        # Create time features
        weather_features = self.create_time_features(weather_features, 'Formatted Date')
        
        # Select relevant numeric columns for lag features
        weather_numeric = ['Temperature (C)', 'Humidity', 'Wind Speed (km/h)', 'Pressure (millibars)']
        weather_features = self.create_lag_features(weather_features, weather_numeric)
        
        # Encode categorical weather features
        weather_categorical = ['Summary', 'Precip Type', 'Daily Summary']
        weather_features = self.encode_categorical_features(weather_features, weather_categorical)
        
        # Disaster features (aggregated by time and location)
        disaster_features = disaster_df.copy()
        disaster_features = self.create_time_features(disaster_features, 'start_date')
        
        # Encode disaster categorical features
        disaster_categorical = ['Disaster Type', 'Country', 'Region']
        disaster_features = self.encode_categorical_features(disaster_features, disaster_categorical)
        
        # Tweet features (aggregated by time)
        tweet_features = tweet_df.copy()
        
        # Create sentiment features (placeholder - will be enhanced with NLP)
        tweet_features['text_length'] = tweet_features['text_clean'].str.len()
        tweet_features['word_count'] = tweet_features['text_clean'].str.split().str.len()
        
        # Encode tweet categorical features
        tweet_categorical = ['keyword', 'location']
        tweet_features = self.encode_categorical_features(tweet_features, tweet_categorical)
        
        # Combine features (this is a simplified approach - you might want to join on time/location)
        # For now, we'll create separate feature sets
        
        # Weather features for ML
        weather_ml_cols = [col for col in weather_features.columns 
                          if any(x in col for x in ['Temperature', 'Humidity', 'Wind', 'Pressure', 
                                                   'encoded', 'lag', 'rolling', 'year', 'month', 'day'])]
        
        X_weather = weather_features[weather_ml_cols].fillna(0)
        
        # Create target variable (simplified - you'll need to define your target)
        # For now, creating a binary target based on extreme weather conditions
        X_weather['extreme_temp'] = (X_weather['Temperature (C)'] > 35) | (X_weather['Temperature (C)'] < -10)
        X_weather['extreme_humidity'] = X_weather['Humidity'] > 0.9
        X_weather['extreme_wind'] = X_weather['Wind Speed (km/h)'] > 50
        
        # Combined extreme weather target
        y_target = (X_weather['extreme_temp'] | X_weather['extreme_humidity'] | X_weather['extreme_wind']).astype(int)
        
        # Remove target columns from features
        X_features = X_weather.drop(['extreme_temp', 'extreme_humidity', 'extreme_wind'], axis=1)
        
        logger.info(f"Features prepared: X shape {X_features.shape}, y shape {y_target.shape}")
        
        return X_features, y_target
    
    def get_preprocessing_summary(self, original_df: pd.DataFrame, cleaned_df: pd.DataFrame, 
                                name: str) -> Dict:
        """
        Get preprocessing summary.
        
        Args:
            original_df: Original DataFrame
            cleaned_df: Cleaned DataFrame
            name: Dataset name
            
        Returns:
            Dictionary with preprocessing summary
        """
        summary = {
            'dataset': name,
            'original_shape': original_df.shape,
            'cleaned_shape': cleaned_df.shape,
            'rows_removed': original_df.shape[0] - cleaned_df.shape[0],
            'columns_removed': original_df.shape[1] - cleaned_df.shape[1],
            'missing_values_before': original_df.isnull().sum().sum(),
            'missing_values_after': cleaned_df.isnull().sum().sum(),
            'duplicates_removed': original_df.duplicated().sum() - cleaned_df.duplicated().sum()
        }
        
        return summary


# Convenience functions
def clean_weather_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean weather data."""
    preprocessor = DisasterDataPreprocessor()
    return preprocessor.clean_weather_data(df)


def clean_disaster_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean disaster data."""
    preprocessor = DisasterDataPreprocessor()
    return preprocessor.clean_disaster_data(df)


def clean_tweet_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean tweet data."""
    preprocessor = DisasterDataPreprocessor()
    return preprocessor.clean_tweet_data(df)


def prepare_features_for_ml(weather_df: pd.DataFrame, disaster_df: pd.DataFrame, 
                          tweet_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare features for machine learning."""
    preprocessor = DisasterDataPreprocessor()
    return preprocessor.prepare_features_for_ml(weather_df, disaster_df, tweet_df)





