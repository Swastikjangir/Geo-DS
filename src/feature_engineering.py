"""
Feature engineering module for natural disaster prediction project.
Handles advanced feature creation, text processing, and dimensionality reduction.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from textblob import TextBlob
import logging
import re

logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


class DisasterFeatureEngineer:
    """
    Feature engineer for natural disaster prediction datasets.
    """
    
    def __init__(self):
        """Initialize the feature engineer."""
        self.tfidf_vectorizer = None
        self.pca = None
        self.scaler = StandardScaler()
        self.stop_words = set(stopwords.words('english'))
        
        # Add disaster-related stop words
        disaster_stop_words = {'disaster', 'emergency', 'crisis', 'catastrophe', 'tragedy'}
        self.stop_words.update(disaster_stop_words)
    
    def create_weather_features(self, weather_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create advanced weather features.
        
        Args:
            weather_df: Weather DataFrame
            
        Returns:
            DataFrame with additional weather features
        """
        logger.info("Creating advanced weather features...")
        
        weather_features = weather_df.copy()
        
        # Time-based features
        weather_features['hour_sin'] = np.sin(2 * np.pi * weather_features['hour'] / 24)
        weather_features['hour_cos'] = np.cos(2 * np.pi * weather_features['hour'] / 24)
        weather_features['month_sin'] = np.sin(2 * np.pi * weather_features['month'] / 12)
        weather_features['month_cos'] = np.cos(2 * np.pi * weather_features['month'] / 12)
        weather_features['day_sin'] = np.sin(2 * np.pi * weather_features['day'] / 31)
        weather_features['day_cos'] = np.cos(2 * np.pi * weather_features['day'] / 31)
        
        # Weather interaction features
        weather_features['temp_humidity_interaction'] = weather_features['Temperature (C)'] * weather_features['Humidity']
        weather_features['temp_wind_interaction'] = weather_features['Temperature (C)'] * weather_features['Wind Speed (km/h)']
        weather_features['humidity_wind_interaction'] = weather_features['Humidity'] * weather_features['Wind Speed (km/h)']
        
        # Weather condition features
        weather_features['heat_index'] = self._calculate_heat_index(
            weather_features['Temperature (C)'], weather_features['Humidity']
        )
        weather_features['wind_chill'] = self._calculate_wind_chill(
            weather_features['Temperature (C)'], weather_features['Wind Speed (km/h)']
        )
        
        # Pressure-based features
        weather_features['pressure_change'] = weather_features['Pressure (millibars)'].diff()
        weather_features['pressure_ma_3h'] = weather_features['Pressure (millibars)'].rolling(window=3).mean()
        weather_features['pressure_ma_6h'] = weather_features['Pressure (millibars)'].rolling(window=6).mean()
        
        # Temperature-based features
        weather_features['temp_change'] = weather_features['Temperature (C)'].diff()
        weather_features['temp_ma_3h'] = weather_features['Temperature (C)'].rolling(window=3).mean()
        weather_features['temp_ma_6h'] = weather_features['Temperature (C)'].rolling(window=6).mean()
        
        # Humidity-based features
        weather_features['humidity_change'] = weather_features['Humidity'].diff()
        weather_features['humidity_ma_3h'] = weather_features['Humidity'].rolling(window=3).mean()
        weather_features['humidity_ma_6h'] = weather_features['Humidity'].rolling(window=6).mean()
        
        # Wind-based features
        weather_features['wind_change'] = weather_features['Wind Speed (km/h)'].diff()
        weather_features['wind_ma_3h'] = weather_features['Wind Speed (km/h)'].rolling(window=3).mean()
        weather_features['wind_ma_6h'] = weather_features['Wind Speed (km/h)'].rolling(window=6).mean()
        
        # Extreme weather indicators
        weather_features['extreme_temp'] = (weather_features['Temperature (C)'] > 35) | (weather_features['Temperature (C)'] < -10)
        weather_features['extreme_humidity'] = weather_features['Humidity'] > 0.9
        weather_features['extreme_wind'] = weather_features['Wind Speed (km/h)'] > 50
        weather_features['extreme_pressure'] = (weather_features['Pressure (millibars)'] < 1000) | (weather_features['Pressure (millibars)'] > 1030)
        
        # Combined extreme weather
        weather_features['any_extreme'] = (weather_features['extreme_temp'] | 
                                         weather_features['extreme_humidity'] | 
                                         weather_features['extreme_wind'] | 
                                         weather_features['extreme_pressure']).astype(int)
        
        # Weather stability features
        weather_features['temp_stability'] = weather_features['Temperature (C)'].rolling(window=6).std()
        weather_features['pressure_stability'] = weather_features['Pressure (millibars)'].rolling(window=6).std()
        weather_features['humidity_stability'] = weather_features['Humidity'].rolling(window=6).std()
        
        logger.info(f"Weather features created: {weather_features.shape}")
        return weather_features
    
    def _calculate_heat_index(self, temp: pd.Series, humidity: pd.Series) -> pd.Series:
        """Calculate heat index."""
        # Simplified heat index calculation
        heat_index = temp + 0.5 * humidity * temp
        return heat_index
    
    def _calculate_wind_chill(self, temp: pd.Series, wind_speed: pd.Series) -> pd.Series:
        """Calculate wind chill factor."""
        # Simplified wind chill calculation
        wind_chill = temp - 0.1 * wind_speed
        return wind_chill
    
    def create_tweet_features(self, tweets_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create advanced tweet features.
        
        Args:
            tweets_df: Tweet DataFrame
            
        Returns:
            DataFrame with additional tweet features
        """
        logger.info("Creating advanced tweet features...")
        
        tweet_features = tweets_df.copy()
        
        # Text-based features
        tweet_features['text_length'] = tweet_features['text'].str.len()
        tweet_features['word_count'] = tweet_features['text'].str.split().str.len()
        
        # Calculate average word length safely
        def safe_avg_word_length(text):
            if pd.isna(text):
                return 0
            words = str(text).split()
            if not words:
                return 0
            return np.mean([len(word) for word in words])
        
        tweet_features['avg_word_length'] = tweet_features['text'].apply(safe_avg_word_length)
        
        # Sentiment analysis
        tweet_features['sentiment_polarity'] = tweet_features['text'].apply(
            lambda x: TextBlob(str(x)).sentiment.polarity
        )
        tweet_features['sentiment_subjectivity'] = tweet_features['text'].apply(
            lambda x: TextBlob(str(x)).sentiment.subjectivity
        )
        
        # Text complexity features
        tweet_features['unique_words'] = tweet_features['text'].str.split().apply(
            lambda x: len(set(x)) if x else 0
        )
        tweet_features['lexical_diversity'] = tweet_features['unique_words'] / tweet_features['word_count'].replace(0, 1)
        
        # Disaster-related keywords
        disaster_keywords = [
            'flood', 'earthquake', 'hurricane', 'tornado', 'wildfire', 'tsunami',
            'volcano', 'landslide', 'avalanche', 'storm', 'disaster', 'emergency',
            'evacuation', 'damage', 'destruction', 'casualty', 'injury', 'death'
        ]
        
        for keyword in disaster_keywords:
            tweet_features[f'keyword_{keyword}'] = tweet_features['text'].str.contains(
                keyword, case=False, regex=False
            ).astype(int)
        
        # URL and mention features
        tweet_features['has_url'] = tweet_features['text'].str.contains(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+').astype(int)
        tweet_features['has_mention'] = tweet_features['text'].str.contains(r'@\w+').astype(int)
        tweet_features['has_hashtag'] = tweet_features['text'].str.contains(r'#\w+').astype(int)
        
        # Punctuation features
        tweet_features['exclamation_count'] = tweet_features['text'].str.count('!')
        tweet_features['question_count'] = tweet_features['text'].str.count('\\?')
        tweet_features['period_count'] = tweet_features['text'].str.count('\\.')
        
        # Case features
        tweet_features['uppercase_count'] = tweet_features['text'].str.count(r'[A-Z]')
        tweet_features['lowercase_count'] = tweet_features['text'].str.count(r'[a-z]')
        tweet_features['uppercase_ratio'] = tweet_features['uppercase_count'] / tweet_features['text_length'].replace(0, 1)
        
        logger.info(f"Tweet features created: {tweet_features.shape}")
        return tweet_features
    
    def create_tfidf_features(self, tweets_df: pd.DataFrame, max_features: int = 100) -> pd.DataFrame:
        """
        Create TF-IDF features from tweet text.
        
        Args:
            tweets_df: Tweet DataFrame
            max_features: Maximum number of features
            
        Returns:
            DataFrame with TF-IDF features
        """
        logger.info("Creating TF-IDF features...")
        
        # Clean text for TF-IDF
        cleaned_texts = tweets_df['text'].apply(self._clean_text_for_tfidf)
        
        # Create TF-IDF vectorizer
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        
        # Fit and transform
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(cleaned_texts)
        
        # Convert to DataFrame
        tfidf_features = pd.DataFrame(
            tfidf_matrix.toarray(),
            columns=[f'tfidf_{i}' for i in range(tfidf_matrix.shape[1])]
        )
        
        logger.info(f"TF-IDF features created: {tfidf_features.shape}")
        return tfidf_features
    
    def _clean_text_for_tfidf(self, text: str) -> str:
        """Clean text for TF-IDF processing."""
        if pd.isna(text):
            return ""
        
        # Convert to string and lowercase
        text = str(text).lower()
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove mentions and hashtags
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#\w+', '', text)
        
        # Remove special characters but keep spaces
        text = re.sub(r'[^\w\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def create_lag_features(self, df: pd.DataFrame, numeric_cols: List[str], 
                          lag_periods: List[int] = [1, 3, 6, 12, 24]) -> pd.DataFrame:
        """
        Create lag features for time series data.
        
        Args:
            df: DataFrame with time series data
            numeric_cols: List of numeric columns to create lags for
            lag_periods: List of lag periods
            
        Returns:
            DataFrame with lag features
        """
        logger.info("Creating lag features...")
        
        df_lag = df.copy()
        
        for col in numeric_cols:
            if col in df_lag.columns:
                for lag in lag_periods:
                    # Lag features
                    df_lag[f'{col}_lag_{lag}'] = df_lag[col].shift(lag)
                    
                    # Rolling statistics
                    df_lag[f'{col}_rolling_mean_{lag}'] = df_lag[col].rolling(window=lag).mean()
                    df_lag[f'{col}_rolling_std_{lag}'] = df_lag[col].rolling(window=lag).std()
                    df_lag[f'{col}_rolling_min_{lag}'] = df_lag[col].rolling(window=lag).min()
                    df_lag[f'{col}_rolling_max_{lag}'] = df_lag[col].rolling(window=lag).max()
                    
                    # Rolling differences
                    df_lag[f'{col}_rolling_diff_{lag}'] = df_lag[col].diff(lag)
        
        logger.info(f"Lag features created: {df_lag.shape}")
        return df_lag
    
    def apply_pca(self, df: pd.DataFrame, n_components: int = 50, 
                 exclude_cols: List[str] = None) -> pd.DataFrame:
        """
        Apply PCA for dimensionality reduction.
        
        Args:
            df: DataFrame to reduce
            n_components: Number of components
            exclude_cols: Columns to exclude from PCA
            
        Returns:
            DataFrame with PCA features
        """
        logger.info(f"Applying PCA with {n_components} components...")
        
        if exclude_cols is None:
            exclude_cols = []
        
        # Select numeric columns for PCA
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        pca_cols = [col for col in numeric_cols if col not in exclude_cols]
        
        if len(pca_cols) == 0:
            logger.warning("No numeric columns available for PCA")
            return df
        
        # Prepare data for PCA
        X_pca = df[pca_cols].fillna(0)
        
        # Scale the data
        X_scaled = self.scaler.fit_transform(X_pca)
        
        # Apply PCA
        self.pca = PCA(n_components=min(n_components, len(pca_cols)))
        X_pca_transformed = self.pca.fit_transform(X_scaled)
        
        # Create DataFrame with PCA features
        pca_features = pd.DataFrame(
            X_pca_transformed,
            columns=[f'pca_{i}' for i in range(X_pca_transformed.shape[1])],
            index=df.index
        )
        
        # Combine with original data
        result_df = pd.concat([df, pca_features], axis=1)
        
        logger.info(f"PCA applied. Explained variance ratio: {self.pca.explained_variance_ratio_.sum():.3f}")
        return result_df
    
    def create_final_features(self, weather_df: pd.DataFrame, tweets_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Create final feature set for machine learning.
        
        Args:
            weather_df: Weather DataFrame
            tweets_df: Tweet DataFrame
            
        Returns:
            Tuple of (X_features, y_target)
        """
        logger.info("Creating final feature set...")
        
        # Create weather features
        weather_features = self.create_weather_features(weather_df)
        
        # Create tweet features
        tweet_features = self.create_tweet_features(tweets_df)
        
        # Create TF-IDF features
        tfidf_features = self.create_tfidf_features(tweets_df)
        
        # Combine tweet features with TF-IDF
        tweet_features = pd.concat([tweet_features, tfidf_features], axis=1)
        
        # Create lag features for weather
        weather_numeric = ['Temperature (C)', 'Humidity', 'Wind Speed (km/h)', 'Pressure (millibars)']
        weather_features = self.create_lag_features(weather_features, weather_numeric)
        
        # Select features for ML
        weather_ml_cols = [col for col in weather_features.columns 
                          if any(x in col for x in ['Temperature', 'Humidity', 'Wind', 'Pressure', 
                                                   'lag', 'rolling', 'interaction', 'extreme', 'stability',
                                                   'sin', 'cos', 'heat_index', 'wind_chill'])]
        
        tweet_ml_cols = [col for col in tweet_features.columns 
                        if any(x in col for x in ['text_length', 'word_count', 'sentiment', 'lexical',
                                                 'keyword_', 'has_', 'count', 'ratio', 'tfidf_'])]
        
        # Combine features
        X_weather = weather_features[weather_ml_cols].fillna(0)
        X_tweets = tweet_features[tweet_ml_cols].fillna(0)
        
        # For now, we'll use weather features as primary and create a target
        # In a real scenario, you'd need to align weather and tweet data by time/location
        
        # Create target variable from weather data
        X_weather['extreme_temp'] = (X_weather['Temperature (C)'] > 35) | (X_weather['Temperature (C)'] < -10)
        X_weather['extreme_humidity'] = X_weather['Humidity'] > 0.9
        X_weather['extreme_wind'] = X_weather['Wind Speed (km/h)'] > 50
        
        y_target = (X_weather['extreme_temp'] | X_weather['extreme_humidity'] | X_weather['extreme_wind']).astype(int)
        
        # Remove target columns from features
        X_features = X_weather.drop(['extreme_temp', 'extreme_humidity', 'extreme_wind'], axis=1)
        
        logger.info(f"Final features created: X shape {X_features.shape}, y shape {y_target.shape}")
        
        return X_features, y_target
    
    def get_feature_importance_summary(self) -> Dict:
        """
        Get summary of feature engineering process.
        
        Returns:
            Dictionary with feature engineering summary
        """
        summary = {
            'tfidf_features': self.tfidf_vectorizer.get_feature_names_out().tolist() if self.tfidf_vectorizer else [],
            'pca_components': self.pca.n_components_ if self.pca else 0,
            'pca_explained_variance': self.pca.explained_variance_ratio_.sum() if self.pca else 0
        }
        
        return summary


# Convenience functions
def create_weather_features(weather_df: pd.DataFrame) -> pd.DataFrame:
    """Create weather features."""
    engineer = DisasterFeatureEngineer()
    return engineer.create_weather_features(weather_df)

def create_tweet_features(tweets_df: pd.DataFrame) -> pd.DataFrame:
    """Create tweet features."""
    engineer = DisasterFeatureEngineer()
    return engineer.create_tweet_features(tweets_df)

def create_final_features(weather_df: pd.DataFrame, tweets_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create final feature set."""
    engineer = DisasterFeatureEngineer()
    return engineer.create_final_features(weather_df, tweets_df)
