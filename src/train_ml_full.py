"""
Full Machine Learning Training Module
Trains ML models on the complete dataset with comprehensive feature engineering and evaluation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.pipeline import Pipeline

import xgboost as xgb
from xgboost import XGBClassifier

class FullMLTrainer:
    """
    Comprehensive ML trainer for disaster prediction using full dataset.
    """
    
    def __init__(self, data_dir: str = "data/processed", models_dir: str = "models"):
        """
        Initialize the full ML trainer.
        
        Args:
            data_dir: Directory containing processed data
            models_dir: Directory to save trained models
        """
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_selector = None
        self.best_model = None
        self.best_model_name = None
        self.feature_names = None
        
    def load_full_dataset(self):
        """Load the complete processed dataset."""
        print("📊 Loading full dataset...")
        
        # Load engineered features
        features_path = self.data_dir / "features_engineered.csv"
        target_path = self.data_dir / "target_engineered.csv"
        
        if not features_path.exists() or not target_path.exists():
            print("❌ Engineered features not found. Running feature engineering...")
            self.run_feature_engineering()
        
        # Load data
        X = pd.read_csv(features_path)
        y = pd.read_csv(target_path)
        
        print(f"✅ Dataset loaded:")
        print(f"   Features: {X.shape}")
        print(f"   Target: {y.shape}")
        print(f"   Memory usage: {X.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        return X, y
    
    def run_feature_engineering(self):
        """Run comprehensive feature engineering on full dataset."""
        print("🔧 Running comprehensive feature engineering...")
        
        # Import feature engineering modules
        from src.data_loader import DisasterDataLoader
        from src.preprocessing import DisasterDataPreprocessor
        from src.feature_engineering import DisasterFeatureEngineer
        
        # Load raw data
        loader = DisasterDataLoader()
        weather_df, disaster_df, tweets_df = loader.load_all_data()
        
        # Preprocess data
        preprocessor = DisasterDataPreprocessor()
        weather_cleaned = preprocessor.clean_weather_data(weather_df)
        disaster_cleaned = preprocessor.clean_disaster_data(disaster_df)
        tweets_cleaned = preprocessor.clean_tweet_data(tweets_df)
        
        # Engineer features
        engineer = DisasterFeatureEngineer()
        features_df = engineer.create_all_features(weather_cleaned, disaster_cleaned, tweets_cleaned)
        
        # Create target variable
        target_df = engineer.create_target_variable(weather_cleaned, disaster_cleaned)
        
        # Save engineered data
        features_df.to_csv(self.data_dir / "features_engineered.csv", index=False)
        target_df.to_csv(self.data_dir / "target_engineered.csv", index=False)
        
        print("✅ Feature engineering completed!")
        return features_df, target_df
    
    def preprocess_features(self, X, y):
        """Preprocess features for ML training."""
        print("🔄 Preprocessing features...")
        
        # Handle missing values
        X = X.fillna(X.median())
        
        # Remove constant features
        constant_features = X.columns[X.nunique() == 1]
        if len(constant_features) > 0:
            print(f"   Removing {len(constant_features)} constant features")
            X = X.drop(columns=constant_features)
        
        # Remove highly correlated features
        correlation_matrix = X.corr().abs()
        upper_triangle = correlation_matrix.where(
            np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
        )
        high_corr_features = [column for column in upper_triangle.columns 
                            if any(upper_triangle[column] > 0.95)]
        
        if len(high_corr_features) > 0:
            print(f"   Removing {len(high_corr_features)} highly correlated features")
            X = X.drop(columns=high_corr_features)
        
        # Feature selection
        print("   Performing feature selection...")
        selector = SelectKBest(score_func=f_classif, k=min(100, X.shape[1]))
        X_selected = selector.fit_transform(X, y)
        selected_features = X.columns[selector.get_support()].tolist()
        
        self.feature_selector = selector
        self.feature_names = selected_features
        
        print(f"   Selected {len(selected_features)} features out of {X.shape[1]}")
        
        return X_selected, selected_features
    
    def train_models(self, X, y, test_size: float = 0.2):
        """Train multiple ML models and select the best one."""
        print("🚀 Training ML models...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define models
        models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=200, max_depth=15, random_state=42, n_jobs=-1
            ),
            'XGBoost': XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42
            ),
            'Logistic Regression': LogisticRegression(
                max_iter=1000, random_state=42, n_jobs=-1
            ),
            'SVM': SVC(probability=True, random_state=42)
        }
        
        # Train and evaluate models
        results = {}
        best_score = 0
        
        for name, model in models.items():
            print(f"   Training {name}...")
            
            # Train model
            model.fit(X_train_scaled, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test_scaled)
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'roc_auc': roc_auc,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
            print(f"     Accuracy: {accuracy:.4f}, F1: {f1:.4f}, ROC-AUC: {roc_auc:.4f}")
            
            # Track best model
            if f1 > best_score:
                best_score = f1
                self.best_model = model
                self.best_model_name = name
        
        print(f"\n🎯 Best model: {self.best_model_name} (F1: {best_score:.4f})")
        
        return results, X_test_scaled, y_test
    
    def hyperparameter_tuning(self, X, y):
        """Perform hyperparameter tuning on the best model."""
        print("🔧 Performing hyperparameter tuning...")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define parameter grids based on best model
        if self.best_model_name == 'Random Forest':
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 15, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            base_model = RandomForestClassifier(random_state=42, n_jobs=-1)
            
        elif self.best_model_name == 'XGBoost':
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [4, 6, 8],
                'learning_rate': [0.05, 0.1, 0.15],
                'subsample': [0.8, 0.9, 1.0]
            }
            base_model = XGBClassifier(random_state=42)
            
        elif self.best_model_name == 'Gradient Boosting':
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [4, 6, 8],
                'learning_rate': [0.05, 0.1, 0.15],
                'subsample': [0.8, 0.9, 1.0]
            }
            base_model = GradientBoostingClassifier(random_state=42)
            
        else:
            print("   Skipping hyperparameter tuning for this model type")
            return self.best_model
        
        # Perform grid search
        grid_search = GridSearchCV(
            base_model, param_grid, cv=5, scoring='f1', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train_scaled, y_train)
        
        print(f"   Best parameters: {grid_search.best_params_}")
        print(f"   Best CV score: {grid_search.best_score_:.4f}")
        
        # Update best model
        self.best_model = grid_search.best_estimator_
        
        return self.best_model
    
    def evaluate_best_model(self, X_test, y_test):
        """Comprehensive evaluation of the best model."""
        print("🔍 Evaluating best model...")
        
        # Make predictions
        X_test_scaled = self.scaler.transform(X_test)
        y_pred = self.best_model.predict(X_test_scaled)
        y_pred_proba = self.best_model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        # Print results
        print(f"📊 Final Model Performance:")
        print(f"   Accuracy: {accuracy:.4f}")
        print(f"   Precision: {precision:.4f}")
        print(f"   Recall: {recall:.4f}")
        print(f"   F1 Score: {f1:.4f}")
        print(f"   ROC-AUC: {roc_auc:.4f}")
        
        # Classification report
        print("\n📋 Classification Report:")
        print(classification_report(y_test, y_pred))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print("\n📊 Confusion Matrix:")
        print(cm)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'confusion_matrix': cm
        }
    
    def save_models(self):
        """Save trained models and metadata."""
        print("💾 Saving models...")
        
        # Save best model
        model_path = self.models_dir / "best_model_full.joblib"
        joblib.dump(self.best_model, model_path)
        
        # Save scaler
        scaler_path = self.models_dir / "scaler_full.joblib"
        joblib.dump(self.scaler, scaler_path)
        
        # Save feature selector
        if self.feature_selector is not None:
            selector_path = self.models_dir / "feature_selector_full.joblib"
            joblib.dump(self.feature_selector, selector_path)
        
        # Save feature names
        if self.feature_names is not None:
            feature_names_path = self.models_dir / "feature_names_full.joblib"
            joblib.dump(self.feature_names, feature_names_path)
        
        # Save metadata
        metadata = {
            'best_model_name': self.best_model_name,
            'feature_count': len(self.feature_names) if self.feature_names else 0,
            'model_type': type(self.best_model).__name__,
            'training_date': pd.Timestamp.now().isoformat()
        }
        
        metadata_path = self.models_dir / "model_metadata_full.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✅ Models saved to {self.models_dir}")
    
    def create_evaluation_plots(self, results, X_test, y_test):
        """Create comprehensive evaluation plots."""
        print("📊 Creating evaluation plots...")
        
        # Create plots directory
        plots_dir = Path("reports/figures/ml_full")
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Model comparison
        model_names = list(results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics):
            values = [results[name][metric] for name in model_names]
            axes[i].bar(model_names, values)
            axes[i].set_title(f'{metric.replace("_", " ").title()}')
            axes[i].set_ylabel(metric.replace("_", " ").title())
            axes[i].tick_params(axis='x', rotation=45)
        
        # Remove extra subplot
        axes[-1].remove()
        
        plt.tight_layout()
        plt.savefig(plots_dir / "model_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Best model detailed analysis
        best_results = results[self.best_model_name]
        
        # ROC Curve
        plt.figure(figsize=(10, 8))
        fpr, tpr, _ = roc_curve(y_test, best_results['y_pred_proba'])
        plt.plot(fpr, tpr, label=f'{self.best_model_name} (AUC = {best_results["roc_auc"]:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Best Model')
        plt.legend()
        plt.grid(True)
        plt.savefig(plots_dir / "roc_curve.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Precision-Recall Curve
        plt.figure(figsize=(10, 8))
        precision, recall, _ = precision_recall_curve(y_test, best_results['y_pred_proba'])
        plt.plot(recall, precision, label=f'{self.best_model_name}')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve - Best Model')
        plt.legend()
        plt.grid(True)
        plt.savefig(plots_dir / "precision_recall_curve.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Feature importance (if available)
        if hasattr(self.best_model, 'feature_importances_'):
            plt.figure(figsize=(12, 8))
            importances = self.best_model.feature_importances_
            feature_importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            plt.barh(range(len(feature_importance_df)), feature_importance_df['importance'])
            plt.yticks(range(len(feature_importance_df)), feature_importance_df['feature'])
            plt.xlabel('Feature Importance')
            plt.title('Feature Importance - Best Model')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig(plots_dir / "feature_importance.png", dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"✅ Evaluation plots saved to {plots_dir}")

def main():
    """Main function to run full ML training pipeline."""
    print("🚀 Starting Full ML Training Pipeline")
    print("=" * 60)
    
    # Initialize trainer
    trainer = FullMLTrainer()
    
    # Load full dataset
    X, y = trainer.load_full_dataset()
    
    # Preprocess features
    X_processed, feature_names = trainer.preprocess_features(X, y)
    
    # Train models
    results, X_test, y_test = trainer.train_models(X_processed, y)
    
    # Hyperparameter tuning
    best_model = trainer.hyperparameter_tuning(X_processed, y)
    
    # Evaluate best model
    final_results = trainer.evaluate_best_model(X_test, y_test)
    
    # Create evaluation plots
    trainer.create_evaluation_plots(results, X_test, y_test)
    
    # Save models
    trainer.save_models()
    
    print("\n🎯 Full ML Training Complete!")
    print(f"   Best model: {trainer.best_model_name}")
    print(f"   Final F1 Score: {final_results['f1_score']:.4f}")
    print(f"   Final ROC-AUC: {final_results['roc_auc']:.4f}")
    print(f"   Features used: {len(feature_names)}")
    print(f"   Models saved to: {trainer.models_dir}")

if __name__ == "__main__":
    main()
