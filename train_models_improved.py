#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI Student Digital Twin - Improved Model Training Script
Enhanced training with better feature engineering, hyperparameter tuning, and ensemble methods
"""

import os
import sys
import json
import warnings
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import (
    RandomForestRegressor, 
    GradientBoostingRegressor, 
    VotingRegressor,
    StackingRegressor
)
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
import xgboost as xgb
from xgboost import XGBRegressor
import lightgbm as lgb
import joblib

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

from backend.ai_engine.preprocessor import DataPreprocessor

# Configuration
MODEL_DIR = 'models_saved'
DATA_PATH = 'dataset/Math-Students.csv'

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def print_header(text):
    """Print a formatted header"""
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80)

def print_section(text):
    """Print a section header"""
    print(f"\n{'-'*40}")
    print(f"  {text}")
    print(f"{'-'*40}")

class ImprovedModelTrainer:
    """Enhanced model trainer with better hyperparameters and ensemble methods."""
    
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.models = {}
        self.metrics = {}
        
    def train_all(self, X: pd.DataFrame, y: pd.Series):
        """Train all models with optimized hyperparameters."""
        print("  Training Ridge Regression...")
        self._train_ridge(X, y)
        
        print("  Training Random Forest with tuned hyperparameters...")
        self._train_random_forest(X, y)
        
        print("  Training XGBoost with optimized parameters...")
        self._train_xgboost(X, y)
        
        print("  Training LightGBM...")
        self._train_lightgbm(X, y)
        
        print("  Training Gradient Boosting...")
        self._train_gradient_boosting(X, y)
        
        print("  Training MLP Neural Network...")
        self._train_mlp(X, y)
        
        print("  Training Stacking Ensemble...")
        self._train_stacking_ensemble(X, y)
        
        print("  Training Weighted Voting Ensemble...")
        self._train_voting_ensemble(X, y)
        
        self._save_all()
        return self.metrics
    
    def _train_ridge(self, X, y):
        """Ridge Regression with multiple alpha values."""
        best_model = None
        best_score = float('inf')
        
        for alpha in [0.1, 0.5, 1.0, 2.0, 5.0]:
            model = Ridge(alpha=alpha, random_state=42)
            scores = cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error")
            mean_score = -scores.mean()
            
            if mean_score < best_score:
                best_score = mean_score
                best_model = Ridge(alpha=alpha, random_state=42)
        
        best_model.fit(X, y)
        self.models["ridge"] = best_model
        self.metrics["ridge"] = {
            "mae_cv_mean": round(best_score, 4),
            "mae_cv_std": round(scores.std(), 4),
        }
    
    def _train_random_forest(self, X, y):
        """Random Forest with optimized hyperparameters."""
        model = RandomForestRegressor(
            n_estimators=500,
            max_depth=15,
            min_samples_split=3,
            min_samples_leaf=1,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1,
            bootstrap=True,
            oob_score=True
        )
        model.fit(X, y)
        scores = cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error")
        self.models["random_forest"] = model
        self.metrics["random_forest"] = {
            "mae_cv_mean": round(-scores.mean(), 4),
            "mae_cv_std": round(scores.std(), 4),
        }
    
    def _train_xgboost(self, X, y):
        """XGBoost with optimized parameters."""
        model = XGBRegressor(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            colsample_bylevel=0.8,
            reg_alpha=0.05,
            reg_lambda=1.0,
            gamma=0.1,
            random_state=42,
            verbosity=0,
            n_jobs=-1,
            tree_method='hist'
        )
        model.fit(X, y)
        scores = cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error")
        self.models["xgboost"] = model
        self.metrics["xgboost"] = {
            "mae_cv_mean": round(-scores.mean(), 4),
            "mae_cv_std": round(scores.std(), 4),
        }
    
    def _train_lightgbm(self, X, y):
        """LightGBM model."""
        model = lgb.LGBMRegressor(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbosity=-1,
            n_jobs=-1
        )
        model.fit(X, y)
        scores = cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error")
        self.models["lightgbm"] = model
        self.metrics["lightgbm"] = {
            "mae_cv_mean": round(-scores.mean(), 4),
            "mae_cv_std": round(scores.std(), 4),
        }
    
    def _train_gradient_boosting(self, X, y):
        """Gradient Boosting Regressor."""
        model = GradientBoostingRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_split=3,
            min_samples_leaf=2,
            random_state=42
        )
        model.fit(X, y)
        scores = cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error")
        self.models["gradient_boosting"] = model
        self.metrics["gradient_boosting"] = {
            "mae_cv_mean": round(-scores.mean(), 4),
            "mae_cv_std": round(scores.std(), 4),
        }
    
    def _train_mlp(self, X, y):
        """MLP Neural Network."""
        model = MLPRegressor(
            hidden_layer_sizes=(100, 50, 25),
            activation='relu',
            solver='adam',
            alpha=0.001,
            batch_size=32,
            learning_rate='adaptive',
            learning_rate_init=0.001,
            max_iter=1000,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.15
        )
        model.fit(X, y)
        scores = cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error")
        self.models["mlp"] = model
        self.metrics["mlp"] = {
            "mae_cv_mean": round(-scores.mean(), 4),
            "mae_cv_std": round(scores.std(), 4),
        }
    
    def _train_stacking_ensemble(self, X, y):
        """Stacking ensemble with multiple base models."""
        # Create fresh models for stacking
        base_models = [
            ('rf', RandomForestRegressor(
                n_estimators=300, max_depth=12, 
                min_samples_split=3, random_state=42, n_jobs=-1
            )),
            ('xgb', XGBRegressor(
                n_estimators=300, max_depth=5, 
                learning_rate=0.03, random_state=42, verbosity=0, n_jobs=-1
            )),
            ('lgb', lgb.LGBMRegressor(
                n_estimators=300, max_depth=6, 
                learning_rate=0.03, random_state=42, verbosity=-1, n_jobs=-1
            )),
            ('gb', GradientBoostingRegressor(
                n_estimators=200, max_depth=5, 
                learning_rate=0.05, random_state=42
            ))
        ]
        
        final_estimator = Ridge(alpha=1.0)
        
        stacking = StackingRegressor(
            estimators=base_models,
            final_estimator=final_estimator,
            cv=5,
            passthrough=True
        )
        stacking.fit(X, y)
        scores = cross_val_score(stacking, X, y, cv=5, scoring="neg_mean_absolute_error")
        self.models["stacking"] = stacking
        self.metrics["stacking"] = {
            "mae_cv_mean": round(-scores.mean(), 4),
            "mae_cv_std": round(scores.std(), 4),
        }
    
    def _train_voting_ensemble(self, X, y):
        """Weighted voting ensemble of best models."""
        # Use the best performing individual models
        estimators = [
            ("rf", self.models["random_forest"]),
            ("xgb", self.models["xgboost"]),
            ("lgb", self.models["lightgbm"]),
            ("gb", self.models["gradient_boosting"])
        ]
        
        # Weights based on inverse of MAE (better models get higher weight)
        # Map estimator names to metrics names
        name_to_metric = {
            "rf": "random_forest",
            "xgb": "xgboost",
            "lgb": "lightgbm",
            "gb": "gradient_boosting"
        }
        weights = []
        for name, _ in estimators:
            metric_name = name_to_metric[name]
            mae = self.metrics[metric_name]["mae_cv_mean"]
            weights.append(1.0 / mae)
        
        # Normalize weights
        total = sum(weights)
        weights = [w / total for w in weights]
        
        ensemble = VotingRegressor(estimators=estimators, weights=weights)
        ensemble.fit(X, y)
        scores = cross_val_score(ensemble, X, y, cv=5, scoring="neg_mean_absolute_error")
        self.models["ensemble"] = ensemble
        self.metrics["ensemble"] = {
            "mae_cv_mean": round(-scores.mean(), 4),
            "mae_cv_std": round(scores.std(), 4),
        }
    
    def _save_all(self):
        """Save all models and metrics."""
        for name, model in self.models.items():
            path = os.path.join(self.model_dir, f"{name}_model.pkl")
            joblib.dump(model, path)
        metrics_path = os.path.join(self.model_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(self.metrics, f, indent=2)
    
    def load_models(self):
        """Load previously trained models."""
        for name in ["ridge", "random_forest", "xgboost", "lightgbm", 
                     "gradient_boosting", "mlp", "stacking", "ensemble"]:
            path = os.path.join(self.model_dir, f"{name}_model.pkl")
            if os.path.exists(path):
                self.models[name] = joblib.load(path)
        metrics_path = os.path.join(self.model_dir, "metrics.json")
        if os.path.exists(metrics_path):
            with open(metrics_path) as f:
                self.metrics = json.load(f)


def display_dataset_info(df):
    """Display comprehensive dataset information"""
    print_header("DATASET INFORMATION")
    
    print(f"\nDataset Path: {DATA_PATH}")
    print(f"Total Samples: {len(df):,}")
    print(f"Total Features: {len(df.columns)}")
    print(f"Dataset Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    
    print_section("Dataset Columns")
    print(f"\n{df.dtypes.to_string()}")
    
    print_section("First 5 Rows (Sample Data)")
    print(f"\n{df.head().to_string()}")
    
    print_section("Dataset Statistics")
    print(f"\n{df.describe().to_string()}")
    
    print_section("Missing Values")
    missing = df.isnull().sum()
    missing_percent = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing Values': missing,
        'Percentage': missing_percent
    })
    print(f"\n{missing_df[missing > 0].to_string() if missing.any() else 'No missing values found!'}")
    
    print_section("Target Variable Distribution (G3)")
    print(f"\nMean: {df['G3'].mean():.2f}")
    print(f"Median: {df['G3'].median():.2f}")
    print(f"Std Dev: {df['G3'].std():.2f}")
    print(f"Min: {df['G3'].min()}")
    print(f"Max: {df['G3'].max()}")
    
    # Risk categories based on G3
    high_risk = len(df[df['G3'] < 10])
    medium_risk = len(df[(df['G3'] >= 10) & (df['G3'] < 15)])
    low_risk = len(df[df['G3'] >= 15])
    
    print_section("Risk Category Distribution")
    print(f"\nHigh Risk (G3 < 10): {high_risk} students ({high_risk/len(df)*100:.1f}%)")
    print(f"Medium Risk (10 <= G3 < 15): {medium_risk} students ({medium_risk/len(df)*100:.1f}%)")
    print(f"Low Risk (G3 >= 15): {low_risk} students ({low_risk/len(df)*100:.1f}%)")


def display_model_metrics(metrics):
    """Display comparison table of all models."""
    print_header("MODEL COMPARISON (Cross-Validation MAE)")
    
    print(f"\n{'='*70}")
    print(f"{'Model':<25} {'Mean CV MAE':<15} {'CV Std Dev':<15} {'Status':<15}")
    print(f"{'='*70}")
    
    # Find best model (lowest MAE is better)
    best_model = min(metrics.items(), key=lambda x: x[1]['mae_cv_mean'])
    
    for name, m_metrics in sorted(metrics.items(), key=lambda x: x[1]['mae_cv_mean']):
        status = " *BEST*" if name == best_model[0] else ""
        print(f"{name:<25} {m_metrics['mae_cv_mean']:<15.4f} {m_metrics['mae_cv_std']:<15.4f} {status:<15}")
    
    print(f"{'='*70}")
    print(f"\n* Best Model: {best_model[0]} (MAE = {best_model[1]['mae_cv_mean']:.4f})")
    
    # Calculate accuracy percentage (approximate)
    # Assuming grade range is 0-20, MAE of 1.0 means roughly 95% accuracy
    max_grade = 20
    accuracy = (1 - best_model[1]['mae_cv_mean'] / max_grade) * 100
    print(f"\nEstimated Accuracy: {accuracy:.1f}%")
    
    # Compare with previous baseline if exists
    old_mae = 1.079  # Previous best (Random Forest)
    improvement = ((old_mae - best_model[1]['mae_cv_mean']) / old_mae) * 100
    if improvement > 0:
        print(f"📈 Improvement over baseline: +{improvement:.1f}%")
    else:
        print(f"📉 Change from baseline: {improvement:.1f}%")


def main():
    """Main training pipeline"""
    print_header("AI STUDENT DIGITAL TWIN - IMPROVED MODEL TRAINING")
    print(f"  Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("  Features: Enhanced feature engineering, hyperparameter optimization,")
    print("           multiple ensemble methods (Stacking + Voting), LightGBM, MLP")
    
    # Step 1: Load and display dataset
    print_section("STEP 1: Loading Dataset")
    try:
        # Auto-detect separator
        with open(DATA_PATH, 'r') as f:
            first_line = f.readline()
        sep = ';' if ';' in first_line else ','
        
        df = pd.read_csv(DATA_PATH, sep=sep)
        print(f"  Dataset loaded successfully!")
        display_dataset_info(df)
    except FileNotFoundError:
        print(f"  Error: Dataset file not found at {DATA_PATH}")
        print(f"  Please ensure the dataset exists in the 'dataset' folder.")
        return
    
    # Step 2: Preprocess data
    print_section("STEP 2: Preprocessing Data")
    preprocessor = DataPreprocessor(MODEL_DIR)
    print(f"  Loading and preprocessing data...")
    X, y = preprocessor.load_and_prepare(DATA_PATH)
    print(f"  Preprocessing complete!")
    print(f"     Features: {X.shape[1]}")
    print(f"     Samples: {len(X)}")
    
    # Step 3: Train models
    print_section("STEP 3: Training Machine Learning Models")
    trainer = ImprovedModelTrainer(MODEL_DIR)
    print("  Training: Ridge, Random Forest, XGBoost, LightGBM, Gradient Boosting,")
    print("           MLP Neural Network, Stacking Ensemble, Voting Ensemble...")
    metrics = trainer.train_all(X, y)
    
    # Step 4: Display comparison
    display_model_metrics(metrics)
    
    print_header("TRAINING COMPLETE!")
    print(f"\n  All models trained and saved successfully!")
    print(f"  Models and metrics saved in: {os.path.abspath(MODEL_DIR)}")
    print(f"\n  You can now run the application with: python backend/app.py")
    
    # Save training info
    training_info = {
        "trained_at": datetime.now().isoformat(),
        "dataset_path": DATA_PATH,
        "num_samples": len(df),
        "num_features": X.shape[1],
        "best_model": min(metrics.items(), key=lambda x: x[1]['mae_cv_mean'])[0],
        "best_mae": min(metrics.values(), key=lambda x: x['mae_cv_mean'])['mae_cv_mean']
    }
    with open(os.path.join(MODEL_DIR, "training_info.json"), "w") as f:
        json.dump(training_info, f, indent=2)
    
    print(f"\n  Training info saved to: {os.path.join(MODEL_DIR, 'training_info.json')}")


if __name__ == '__main__':
    main()