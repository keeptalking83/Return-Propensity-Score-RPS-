"""
Return Propensity Score (RPS) - Model Training Script
This script trains a LightGBM model to predict order return probability.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import lightgbm as lgb
import joblib
import json
from datetime import datetime

def load_and_prepare_data(filepath):
    """Load and prepare the dataset for modeling."""
    df = pd.read_csv(filepath)
    
    print(f"Dataset loaded: {len(df)} orders")
    print(f"Return rate: {df['label_returned'].mean():.2%}")
    
    return df

def engineer_features(df):
    """Create additional features and prepare data."""
    # Convert order_date to datetime
    df['order_date'] = pd.to_datetime(df['order_date'])
    df['day_of_week'] = df['order_date'].dt.dayofweek
    df['month'] = df['order_date'].dt.month
    
    # Interaction features
    df['high_risk_customer'] = (df['customer_return_rate'] > 0.3).astype(int)
    df['high_risk_product'] = (df['product_return_rate'] > 0.2).astype(int)
    df['high_risk_size_fit'] = (df['size_fit_mismatch_rate'] > 0.25).astype(int)
    
    # Risk combination
    df['risk_score_combined'] = (
        df['customer_return_rate'] * 0.4 + 
        df['product_return_rate'] * 0.3 + 
        df['size_fit_mismatch_rate'] * 0.3
    )
    
    # Discount and price features
    df['high_discount'] = (df['discount_rate'] > 0.3).astype(int)
    df['price_per_item'] = df['cart_value'] / df['items_in_cart']
    
    # Engagement features
    df['engaged_with_size_tools'] = (
        (df['size_guide_viewed'] == 1) | (df['size_reco_clicked'] == 1)
    ).astype(int)
    
    return df

def select_features(df):
    """Select features for modeling."""
    # Categorical features
    categorical_features = [
        'brand', 'category', 'size', 'material', 
        'shipping_method', 'region'
    ]
    
    # Numerical features
    numerical_features = [
        'price', 'discount_rate', 'days_to_ship', 'account_age_days',
        'prev_orders', 'prev_returns', 'customer_return_rate',
        'brand_return_rate', 'product_return_rate', 'size_fit_mismatch_rate',
        'size_guide_viewed', 'size_reco_clicked', 'images_count',
        'items_in_cart', 'cart_value', 'return_policy_lenient',
        'seasonal', 'day_of_week', 'month',
        'high_risk_customer', 'high_risk_product', 'high_risk_size_fit',
        'risk_score_combined', 'high_discount', 'price_per_item',
        'engaged_with_size_tools'
    ]
    
    # Handle rating_last_purchase (has NaN values)
    df['rating_last_purchase'] = df['rating_last_purchase'].fillna(0)
    df['has_rating'] = (df['rating_last_purchase'] > 0).astype(int)
    numerical_features.extend(['rating_last_purchase', 'has_rating'])
    
    df['review_len_chars'] = df['review_len_chars'].fillna(0)
    numerical_features.append('review_len_chars')
    
    return categorical_features, numerical_features

def train_model(df, categorical_features, numerical_features):
    """Train LightGBM model."""
    # Prepare features
    all_features = categorical_features + numerical_features
    X = df[all_features].copy()
    y = df['label_returned']
    
    # Encode categorical features
    for col in categorical_features:
        X[col] = X[col].astype('category')
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set: {len(X_train)} orders")
    print(f"Test set: {len(X_test)} orders")
    
    # Create LightGBM dataset
    train_data = lgb.Dataset(
        X_train, 
        label=y_train,
        categorical_feature=categorical_features
    )
    test_data = lgb.Dataset(
        X_test, 
        label=y_test,
        reference=train_data,
        categorical_feature=categorical_features
    )
    
    # Model parameters
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'seed': 42
    }
    
    # Train model
    print("\nTraining LightGBM model...")
    model = lgb.train(
        params,
        train_data,
        num_boost_round=200,
        valid_sets=[train_data, test_data],
        valid_names=['train', 'test'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=20),
            lgb.log_evaluation(period=20)
        ]
    )
    
    # Predictions
    y_pred_proba = model.predict(X_test, num_iteration=model.best_iteration)
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    # Evaluation
    print("\n" + "="*60)
    print("MODEL EVALUATION RESULTS")
    print("="*60)
    print(f"\nAUC-ROC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Return', 'Return']))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': all_features,
        'importance': model.feature_importance(importance_type='gain')
    }).sort_values('importance', ascending=False)
    
    print("\n" + "="*60)
    print("TOP 15 MOST IMPORTANT FEATURES")
    print("="*60)
    print(feature_importance.head(15).to_string(index=False))
    
    return model, feature_importance, X_test, y_test, y_pred_proba

def save_model_artifacts(model, feature_importance, categorical_features, numerical_features):
    """Save model and related artifacts."""
    # Save model
    joblib.dump(model, 'rps_model.pkl')
    print("\n✓ Model saved: rps_model.pkl")
    
    # Save feature importance
    feature_importance.to_csv('feature_importance.csv', index=False)
    print("✓ Feature importance saved: feature_importance.csv")
    
    # Save feature configuration
    feature_config = {
        'categorical_features': categorical_features,
        'numerical_features': numerical_features,
        'all_features': categorical_features + numerical_features,
        'model_type': 'LightGBM',
        'trained_at': datetime.now().isoformat()
    }
    
    with open('feature_config.json', 'w') as f:
        json.dump(feature_config, f, indent=2)
    print("✓ Feature configuration saved: feature_config.json")

def analyze_risk_thresholds(y_test, y_pred_proba):
    """Analyze different risk thresholds."""
    print("\n" + "="*60)
    print("RISK THRESHOLD ANALYSIS")
    print("="*60)
    
    thresholds = [0.35, 0.45, 0.55, 0.65, 0.75]
    
    for threshold in thresholds:
        y_pred_thresh = (y_pred_proba > threshold).astype(int)
        
        # Calculate metrics
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_thresh).ravel()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"\nThreshold: {threshold:.2f}")
        print(f"  Predicted Returns: {y_pred_thresh.sum()} ({y_pred_thresh.sum()/len(y_pred_thresh)*100:.1f}%)")
        print(f"  Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f}")

def main():
    """Main training pipeline."""
    print("="*60)
    print("RETURN PROPENSITY SCORE (RPS) - MODEL TRAINING")
    print("="*60)
    
    # Load data
    df = load_and_prepare_data('return_risk_sample.csv')
    
    # Engineer features
    df = engineer_features(df)
    
    # Select features
    categorical_features, numerical_features = select_features(df)
    
    # Train model
    model, feature_importance, X_test, y_test, y_pred_proba = train_model(
        df, categorical_features, numerical_features
    )
    
    # Analyze thresholds
    analyze_risk_thresholds(y_test, y_pred_proba)
    
    # Save artifacts
    save_model_artifacts(model, feature_importance, categorical_features, numerical_features)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)

if __name__ == "__main__":
    main()

