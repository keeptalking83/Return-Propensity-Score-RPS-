"""
Return Propensity Score (RPS) - Flask API Backend
This API serves the trained model for real-time return risk predictions.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import json
import pandas as pd
import numpy as np
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Load model and configuration
model = None
feature_config = None

def load_model_artifacts():
    """Load trained model and configuration."""
    global model, feature_config
    
    try:
        model = joblib.load('rps_model.pkl')
        with open('feature_config.json', 'r') as f:
            feature_config = json.load(f)
        print("✓ Model and configuration loaded successfully")
        return True
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return False

def prepare_prediction_features(data):
    """Prepare features from input data for prediction."""
    df = pd.DataFrame([data])
    
    # Convert date if provided
    if 'order_date' in df.columns:
        df['order_date'] = pd.to_datetime(df['order_date'])
    else:
        df['order_date'] = pd.to_datetime(datetime.now())
    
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
    
    # Handle rating and review
    df['rating_last_purchase'] = df.get('rating_last_purchase', 0).fillna(0)
    df['has_rating'] = (df['rating_last_purchase'] > 0).astype(int)
    df['review_len_chars'] = df.get('review_len_chars', 0).fillna(0)
    
    # Encode categorical features
    for col in feature_config['categorical_features']:
        if col in df.columns:
            df[col] = df[col].astype('category')
    
    # Select features in correct order
    X = df[feature_config['all_features']]
    
    return X

def get_risk_level(probability):
    """Determine risk level and recommended actions."""
    if probability >= 0.65:
        return {
            'level': 'HIGH',
            'color': '#dc2626',
            'actions': [
                'Show size guide modal prominently',
                'Suggest alternative sizes based on fit data',
                'Offer virtual try-on if available',
                'Highlight return policy terms',
                'Consider premium packaging'
            ],
            'message': 'High return risk detected. Customer guidance recommended.'
        }
    elif probability >= 0.45:
        return {
            'level': 'MEDIUM',
            'color': '#f59e0b',
            'actions': [
                'Display size recommendation banner',
                'Show customer reviews about sizing',
                'Suggest express shipping option',
                'Offer style guide or pairing suggestions'
            ],
            'message': 'Moderate return risk. Consider showing size guidance.'
        }
    else:
        return {
            'level': 'LOW',
            'color': '#10b981',
            'actions': [
                'Standard checkout flow',
                'Optional: Show product care tips',
                'Consider upselling complementary items'
            ],
            'message': 'Low return risk. Standard checkout flow recommended.'
        }

@app.route('/', methods=['GET'])
def index():
    """Root endpoint with API information."""
    return jsonify({
        'name': 'Return Propensity Score (RPS) API',
        'version': '1.0.0',
        'status': 'running',
        'model_loaded': model is not None,
        'endpoints': {
            'health': 'GET /health',
            'predict': 'POST /predict',
            'predict_batch': 'POST /predict_batch',
            'feature_importance': 'GET /feature_importance',
            'model_info': 'GET /model_info'
        },
        'web_interface': 'Open index.html in your browser',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Predict return probability for an order."""
    try:
        data = request.json
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Prepare features
        X = prepare_prediction_features(data)
        
        # Make prediction
        probability = float(model.predict(X, num_iteration=model.best_iteration)[0])
        
        # Get risk level and actions
        risk_info = get_risk_level(probability)
        
        response = {
            'return_probability': round(probability, 4),
            'return_probability_percent': round(probability * 100, 2),
            'risk_level': risk_info['level'],
            'risk_color': risk_info['color'],
            'risk_message': risk_info['message'],
            'recommended_actions': risk_info['actions'],
            'prediction_timestamp': datetime.now().isoformat()
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """Predict return probability for multiple orders."""
    try:
        data = request.json
        
        if not data or 'orders' not in data:
            return jsonify({'error': 'No orders provided'}), 400
        
        orders = data['orders']
        predictions = []
        
        for order in orders:
            X = prepare_prediction_features(order)
            probability = float(model.predict(X, num_iteration=model.best_iteration)[0])
            risk_info = get_risk_level(probability)
            
            predictions.append({
                'order_id': order.get('order_id', 'N/A'),
                'return_probability': round(probability, 4),
                'risk_level': risk_info['level']
            })
        
        return jsonify({
            'predictions': predictions,
            'total_orders': len(predictions),
            'prediction_timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/feature_importance', methods=['GET'])
def feature_importance():
    """Get feature importance information."""
    try:
        import pandas as pd
        fi = pd.read_csv('feature_importance.csv')
        
        return jsonify({
            'features': fi.head(20).to_dict('records')
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model_info', methods=['GET'])
def model_info():
    """Get model information."""
    try:
        return jsonify({
            'model_type': feature_config['model_type'],
            'trained_at': feature_config['trained_at'],
            'total_features': len(feature_config['all_features']),
            'categorical_features': len(feature_config['categorical_features']),
            'numerical_features': len(feature_config['numerical_features'])
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("="*60)
    print("RETURN PROPENSITY SCORE (RPS) - API SERVER")
    print("="*60)
    
    if load_model_artifacts():
        print("\nStarting Flask server on http://localhost:5001")
        print("API Endpoints:")
        print("  - GET  /health              : Health check")
        print("  - POST /predict             : Single order prediction")
        print("  - POST /predict_batch       : Batch predictions")
        print("  - GET  /feature_importance  : Feature importance")
        print("  - GET  /model_info          : Model information")
        print("="*60 + "\n")
        
        app.run(debug=True, port=5001)
    else:
        print("\n✗ Failed to load model. Please train the model first.")
        print("  Run: python train_model.py")

