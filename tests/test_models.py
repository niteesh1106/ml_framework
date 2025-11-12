"""
Test suite for model implementations
"""

import pandas as pd
import numpy as np
import pytest
from ml_framework.models.sklearn_models import SklearnLogisticRegression, SklearnRandomForest


class TestSklearnLogisticRegression:
    """Test LogisticRegression model."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        X = pd.DataFrame({
            'feature1': np.random.randn(100),
            'feature2': np.random.randn(100),
            'feature3': np.random.randn(100)
        })
        y = pd.Series(np.random.randint(0, 2, 100))
        return X, y
    
    def test_model_initialization(self):
        """Test that model initializes with correct defaults."""
        model = SklearnLogisticRegression()
        assert model.class_weight == 'balanced'
        assert model.max_iter == 1000
        assert model.random_state == 42
    
    def test_model_fit(self, sample_data):
        """Test that model can fit data."""
        X, y = sample_data
        model = SklearnLogisticRegression()
        model.fit(X, y)
        assert model.classes_ is not None
    
    def test_model_predict(self, sample_data):
        """Test that model can make predictions."""
        X, y = sample_data
        model = SklearnLogisticRegression()
        model.fit(X, y)
        
        X_test = pd.DataFrame({
            'feature1': [0.5],
            'feature2': [-0.5],
            'feature3': [0.0]
        })
        predictions = model.predict(X_test)
        assert len(predictions) == 1
        assert predictions[0] in [0, 1]
    
    def test_model_predict_proba(self, sample_data):
        """Test that model can predict probabilities."""
        X, y = sample_data
        model = SklearnLogisticRegression()
        model.fit(X, y)
        
        X_test = pd.DataFrame({
            'feature1': [0.5],
            'feature2': [-0.5],
            'feature3': [0.0]
        })
        proba = model.predict_proba(X_test)
        assert proba.shape == (1, 2)
        assert np.allclose(proba.sum(axis=1), 1.0)


class TestSklearnRandomForest:
    """Test RandomForest model."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        X = pd.DataFrame({
            'feature1': np.random.randn(100),
            'feature2': np.random.randn(100),
            'feature3': np.random.randn(100)
        })
        y = pd.Series(np.random.randint(0, 2, 100))
        return X, y
    
    def test_model_initialization(self):
        """Test that model initializes with correct defaults."""
        model = SklearnRandomForest()
        assert model.class_weight == 'balanced'
        assert model.n_estimators == 100
        assert model.random_state == 42
    
    def test_model_fit(self, sample_data):
        """Test that model can fit data."""
        X, y = sample_data
        model = SklearnRandomForest()
        model.fit(X, y)
        assert model.classes_ is not None
    
    def test_model_predict(self, sample_data):
        """Test that model can make predictions."""
        X, y = sample_data
        model = SklearnRandomForest()
        model.fit(X, y)
        
        X_test = pd.DataFrame({
            'feature1': [0.5],
            'feature2': [-0.5],
            'feature3': [0.0]
        })
        predictions = model.predict(X_test)
        assert len(predictions) == 1
        assert predictions[0] in [0, 1]
    
    def test_model_predict_proba(self, sample_data):
        """Test that model can predict probabilities."""
        X, y = sample_data
        model = SklearnRandomForest()
        model.fit(X, y)
        
        X_test = pd.DataFrame({
            'feature1': [0.5],
            'feature2': [-0.5],
            'feature3': [0.0]
        })
        proba = model.predict_proba(X_test)
        assert proba.shape == (1, 2)
        assert np.allclose(proba.sum(axis=1), 1.0)
    
    def test_feature_importance(self, sample_data):
        """Test that model has feature importance."""
        X, y = sample_data
        model = SklearnRandomForest()
        model.fit(X, y)
        
        assert hasattr(model, 'feature_importances_')
        assert len(model.feature_importances_) == 3
        assert np.allclose(model.feature_importances_.sum(), 1.0, atol=0.01)


class TestModelComparison:
    """Test comparing multiple models."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        X = pd.DataFrame({
            'feature1': np.random.randn(100),
            'feature2': np.random.randn(100),
            'feature3': np.random.randn(100)
        })
        y = pd.Series(np.random.randint(0, 2, 100))
        return X, y
    
    def test_both_models_train_successfully(self, sample_data):
        """Test that both models can be trained."""
        X, y = sample_data
        
        lr_model = SklearnLogisticRegression()
        rf_model = SklearnRandomForest()
        
        lr_model.fit(X, y)
        rf_model.fit(X, y)
        
        # Both should be trainable
        assert lr_model.classes_ is not None
        assert rf_model.classes_ is not None
    
    def test_models_produce_predictions(self, sample_data):
        """Test that both models produce predictions."""
        X, y = sample_data
        
        lr_model = SklearnLogisticRegression()
        rf_model = SklearnRandomForest()
        
        lr_model.fit(X, y)
        rf_model.fit(X, y)
        
        X_test = pd.DataFrame({
            'feature1': [0.5, -0.5],
            'feature2': [-0.5, 0.5],
            'feature3': [0.0, 0.0]
        })
        
        lr_pred = lr_model.predict(X_test)
        rf_pred = rf_model.predict(X_test)
        
        assert len(lr_pred) == 2
        assert len(rf_pred) == 2