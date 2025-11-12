"""
Main ML Pipeline orchestrating end-to-end workflow with preprocessing pipeline saving
"""

import yaml
import logging
import pandas as pd
import joblib
from typing import Tuple, Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ml_framework.data.loader import CSVLoader
from ml_framework.data.validation import DataValidator, DataProfiler
from ml_framework.data.processor import (
    IdentifierDropper, LabelLeakageDropper, MissingValueHandler, 
    CategoricalEncoder, FeatureEngineer
)
from ml_framework.models.sklearn_models import SklearnLogisticRegression, SklearnRandomForest
from ml_framework.tracking.mlflow_tracker import MLflowTracker
from ml_framework.utils.metrics import compute_metrics, print_classification_report

logger = logging.getLogger(__name__)


class MLPipeline:
    """
    End-to-end ML pipeline orchestrator.

    """
    
    def __init__(self, config_path: str):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.tracker = MLflowTracker(self.config.get('tracking', {}))
        self.preprocessing_pipeline = None
        logger.info(f"Pipeline initialized with config: {config_path}")
    
    def run(self) -> Tuple[Dict, Dict]:
        """Execute complete ML pipeline."""
        logger.info("\n" + "="*70)
        logger.info("STARTING ML PIPELINE v1.0")
        logger.info("="*70)
        
        try:
            # STEP 1: Data Loading
            logger.info("\n[STEP 1/5] Data Loading")
            df = self._load_data()
            
            # STEP 2: Validation & Profiling
            logger.info("\n[STEP 2/5] Data Validation & Profiling")
            self._validate_data(df)
            
            # STEP 3: Preprocessing
            logger.info("\n[STEP 3/5] Data Preprocessing")
            X, y = self._preprocess_data(df)
            
            # STEP 4: Model Training & Tuning
            logger.info("\n[STEP 4/5] Model Training & Hyperparameter Tuning")
            models, metrics = self._train_models(X, y)
            
            # STEP 5: Evaluation & Tracking
            logger.info("\n[STEP 5/5] Evaluation & Experiment Tracking")
            results = self._evaluate_and_track(models, metrics)
            
            logger.info("\n" + "="*70)
            logger.info("PIPELINE EXECUTION COMPLETE")
            logger.info("="*70)
            
            return models, results
        
        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)
            raise
    
    def _load_data(self) -> pd.DataFrame:
        """Load data from configured source."""
        loader = CSVLoader(self.config['data']['train_file'])
        return loader.load()
    
    def _validate_data(self, df: pd.DataFrame) -> None:
        """Validate data quality and schema."""
        required = self.config['data'].get('required_columns', [])
        DataValidator.validate_schema(df, required)
        DataValidator.check_missing_values(df)
        DataProfiler.profile_data(df)
    
    def _preprocess_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Preprocess and transform data using a reusable pipeline."""
        import os
        
        # Build preprocessing pipeline with all transformers
        self.preprocessing_pipeline = Pipeline([
            ('id_dropper', IdentifierDropper()),
            ('leakage_dropper', LabelLeakageDropper()),
            ('missing_handler', MissingValueHandler(
                self.config['preprocessing'].get('missing_values', {})
            )),
            ('encoder', CategoricalEncoder(
                self.config['preprocessing'].get('categorical_encoding', {})
            )),
            ('feature_engineer', FeatureEngineer())
        ])
        
        # Fit and transform data
        df_processed = self.preprocessing_pipeline.fit_transform(df)
        
        # Save preprocessing pipeline for inference
        os.makedirs("artifacts", exist_ok=True)
        joblib.dump(self.preprocessing_pipeline, "artifacts/preprocessing_pipeline.pkl")
        logger.info("✓ Preprocessing pipeline saved to artifacts/preprocessing_pipeline.pkl")
        
        # Separate features and target
        target_col = self.config['training']['target_column']
        y = df_processed[target_col].copy()
        X = df_processed.drop(columns=[target_col])
        
        logger.info(f"\nPreprocessing complete:")
        logger.info(f"  X shape: {X.shape}")
        logger.info(f"  y shape: {y.shape}")
        logger.info(f"  Class distribution: {(y==1).sum()} customers, {(y==0).sum()} prospects")
        
        return X, y
    
    def _train_models(self, X: pd.DataFrame, y: pd.Series) -> Tuple[Dict, Dict]:
        """Train and compare multiple models."""
        # Stratified split (CRITICAL for imbalanced data)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.config['training'].get('test_size', 0.2),
            random_state=42,
            stratify=y  # Preserve class ratio
        )
        
        logger.info(f"\nData split:")
        logger.info(f"  Train: {len(X_train)}, Test: {len(X_test)}")
        logger.info(f"  Train ratio: {(y_train==1).sum()/len(y_train)*100:.1f}% positive")
        logger.info(f"  Test ratio: {(y_test==1).sum()/len(y_test)*100:.1f}% positive")
        
        models = {}
        metrics = {}
        
        model_types = self.config['models'].get('types', ['logistic_regression'])
        
        for model_name in model_types:
            logger.info(f"\n{'='*60}")
            logger.info(f"Training {model_name}...")
            logger.info(f"{'='*60}")
            
            if model_name == 'logistic_regression':
                model = SklearnLogisticRegression()
            elif model_name == 'random_forest':
                model = SklearnRandomForest()
            else:
                logger.warning(f"Unknown model: {model_name}")
                continue
            
            # Train
            model.fit(X_train, y_train)
            models[model_name] = model
            
            # Evaluate
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            test_metrics = compute_metrics(y_test, y_pred, y_pred_proba)
            metrics[model_name] = test_metrics
            
            logger.info(f"\nResults:")
            logger.info(f"  Accuracy: {test_metrics['accuracy']:.4f}")
            logger.info(f"  Precision: {test_metrics['precision']:.4f}")
            logger.info(f"  Recall: {test_metrics['recall']:.4f}")
            logger.info(f"  F1-Score: {test_metrics['f1']:.4f}")
            logger.info(f"  ROC-AUC: {test_metrics['roc_auc']:.4f} ← PRIMARY METRIC")
            
            print_classification_report(y_test, y_pred)
            
            # Save model
            import os
            os.makedirs("artifacts", exist_ok=True)
            model_path = f"artifacts/{model_name}.pkl"
            joblib.dump(model, model_path)
            logger.info(f"Model saved: {model_path}")
        
        return models, metrics
    
    def _evaluate_and_track(self, models: Dict, metrics: Dict) -> Dict:
        """Evaluate and log experiments."""
        best_model = max(metrics.items(), key=lambda x: x[1]['roc_auc'])[0]
        best_roc_auc = metrics[best_model]['roc_auc']
        
        logger.info(f"\n{'='*60}")
        logger.info(f"✓ BEST MODEL: {best_model}")
        logger.info(f"  ROC-AUC: {best_roc_auc:.4f}")
        logger.info(f"{'='*60}")
        
        # Log to MLflow
        self.tracker.log_experiment(self.config, metrics)
        
        return {
            'best_model': best_model,
            'metrics': metrics,
            'all_models': models
        }