"""
MLflow experiment tracking
"""

import mlflow
import logging

logger = logging.getLogger(__name__)


class MLflowTracker:
    """Track experiments using MLflow."""
    
    def __init__(self, config: dict):
        self.config = config
        if config.get('use_mlflow', True):
            exp_name = config.get('experiment_name', 'ml_framework')
            mlflow.set_experiment(exp_name)
            logger.info(f"MLflow experiment set to: {exp_name}")
    
    def log_experiment(self, params: dict, metrics: dict):
        """Log experiment parameters and metrics to MLflow."""
        try:
            with mlflow.start_run():
                mlflow.log_params({'config': str(params)})
                for model_name, model_metrics in metrics.items():
                    for metric_name, metric_value in model_metrics.items():
                        mlflow.log_metric(f"{model_name}_{metric_name}", metric_value)
                logger.info("Experiment logged to MLflow")
        except Exception as e:
            logger.warning(f"MLflow logging failed: {e}")