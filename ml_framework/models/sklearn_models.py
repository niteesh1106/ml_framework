"""
Scikit-learn model implementations
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import logging

logger = logging.getLogger(__name__)


class SklearnLogisticRegression(LogisticRegression):
    """Logistic Regression"""
    
    def __init__(self, **kwargs):
        kwargs.setdefault('max_iter', 1000)
        kwargs.setdefault('class_weight', 'balanced')
        kwargs.setdefault('random_state', 42)
        super().__init__(**kwargs)
        logger.info("LogisticRegression initialized with class_weight='balanced'")


class SklearnRandomForest(RandomForestClassifier):
    """Random Forest"""
    
    def __init__(self, **kwargs):
        kwargs.setdefault('n_estimators', 100)
        kwargs.setdefault('class_weight', 'balanced')
        kwargs.setdefault('random_state', 42)
        kwargs.setdefault('n_jobs', -1)
        super().__init__(**kwargs)
        logger.info("RandomForest initialized with class_weight='balanced'")