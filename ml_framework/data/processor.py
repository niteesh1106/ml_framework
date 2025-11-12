"""
Data transformation
"""

import pandas as pd
import numpy as np
import logging
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import LabelEncoder
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class BaseTransformer(BaseEstimator, TransformerMixin):
    """Abstract base class for all transformers - fully sklearn compatible."""
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        raise NotImplementedError
    
    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


class IdentifierDropper(BaseTransformer):
    """Drop identifier columns that are not predictive features."""
    
    def __init__(self, identifier_cols: Optional[List[str]] = None):
        self.identifier_cols = identifier_cols or ['id', 'customer_id', 'company_id', 'uuid']
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        cols_to_drop = [col for col in self.identifier_cols if col in X.columns]
        if cols_to_drop:
            logger.info(f"CRITICAL: Dropping identifiers: {cols_to_drop}")
            X = X.drop(columns=cols_to_drop)
        return X


class LabelLeakageDropper(BaseTransformer):
    """Drop columns that are target-proxies or future information."""
    
    def __init__(self, leakage_cols: Optional[List[str]] = None):
        self.leakage_cols = leakage_cols or ['MRR', 'CLOSEDATE', 'revenue', 'churn_date']
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        cols_to_drop = [col for col in self.leakage_cols if col in X.columns]
        if cols_to_drop:
            logger.info(f"CRITICAL: Dropping label leakage columns: {cols_to_drop}")
            X = X.drop(columns=cols_to_drop)
        return X


class MissingValueHandler(BaseTransformer):
    """Handle missing values with domain-specific strategies."""
    
    def __init__(self, strategy_dict: Dict[str, str]):
        self.strategy_dict = strategy_dict
        self.fill_values = {}
    
    def fit(self, X, y=None):
        X = X.copy()
        for col, strategy in self.strategy_dict.items():
            if col not in X.columns or pd.isna(X[col]).sum() == 0:
                continue
            
            if strategy == 'mean':
                fill_val = X[col].mean()
            elif strategy == 'median':
                fill_val = X[col].median()
            elif strategy == 'mode':
                fill_val = X[col].mode()[0] if not X[col].mode().empty else X[col].iloc[0]
            else:
                fill_val = strategy
            
            self.fill_values[col] = fill_val
        
        return self
    
    def transform(self, X):
        X = X.copy()
        for col, fill_val in self.fill_values.items():
            if col in X.columns:
                X[col] = X[col].fillna(fill_val)
        return X


class CategoricalEncoder(BaseTransformer):
    """
    Encode categorical variables (One-hot, Ordinal).
    Handles unseen categories gracefully.
    """
    
    def __init__(self, encoding_dict: Dict[str, str]):
        self.encoding_dict = encoding_dict
        self.encoders = {}
        self.onehot_columns = {}
        self.onehot_categories = {}
    
    def fit(self, X, y=None):
        X = X.copy()
        for col, encoding_type in self.encoding_dict.items():
            if col not in X.columns:
                continue
            
            if encoding_type == 'onehot':
                self.onehot_categories[col] = sorted(X[col].unique())
                dummies = pd.get_dummies(X[col], prefix=col, drop_first=True)
                self.onehot_columns[col] = list(dummies.columns)
                logger.info(f"One-hot encoder for {col} knows categories: {self.onehot_categories[col]}")
            
            elif encoding_type == 'ordinal':
                enc = LabelEncoder()
                known_values = sorted(X[col].astype(str).unique())
                enc.fit(known_values)
                self.encoders[col] = enc
                logger.info(f"Ordinal encoder for {col} knows: {known_values}")
        
        return self
    
    def transform(self, X):
        X = X.copy()
        
        # Apply ordinal encoding
        for col, enc in self.encoders.items():
            if col in X.columns:
                try:
                    X[col] = enc.transform(X[col].astype(str))
                except ValueError as e:
                    logger.warning(f"Unseen category in {col}: {e}. Using default value 0.")
                    X[col] = 0
        
        # Apply one-hot encoding (optimized with pd.concat to avoid fragmentation)
        for col, onehot_cols in self.onehot_columns.items():
            if col in X.columns:
                dummies = pd.get_dummies(X[col], prefix=col, drop_first=True)
                
                # Create missing columns with 0 values (efficient)
                for dum_col in onehot_cols:
                    if dum_col not in dummies.columns:
                        dummies[dum_col] = 0
                
                # Select only the columns we need, in the right order
                dummies = dummies[onehot_cols]
                
                # Concatenate instead of assigning column-by-column (avoids fragmentation)
                X = pd.concat([X.drop(col, axis=1), dummies], axis=1)
        
        return X


class FeatureEngineer(BaseTransformer):
    """Create derived features from raw data."""
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        
        if 'ALEXA_RANK' in X.columns:
            X['ALEXA_RANK_log'] = np.log1p(X['ALEXA_RANK'].fillna(0))
            logger.info("Created ALEXA_RANK_log (log transform)")
        
        action_cols = [col for col in X.columns if 'ACTIONS_' in col or 'ACTIONS' in col.upper()]
        if action_cols:
            X['total_actions'] = X[action_cols].sum(axis=1)
            logger.info(f"Created total_actions from {len(action_cols)} action columns")
        
        return X