"""
Data loading abstractions for multiple sources
"""

import pandas as pd
import logging
from typing import Optional
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class BaseLoader(ABC):
    """Abstract base class for all data loaders."""
    
    @abstractmethod
    def load(self) -> pd.DataFrame:
        """Load data and return as pandas DataFrame."""
        pass


class CSVLoader(BaseLoader):
    """Load data from CSV files."""
    
    def __init__(self, path: str, **kwargs):
        """Initialize CSV loader."""
        self.path = path
        self.kwargs = kwargs
    
    def load(self) -> pd.DataFrame:
        """Load CSV file."""
        logger.info(f"Loading CSV: {self.path}")
        df = pd.read_csv(self.path, **self.kwargs)
        logger.info(f"  Loaded shape: {df.shape}")
        logger.info(f"  Columns: {list(df.columns)}")
        return df


class DataIntegrator:
    """Intelligently join and aggregate multiple data sources."""
    
    @staticmethod
    def join_datasets(
        base_df: pd.DataFrame,
        join_df: pd.DataFrame,
        join_key: str,
        join_type: str = "left",
        agg_dict: Optional[dict] = None
    ) -> pd.DataFrame:
        """Join two datasets on a key column."""
        if agg_dict:
            logger.info(f"Aggregating {join_key} with: {list(agg_dict.keys())}")
            join_df = join_df.groupby(join_key).agg(agg_dict).reset_index()
        
        logger.info(f"Joining on '{join_key}' (type: {join_type})")
        result = base_df.merge(join_df, on=join_key, how=join_type)
        logger.info(f"  Result shape: {result.shape}")
        return result
    
    @staticmethod
    def aggregate_by_key(
        df: pd.DataFrame,
        key_column: str,
        agg_dict: dict
    ) -> pd.DataFrame:
        """Aggregate rows by key column."""
        logger.info(f"Aggregating {len(df)} rows by '{key_column}'")
        result = df.groupby(key_column).agg(agg_dict).reset_index()
        logger.info(f"  Result: {len(result)} unique {key_column} values")
        return result