"""
Data quality validation and profiling
"""

import pandas as pd
import logging
from typing import List, Dict

logger = logging.getLogger(__name__)


class DataValidator:
    """Validate data quality, schema, and identify issues."""
    
    @staticmethod
    def validate_schema(
        df: pd.DataFrame,
        required_columns: List[str],
        raise_error: bool = True
    ) -> bool:
        """Validate that DataFrame contains all required columns."""
        missing = [col for col in required_columns if col not in df.columns]
        
        if missing:
            msg = f"Missing required columns: {missing}"
            logger.error(msg)
            if raise_error:
                raise ValueError(msg)
            return False
        
        logger.info(f"✓ Schema validation passed. All {len(required_columns)} columns present.")
        return True
    
    @staticmethod
    def check_missing_values(df: pd.DataFrame) -> Dict[str, float]:
        """Check for missing values in DataFrame."""
        missing_pct = (df.isna().sum() / len(df) * 100).to_dict()
        
        logger.info("Missing values check:")
        for col, pct in missing_pct.items():
            if pct > 0:
                logger.info(f"  {col}: {pct:.1f}%")
        
        return missing_pct
    
    @staticmethod
    def validate_target_column(
        df: pd.DataFrame,
        target_col: str,
        unique_values: int = 2
    ) -> bool:
        """Validate target variable quality."""
        if target_col not in df.columns:
            logger.error(f"Target column '{target_col}' not found")
            return False
        
        n_unique = df[target_col].nunique()
        logger.info(f"Target column '{target_col}' has {n_unique} unique values")
        
        if n_unique != unique_values:
            logger.warning(f"Expected {unique_values} unique values, got {n_unique}")
        
        return True
    
    @staticmethod
    def identify_identifiers(df: pd.DataFrame) -> List[str]:
        """Identify likely identifier columns that should be dropped."""
        identifier_patterns = ['id', 'key', 'uuid', 'index', 'pk_']
        identifiers = [col for col in df.columns 
                      if any(pattern in col.lower() for pattern in identifier_patterns)]
        
        if identifiers:
            logger.warning(f"⚠️ Identifier columns detected (should be dropped): {identifiers}")
        
        return identifiers


class DataProfiler:
    """Profile data characteristics for EDA and debugging."""
    
    @staticmethod
    def profile_data(df: pd.DataFrame) -> Dict:
        """Generate comprehensive data profile."""
        profile = {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'missing_count': df.isna().sum().to_dict(),
            'duplicates': df.duplicated().sum(),
        }
        
        logger.info("\n" + "="*60)
        logger.info("DATA PROFILE")
        logger.info("="*60)
        logger.info(f"Shape: {profile['shape']}")
        logger.info(f"Duplicates: {profile['duplicates']}")
        logger.info(f"Columns: {len(profile['columns'])}")
        
        return profile