"""
Entry point for running the pipeline
"""

import argparse
import logging
import sys

from ml_framework.utils.logging import get_logger
from ml_framework.pipeline.pipeline import MLPipeline

logger = get_logger(__name__)


def main():
    """Main entry point for running the pipeline."""
    parser = argparse.ArgumentParser(description='Run ML Pipeline')
    parser.add_argument('--config', default='config/config.yaml', help='Path to config file')
    args = parser.parse_args()
    
    try:
        pipeline = MLPipeline(args.config)
        models, results = pipeline.run()
        
        logger.info("\n" + "="*70)
        logger.info("SUCCESS: Pipeline execution complete!")
        logger.info("="*70)
        logger.info(f"\nBest Model: {results['best_model']}")
        logger.info(f"ROC-AUC: {results['metrics'][results['best_model']]['roc_auc']:.4f}")
        
        return 0
    
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())