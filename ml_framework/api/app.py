"""
FastAPI REST API
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import logging
from pathlib import Path
from typing import List, Dict, Any
import os

logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="ML Framework API v1.0",
    version="1.0.0",
    description="Production ML model serving"
)

# Load model and preprocessing pipeline
model = None
preprocessing_pipeline = None

try:
    model_path = "artifacts/random_forest.pkl"
    pipeline_path = "artifacts/preprocessing_pipeline.pkl"
    
    if Path(model_path).exists():
        model = joblib.load(model_path)
        logger.info(f"Model loaded: {model_path}")
    else:
        logger.warning(f"Model not found: {model_path}")
    
    if Path(pipeline_path).exists():
        preprocessing_pipeline = joblib.load(pipeline_path)
        logger.info(f"Preprocessing pipeline loaded: {pipeline_path}")
    else:
        logger.warning(f"Preprocessing pipeline not found: {pipeline_path}")
except Exception as e:
    logger.error(f"Failed to load model or pipeline: {e}")


# Request/Response models
class PredictionRequest(BaseModel):
    """Request model for prediction - accepts mixed types (strings & floats)."""
    features: Dict[str, Any]


class PredictionResponse(BaseModel):
    """Response model for prediction."""
    prediction: int
    probability: List[float]
    confidence: float


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    model_loaded: bool
    pipeline_loaded: bool


# API Endpoints
@app.get("/", tags=["Info"])
async def root():
    """Root endpoint."""
    return {
        "name": "ML Framework API v1.0",
        "version": "1.0.0",
        "endpoints": ["/health", "/predict", "/docs"]
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    model_loaded = model is not None
    pipeline_loaded = preprocessing_pipeline is not None
    return HealthResponse(
        status="healthy" if (model_loaded and pipeline_loaded) else "degraded",
        model_loaded=model_loaded,
        pipeline_loaded=pipeline_loaded
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: PredictionRequest):
    """
    Make prediction on input features.
    
    Applies same preprocessing pipeline as training before prediction.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if preprocessing_pipeline is None:
        raise HTTPException(status_code=503, detail="Preprocessing pipeline not loaded")
    
    try:
        # Prepare features as DataFrame
        X = pd.DataFrame([request.features])
        
        # Apply preprocessing pipeline (same as training)
        logger.info(f"Input features: {X.columns.tolist()}")
        X_processed = preprocessing_pipeline.transform(X)
        logger.info(f"Processed features: {X_processed.columns.tolist()}")
        
        # Make prediction
        prediction = int(model.predict(X_processed)[0])
        
        # Get probabilities
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(X_processed)[0].tolist()
        else:
            probabilities = [1.0 if i == prediction else 0.0 for i in range(2)]
        
        confidence = max(probabilities)
        
        logger.info(f"Prediction: {prediction}, Confidence: {confidence:.4f}")
        
        return PredictionResponse(
            prediction=prediction,
            probability=probabilities,
            confidence=confidence
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/batch_predict", tags=["Prediction"])
async def batch_predict(requests: List[PredictionRequest]):
    """Make batch predictions."""
    if model is None or preprocessing_pipeline is None:
        raise HTTPException(status_code=503, detail="Model or pipeline not loaded")
    
    try:
        results = []
        for req in requests:
            result = await predict(req)
            results.append(result)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.get("/model_info", tags=["Info"])
async def model_info():
    """Get model information."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    info = {
        "model_type": type(model).__name__,
        "model_class": str(model.__class__),
    }
    
    if hasattr(model, 'get_params'):
        try:
            info['parameters'] = model.get_params()
        except:
            pass
    
    return info