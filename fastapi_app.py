"""
FastAPI REST API for Text Generation
Production-ready API with async support and comprehensive endpoints
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import asyncio
import uvicorn
import os
import json
from datetime import datetime
import logging

# Import our custom modules
from text_generator_modern import TextDataProcessor, ModernTextGenerator, TextDatabase

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="🤖 Modern Text Generator API",
    description="Advanced text generation using RNNs with multiple architectures",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global components
processor = TextDataProcessor()
database = TextDatabase()
active_models = {}

# Pydantic models
class TextInput(BaseModel):
    content: str = Field(..., description="Text content to process")
    title: str = Field(default="Untitled", description="Title for the text")
    source: str = Field(default="API", description="Source of the text")

class TrainingConfig(BaseModel):
    model_type: str = Field(default="char_lstm", description="Model architecture")
    seq_length: int = Field(default=100, ge=50, le=200, description="Sequence length")
    num_layers: int = Field(default=2, ge=1, le=4, description="Number of layers")
    units: int = Field(default=256, ge=128, le=512, description="Hidden units")
    dropout: float = Field(default=0.3, ge=0.1, le=0.5, description="Dropout rate")
    epochs: int = Field(default=20, ge=5, le=50, description="Training epochs")
    batch_size: int = Field(default=64, description="Batch size")

class GenerationConfig(BaseModel):
    model_id: str = Field(..., description="Model identifier")
    seed_text: str = Field(..., description="Seed text for generation")
    length: int = Field(default=500, ge=100, le=2000, description="Generation length")
    temperature: float = Field(default=0.7, ge=0.1, le=2.0, description="Temperature")

class ModelResponse(BaseModel):
    model_id: str
    model_type: str
    status: str
    created_at: str
    vocab_size: Optional[int] = None
    seq_length: Optional[int] = None

class GenerationResponse(BaseModel):
    generated_text: str
    model_id: str
    seed_text: str
    length: int
    temperature: float
    generation_time: float
    created_at: str

# API Endpoints

@app.get("/", tags=["General"])
async def root():
    """Root endpoint with API information"""
    return {
        "message": "🤖 Modern Text Generator API",
        "version": "2.0.0",
        "docs": "/docs",
        "status": "active",
        "models_loaded": len(active_models),
        "database_stats": {
            "texts": len(database.get_texts()),
            "samples": len(database.get_generated_samples())
        }
    }

@app.get("/health", tags=["General"])
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_active": len(active_models)
    }

@app.post("/texts/", tags=["Text Management"])
async def add_text(text_input: TextInput):
    """Add text to the database"""
    try:
        text_id = database.add_text(
            title=text_input.title,
            content=text_input.content,
            source=text_input.source
        )
        return {
            "message": "Text added successfully",
            "text_id": text_id,
            "length": len(text_input.content)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/texts/", tags=["Text Management"])
async def get_texts():
    """Get all stored texts"""
    texts = database.get_texts()
    return {
        "texts": texts,
        "count": len(texts)
    }

@app.get("/texts/{text_id}", tags=["Text Management"])
async def get_text(text_id: int):
    """Get specific text by ID"""
    texts = database.get_texts()
    if text_id >= len(texts):
        raise HTTPException(status_code=404, detail="Text not found")
    return texts[text_id]

@app.post("/texts/upload", tags=["Text Management"])
async def upload_text_file(file: UploadFile = File(...)):
    """Upload text file"""
    if not file.filename.endswith('.txt'):
        raise HTTPException(status_code=400, detail="Only .txt files are supported")
    
    try:
        content = await file.read()
        text_content = content.decode('utf-8')
        
        text_id = database.add_text(
            title=file.filename,
            content=text_content,
            source="File Upload"
        )
        
        return {
            "message": "File uploaded successfully",
            "filename": file.filename,
            "text_id": text_id,
            "length": len(text_content)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/models/train", tags=["Model Management"])
async def train_model(
    config: TrainingConfig,
    background_tasks: BackgroundTasks,
    text_id: Optional[int] = None
):
    """Train a new model"""
    try:
        # Get text data
        if text_id is not None:
            texts = database.get_texts()
            if text_id >= len(texts):
                raise HTTPException(status_code=404, detail="Text not found")
            text_content = texts[text_id]['content']
        else:
            # Use default text
            text_content = processor.load_text_data()
        
        # Generate model ID
        model_id = f"{config.model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Add to background tasks
        background_tasks.add_task(
            train_model_background,
            model_id,
            config,
            text_content
        )
        
        return {
            "message": "Model training started",
            "model_id": model_id,
            "status": "training",
            "estimated_time": f"{config.epochs * 2} minutes"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

async def train_model_background(model_id: str, config: TrainingConfig, text_content: str):
    """Background task for model training"""
    try:
        logger.info(f"Starting training for model {model_id}")
        
        # Update processor configuration
        processor.seq_length = config.seq_length
        
        # Prepare data
        if 'char' in config.model_type:
            X, y, vocab_size = processor.prepare_char_sequences(text_content[:200000])
        else:
            X, y, vocab_size = processor.prepare_word_sequences(text_content[:200000])
        
        # Initialize and train model
        generator = ModernTextGenerator(config.model_type, vocab_size, config.seq_length)
        history = generator.compile_and_train(
            X, y,
            epochs=config.epochs,
            batch_size=config.batch_size
        )
        
        # Store model
        active_models[model_id] = {
            'generator': generator,
            'processor': processor,
            'config': config,
            'history': history,
            'status': 'ready',
            'created_at': datetime.now().isoformat(),
            'vocab_size': vocab_size
        }
        
        logger.info(f"Model {model_id} training completed")
        
    except Exception as e:
        logger.error(f"Training failed for model {model_id}: {str(e)}")
        active_models[model_id] = {
            'status': 'failed',
            'error': str(e),
            'created_at': datetime.now().isoformat()
        }

@app.get("/models/", tags=["Model Management"])
async def get_models():
    """Get all active models"""
    models = []
    for model_id, model_data in active_models.items():
        models.append(ModelResponse(
            model_id=model_id,
            model_type=model_data.get('config', {}).get('model_type', 'unknown'),
            status=model_data.get('status', 'unknown'),
            created_at=model_data.get('created_at', ''),
            vocab_size=model_data.get('vocab_size'),
            seq_length=model_data.get('config', {}).get('seq_length')
        ))
    return {"models": models, "count": len(models)}

@app.get("/models/{model_id}", tags=["Model Management"])
async def get_model(model_id: str):
    """Get specific model information"""
    if model_id not in active_models:
        raise HTTPException(status_code=404, detail="Model not found")
    
    model_data = active_models[model_id]
    return ModelResponse(
        model_id=model_id,
        model_type=model_data.get('config', {}).get('model_type', 'unknown'),
        status=model_data.get('status', 'unknown'),
        created_at=model_data.get('created_at', ''),
        vocab_size=model_data.get('vocab_size'),
        seq_length=model_data.get('config', {}).get('seq_length')
    )

@app.delete("/models/{model_id}", tags=["Model Management"])
async def delete_model(model_id: str):
    """Delete a model"""
    if model_id not in active_models:
        raise HTTPException(status_code=404, detail="Model not found")
    
    del active_models[model_id]
    return {"message": f"Model {model_id} deleted successfully"}

@app.post("/generate", tags=["Text Generation"])
async def generate_text(config: GenerationConfig):
    """Generate text using a trained model"""
    if config.model_id not in active_models:
        raise HTTPException(status_code=404, detail="Model not found")
    
    model_data = active_models[config.model_id]
    
    if model_data.get('status') != 'ready':
        raise HTTPException(
            status_code=400, 
            detail=f"Model status: {model_data.get('status')}"
        )
    
    try:
        start_time = datetime.now()
        
        generator = model_data['generator']
        processor = model_data['processor']
        
        generated_text = generator.generate_text(
            seed=config.seed_text,
            length=config.length,
            temperature=config.temperature,
            processor=processor
        )
        
        generation_time = (datetime.now() - start_time).total_seconds()
        
        # Save to database
        database.add_generated_sample(
            model_type=model_data['config'].model_type,
            seed=config.seed_text,
            generated=generated_text,
            temperature=config.temperature,
            length=config.length
        )
        
        return GenerationResponse(
            generated_text=generated_text,
            model_id=config.model_id,
            seed_text=config.seed_text,
            length=config.length,
            temperature=config.temperature,
            generation_time=generation_time,
            created_at=datetime.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/samples/", tags=["Generated Samples"])
async def get_generated_samples(limit: int = 10):
    """Get generated text samples"""
    samples = database.get_generated_samples()
    return {
        "samples": samples[-limit:] if samples else [],
        "total_count": len(samples)
    }

@app.get("/samples/{sample_id}", tags=["Generated Samples"])
async def get_sample(sample_id: int):
    """Get specific generated sample"""
    samples = database.get_generated_samples()
    if sample_id >= len(samples):
        raise HTTPException(status_code=404, detail="Sample not found")
    return samples[sample_id]

@app.get("/database/export", tags=["Database"])
async def export_database():
    """Export database as JSON"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"text_database_{timestamp}.json"
    
    with open(filename, 'w') as f:
        json.dump(database.data, f, indent=2)
    
    return FileResponse(
        filename,
        media_type='application/json',
        filename=filename
    )

@app.delete("/database/clear", tags=["Database"])
async def clear_database():
    """Clear all database data"""
    database.data = {
        'texts': [],
        'generated_samples': [],
        'models': [],
        'metadata': {}
    }
    database.save_database()
    return {"message": "Database cleared successfully"}

@app.get("/stats", tags=["Analytics"])
async def get_statistics():
    """Get comprehensive statistics"""
    texts = database.get_texts()
    samples = database.get_generated_samples()
    
    # Text statistics
    total_chars = sum(len(t['content']) for t in texts)
    total_words = sum(len(t['content'].split()) for t in texts)
    
    # Model statistics
    model_types = {}
    for sample in samples:
        model_type = sample.get('model_type', 'unknown')
        model_types[model_type] = model_types.get(model_type, 0) + 1
    
    # Temperature statistics
    temperatures = [s.get('temperature', 0) for s in samples]
    avg_temp = sum(temperatures) / len(temperatures) if temperatures else 0
    
    return {
        "database": {
            "texts_count": len(texts),
            "samples_count": len(samples),
            "total_characters": total_chars,
            "total_words": total_words
        },
        "models": {
            "active_models": len(active_models),
            "model_type_usage": model_types
        },
        "generation": {
            "average_temperature": round(avg_temp, 2),
            "total_generations": len(samples)
        }
    }

if __name__ == "__main__":
    uvicorn.run(
        "fastapi_app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
