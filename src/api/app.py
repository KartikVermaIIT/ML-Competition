"""
FastAPI application for live evaluation in RAG-Arena.
"""

import logging
import asyncio
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import uvicorn

from ..rag_system import MMURAGSystem

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="MMU-RAG System API",
    description="API for MMU-RAG competition submission",
    version="1.0.0"
)

# Global system instance
rag_system: Optional[MMURAGSystem] = None


class TextQuery(BaseModel):
    """Request model for text queries."""
    query: str
    query_id: Optional[str] = None
    max_length: Optional[int] = None


class VideoQuery(BaseModel):
    """Request model for video queries."""
    query: str
    query_id: Optional[str] = None


class TextResponse(BaseModel):
    """Response model for text generation."""
    query_id: Optional[str]
    generated_response: str
    metadata: Dict


class VideoResponse(BaseModel):
    """Response model for video generation."""
    query_id: Optional[str]
    generated_video_fname: str
    video_url: Optional[str] = None
    metadata: Dict


class SystemInfo(BaseModel):
    """System information model."""
    system_type: str
    tracks: List[str]
    models: Dict
    device: str
    version: str


@app.on_event("startup")
async def startup_event():
    """Initialize the RAG system on startup."""
    global rag_system
    
    try:
        logger.info("Initializing MMU-RAG System...")
        
        # Load configuration
        config_path = Path("configs/config.yaml")
        if not config_path.exists():
            raise FileNotFoundError("Configuration file not found")
        
        # Initialize system
        rag_system = MMURAGSystem(str(config_path))
        
        # Setup data index if corpus exists
        corpus_path = Path("data/text_corpus")
        if corpus_path.exists():
            logger.info("Setting up data index...")
            rag_system.setup_data_index(str(corpus_path))
        
        logger.info("MMU-RAG System ready for requests")
        
    except Exception as e:
        logger.error(f"Failed to initialize system: {str(e)}")
        raise e


@app.get("/", response_model=Dict)
async def root():
    """Root endpoint."""
    return {
        "message": "MMU-RAG System API",
        "status": "running",
        "version": "1.0.0"
    }


@app.get("/health", response_model=Dict)
async def health_check():
    """Health check endpoint."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    return {
        "status": "healthy",
        "system_ready": True
    }


@app.get("/info", response_model=SystemInfo)
async def get_system_info():
    """Get system information."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    info = rag_system.get_system_info()
    return SystemInfo(**info)


@app.post("/generate/text", response_model=TextResponse)
async def generate_text(request: TextQuery):
    """
    Generate text response for a query.
    
    This endpoint is used for Track A: Text-to-Text generation.
    """
    if rag_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        logger.info(f"Processing text query: {request.query_id}")
        
        # Generate response
        result = rag_system.generate_text_response(
            query=request.query,
            query_id=request.query_id
        )
        
        if result.get('error'):
            raise HTTPException(status_code=500, detail=result['generated_response'])
        
        return TextResponse(
            query_id=result['query_id'],
            generated_response=result['generated_response'],
            metadata=result.get('metadata', {})
        )
        
    except Exception as e:
        logger.error(f"Error processing text query: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate/video", response_model=VideoResponse)
async def generate_video(request: VideoQuery):
    """
    Generate video response for a query.
    
    This endpoint is used for Track B: Text-to-Video generation.
    """
    if rag_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        logger.info(f"Processing video query: {request.query_id}")
        
        # Generate response
        result = rag_system.generate_video_response(
            query=request.query,
            query_id=request.query_id
        )
        
        if result.get('error'):
            raise HTTPException(status_code=500, detail=result['message'])
        
        # Create video URL (for serving the video)
        video_filename = result['generated_video_fname']
        video_url = f"/videos/{video_filename}"
        
        return VideoResponse(
            query_id=result['query_id'],
            generated_video_fname=video_filename,
            video_url=video_url,
            metadata=result.get('metadata', {})
        )
        
    except Exception as e:
        logger.error(f"Error processing video query: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate/batch/text", response_model=List[TextResponse])
async def generate_batch_text(requests: List[TextQuery]):
    """Generate text responses for multiple queries."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        logger.info(f"Processing batch of {len(requests)} text queries")
        
        # Convert to system format
        queries = [
            {"query": req.query, "query_id": req.query_id}
            for req in requests
        ]
        
        # Process batch
        results = rag_system.process_batch_text(queries)
        
        # Convert to response format
        responses = []
        for result in results:
            if not result.get('error'):
                responses.append(TextResponse(
                    query_id=result['query_id'],
                    generated_response=result['generated_response'],
                    metadata=result.get('metadata', {})
                ))
        
        return responses
        
    except Exception as e:
        logger.error(f"Error processing batch text queries: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate/batch/video", response_model=List[VideoResponse])
async def generate_batch_video(requests: List[VideoQuery]):
    """Generate video responses for multiple queries."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        logger.info(f"Processing batch of {len(requests)} video queries")
        
        # Convert to system format
        queries = [
            {"query": req.query, "query_id": req.query_id}
            for req in requests
        ]
        
        # Process batch
        results = rag_system.process_batch_video(queries)
        
        # Convert to response format
        responses = []
        for result in results:
            if not result.get('error'):
                video_filename = result['generated_video_fname']
                video_url = f"/videos/{video_filename}"
                
                responses.append(VideoResponse(
                    query_id=result['query_id'],
                    generated_video_fname=video_filename,
                    video_url=video_url,
                    metadata=result.get('metadata', {})
                ))
        
        return responses
        
    except Exception as e:
        logger.error(f"Error processing batch video queries: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# Static file serving for videos
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os

@app.get("/videos/{filename}")
async def serve_video(filename: str):
    """Serve generated video files."""
    video_path = Path("outputs/generated_videos") / filename
    
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video file not found")
    
    return FileResponse(
        path=str(video_path),
        media_type="video/mp4",
        filename=filename
    )


if __name__ == "__main__":
    # Run the server
    uvicorn.run(
        "api.app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1
    )
