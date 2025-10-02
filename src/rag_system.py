"""
Core RAG System Implementation for MMU-RAG Competition
"""

import logging
import yaml
import torch
from pathlib import Path
from typing import Dict, List, Optional, Union

from .retrieval.retriever import UnifiedRetriever
from .generation.text_generator import TextGenerator
from .generation.video_generator import VideoGenerator
from .models.embeddings import EmbeddingModel

logger = logging.getLogger(__name__)


class MMURAGSystem:
    """
    Main RAG system that handles both text-to-text and text-to-video generation.
    """
    
    def __init__(self, config_path: str):
        """Initialize the RAG system with configuration."""
        self.config = self._load_config(config_path)
        self.device = self._setup_device()
        
        # Initialize components
        self.embedding_model = EmbeddingModel(self.config['models']['embedding_model'])
        self.retriever = UnifiedRetriever(self.config, self.embedding_model)
        self.text_generator = TextGenerator(self.config)
        self.video_generator = VideoGenerator(self.config)
        
        logger.info("MMU-RAG System initialized successfully")
    
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _setup_device(self) -> torch.device:
        """Setup compute device."""
        device_config = self.config['system']['device']
        
        if device_config == 'auto':
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            device = torch.device(device_config)
        
        logger.info(f"Using device: {device}")
        return device
    
    def generate_text_response(self, query: str, query_id: Optional[str] = None) -> Dict:
        """
        Generate text response for a given query.
        
        Args:
            query: Input query string
            query_id: Optional query identifier
            
        Returns:
            Dictionary containing response and metadata
        """
        try:
            # Retrieve relevant context
            retrieved_docs = self.retriever.retrieve(query, mode='text')
            
            # Generate response
            response = self.text_generator.generate(
                query=query,
                context=retrieved_docs
            )
            
            result = {
                'query_id': query_id,
                'generated_response': response,
                'retrieved_docs': len(retrieved_docs),
                'metadata': {
                    'model': self.config['models']['text_generation']['model_name'],
                    'retrieval_method': self.config['retrieval']['vector_db']
                }
            }
            
            logger.info(f"Generated text response for query: {query[:50]}...")
            return result
            
        except Exception as e:
            logger.error(f"Error generating text response: {str(e)}")
            return {
                'query_id': query_id,
                'generated_response': f"Error: {str(e)}",
                'error': True
            }
    
    def generate_video_response(self, query: str, query_id: Optional[str] = None) -> Dict:
        """
        Generate video response for a given query.
        
        Args:
            query: Input query string
            query_id: Optional query identifier
            
        Returns:
            Dictionary containing video path and metadata
        """
        try:
            # Retrieve relevant context
            retrieved_docs = self.retriever.retrieve(query, mode='video')
            
            # Generate video
            video_path = self.video_generator.generate(
                query=query,
                context=retrieved_docs,
                query_id=query_id
            )
            
            result = {
                'query_id': query_id,
                'generated_video_fname': Path(video_path).name,
                'video_path': video_path,
                'retrieved_docs': len(retrieved_docs),
                'metadata': {
                    'model': self.config['models']['video_generation']['model_name'],
                    'retrieval_method': self.config['retrieval']['vector_db']
                }
            }
            
            logger.info(f"Generated video response for query: {query[:50]}...")
            return result
            
        except Exception as e:
            logger.error(f"Error generating video response: {str(e)}")
            return {
                'query_id': query_id,
                'error': True,
                'message': str(e)
            }
    
    def process_batch_text(self, queries: List[Dict]) -> List[Dict]:
        """Process multiple text queries in batch."""
        results = []
        for query_data in queries:
            # Handle both 'query_id' and 'iid' field names
            query_id = query_data.get('query_id') or query_data.get('iid')
            result = self.generate_text_response(
                query=query_data['query'],
                query_id=query_id
            )
            results.append(result)
        return results
    
    def process_batch_video(self, queries: List[Dict]) -> List[Dict]:
        """Process multiple video queries in batch."""
        results = []
        for query_data in queries:
            # Handle both 'query_id' and 'iid' field names
            query_id = query_data.get('query_id') or query_data.get('iid')
            result = self.generate_video_response(
                query=query_data['query'],
                query_id=query_id
            )
            results.append(result)
        return results
    
    def setup_data_index(self, corpus_path: str):
        """Setup and index the data corpus."""
        logger.info(f"Setting up data index from: {corpus_path}")
        self.retriever.build_index(corpus_path)
        logger.info("Data index setup completed")
    
    def get_system_info(self) -> Dict:
        """Get system information and configuration."""
        return {
            'system_type': 'MMU-RAG',
            'tracks': ['text-to-text', 'text-to-video'],
            'models': {
                'embedding': self.config['models']['embedding_model'],
                'text_generation': self.config['models']['text_generation']['model_name'],
                'video_generation': self.config['models']['video_generation']['model_name']
            },
            'device': str(self.device),
            'version': '1.0.0'
        }
