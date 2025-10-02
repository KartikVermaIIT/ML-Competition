"""
MMU-RAG Competition Submission Package

A comprehensive Retrieval-Augmented Generation system for both text-to-text 
and text-to-video generation tracks.
"""

__version__ = "1.0.0"
__author__ = "MMU-RAG Team"

from .rag_system import MMURAGSystem
from .models import EmbeddingModel
from .retrieval import UnifiedRetriever
from .generation import TextGenerator, VideoGenerator
from .evaluation import RAGEvaluator

__all__ = [
    'MMURAGSystem',
    'EmbeddingModel', 
    'UnifiedRetriever',
    'TextGenerator',
    'VideoGenerator',
    'RAGEvaluator'
]
