"""
Unified retriever supporting multiple vector databases and retrieval strategies.
"""

import logging
import json
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Union
import faiss
from tqdm import tqdm

logger = logging.getLogger(__name__)


class UnifiedRetriever:
    """
    Unified retriever that supports multiple vector databases and retrieval methods.
    """
    
    def __init__(self, config: Dict, embedding_model):
        """
        Initialize the retriever.
        
        Args:
            config: System configuration
            embedding_model: Embedding model instance
        """
        self.config = config
        self.embedding_model = embedding_model
        self.retrieval_config = config['retrieval']
        
        # Initialize vector database
        self.vector_db_type = self.retrieval_config['vector_db']
        self.index = None
        self.documents = []
        self.document_embeddings = None
        
        # Setup storage paths
        self.cache_dir = Path(config['system']['cache_dir'])
        self.cache_dir.mkdir(exist_ok=True)
        
        # Try to load existing index
        self._try_load_cached_index()
        
        logger.info(f"Initialized retriever with {self.vector_db_type} backend")
    
    def _try_load_cached_index(self):
        """Try to load cached index and documents."""
        index_path = self.cache_dir / "faiss_index.bin"
        embeddings_path = self.cache_dir / "document_embeddings.pkl"
        documents_path = self.cache_dir / "documents.pkl"
        
        if all(p.exists() for p in [index_path, embeddings_path, documents_path]):
            try:
                # Load index
                if self.vector_db_type == 'faiss':
                    self.index = faiss.read_index(str(index_path))
                
                # Load embeddings
                with open(embeddings_path, 'rb') as f:
                    self.document_embeddings = pickle.load(f)
                
                # Load documents
                with open(documents_path, 'rb') as f:
                    self.documents = pickle.load(f)
                
                logger.info(f"Loaded cached index with {len(self.documents)} documents")
                return True
            except Exception as e:
                logger.warning(f"Failed to load cached index: {e}")
                return False
        return False
    
    def build_index(self, corpus_path: str):
        """
        Build vector index from corpus.
        
        Args:
            corpus_path: Path to text corpus directory or file
        """
        logger.info(f"Building index from corpus: {corpus_path}")
        
        # Load documents
        self.documents = self._load_documents(corpus_path)
        logger.info(f"Loaded {len(self.documents)} documents")
        
        # Check for cached embeddings
        cache_path = self.cache_dir / "document_embeddings.pkl"
        if cache_path.exists():
            logger.info("Loading cached embeddings")
            with open(cache_path, 'rb') as f:
                self.document_embeddings = pickle.load(f)
        else:
            # Generate embeddings
            logger.info("Generating document embeddings")
            texts = [doc['text'] for doc in self.documents]
            self.document_embeddings = self.embedding_model.encode(texts)
            
            # Cache embeddings
            with open(cache_path, 'wb') as f:
                pickle.dump(self.document_embeddings, f)
        
        # Build vector index
        self._build_vector_index()
        
        # Cache documents for faster loading
        documents_path = self.cache_dir / "documents.pkl"
        with open(documents_path, 'wb') as f:
            pickle.dump(self.documents, f)
        
        logger.info("Index building completed")
    
    def _load_documents(self, corpus_path: str) -> List[Dict]:
        """Load documents from corpus path."""
        corpus_path = Path(corpus_path)
        documents = []
        
        if corpus_path.is_file():
            # Single file (e.g., JSONL)
            if corpus_path.suffix == '.jsonl':
                with open(corpus_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        doc = json.loads(line)
                        documents.append(doc)
            elif corpus_path.suffix == '.txt':
                with open(corpus_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                    # Split into chunks
                    chunks = self._chunk_text(text)
                    for i, chunk in enumerate(chunks):
                        documents.append({
                            'id': f"chunk_{i}",
                            'text': chunk,
                            'source': str(corpus_path)
                        })
        else:
            # Directory of files
            for file_path in corpus_path.rglob('*.txt'):
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                    chunks = self._chunk_text(text)
                    for i, chunk in enumerate(chunks):
                        documents.append({
                            'id': f"{file_path.stem}_chunk_{i}",
                            'text': chunk,
                            'source': str(file_path)
                        })
        
        return documents
    
    def _chunk_text(self, text: str) -> List[str]:
        """Split text into chunks."""
        chunk_size = self.retrieval_config['chunk_size']
        chunk_overlap = self.retrieval_config['chunk_overlap']
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            
            # Try to break at sentence boundary
            if end < len(text):
                last_period = chunk.rfind('.')
                last_newline = chunk.rfind('\n')
                break_point = max(last_period, last_newline)
                
                if break_point > start + chunk_size // 2:
                    chunk = text[start:start + break_point + 1]
                    end = start + break_point + 1
            
            chunks.append(chunk.strip())
            start = end - chunk_overlap
            
            if start >= len(text):
                break
        
        return [chunk for chunk in chunks if len(chunk.strip()) > 0]
    
    def _build_vector_index(self):
        """Build the vector index based on configured backend."""
        if self.vector_db_type == 'faiss':
            self._build_faiss_index()
        elif self.vector_db_type == 'chromadb':
            self._build_chromadb_index()
        else:
            raise ValueError(f"Unsupported vector database: {self.vector_db_type}")
    
    def _build_faiss_index(self):
        """Build FAISS index."""
        dimension = self.document_embeddings.shape[1]
        num_docs = self.document_embeddings.shape[0]
        
        # Choose index type
        index_type = self.retrieval_config.get('index_type', 'IVFFlat')
        
        # For small datasets, use flat index instead of IVF
        if num_docs < 1000 or index_type == 'Flat':
            self.index = faiss.IndexFlatL2(dimension)
            logger.info(f"Using flat index for {num_docs} documents")
        else:
            # Use IVF for larger datasets
            nlist = min(self.retrieval_config.get('nlist', 100), num_docs // 10)
            nlist = max(nlist, 1)  # Ensure at least 1 cluster
            
            quantizer = faiss.IndexFlatL2(dimension)
            self.index = faiss.IndexIVFFlat(quantizer, dimension, nlist)
            
            # Train the index
            self.index.train(self.document_embeddings.astype('float32'))
            logger.info(f"Using IVF index with {nlist} clusters for {num_docs} documents")
        
        # Add vectors to index
        self.index.add(self.document_embeddings.astype('float32'))
        
        # Save index
        index_path = self.cache_dir / "faiss_index.bin"
        faiss.write_index(self.index, str(index_path))
        
        logger.info(f"Built FAISS index with {self.index.ntotal} vectors")
    
    def _build_chromadb_index(self):
        """Build ChromaDB index (placeholder)."""
        # Implementation for ChromaDB would go here
        logger.warning("ChromaDB implementation not yet available")
    
    def retrieve(self, query: str, mode: str = 'text', top_k: Optional[int] = None) -> List[Dict]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Query string
            mode: Retrieval mode ('text' or 'video')
            top_k: Number of documents to retrieve
            
        Returns:
            List of retrieved documents with scores
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        top_k = top_k or self.retrieval_config['top_k']
        
        # Encode query
        query_embedding = self.embedding_model.encode([query])
        
        # Search index
        if self.vector_db_type == 'faiss':
            scores, indices = self.index.search(
                query_embedding.astype('float32'), 
                top_k
            )
            
            retrieved_docs = []
            for score, idx in zip(scores[0], indices[0]):
                if idx >= 0:  # Valid index
                    doc = self.documents[idx].copy()
                    doc['score'] = float(score)
                    doc['relevance'] = 1.0 / (1.0 + score)  # Convert distance to similarity
                    retrieved_docs.append(doc)
        
        # Filter by similarity threshold
        threshold = self.retrieval_config['similarity_threshold']
        retrieved_docs = [
            doc for doc in retrieved_docs 
            if doc['relevance'] >= threshold
        ]
        
        logger.info(f"Retrieved {len(retrieved_docs)} relevant documents for query")
        return retrieved_docs
    
    def get_stats(self) -> Dict:
        """Get retriever statistics."""
        return {
            'total_documents': len(self.documents),
            'vector_db_type': self.vector_db_type,
            'embedding_dimension': self.document_embeddings.shape[1] if self.document_embeddings is not None else 0,
            'index_trained': self.index is not None
        }
