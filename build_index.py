#!/usr/bin/env python3
"""
Build the knowledge base index for the MMU-RAG system.
"""

import argparse
import logging
import yaml
from pathlib import Path

# Add src to Python path
import sys
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from src.rag_system import MMURAGSystem

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def main():
    """Build the knowledge base index."""
    parser = argparse.ArgumentParser(description='Build MMU-RAG knowledge base index')
    parser.add_argument(
        '--config', 
        type=str, 
        default='configs/config.yaml',
        help='Path to configuration file'
    )
    
    args = parser.parse_args()
    
    try:
        logger.info("Initializing MMU-RAG System...")
        
        # Initialize the system with config path
        rag_system = MMURAGSystem(args.config)
        
        logger.info("Building knowledge base index...")
        
        # Load config to get corpus directory
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        
        # Build the index from text corpus
        corpus_dir = Path(config['data']['text_corpus_path'])
        rag_system.retriever.build_index(str(corpus_dir))
        
        logger.info("Index built successfully!")
        logger.info(f"Index cached in: {config['system']['cache_dir']}")
        
    except Exception as e:
        logger.error(f"Error building index: {str(e)}")
        raise e


if __name__ == "__main__":
    main()
