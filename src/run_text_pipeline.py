"""
Main script to run text-to-text RAG pipeline for validation.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.rag_system import MMURAGSystem

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_validation_queries(file_path: str) -> List[Dict]:
    """Load validation queries from JSONL file."""
    queries = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:  # Skip empty lines
                continue
            try:
                query_data = json.loads(line)
                queries.append(query_data)
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse line {line_num}: {e}")
                continue
    return queries


def save_results(results: List[Dict], output_path: str):
    """Save results to JSONL file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        for result in results:
            # Format for competition submission
            output_data = {
                "query_id": result['query_id'],
                "generated_response": result['generated_response']
            }
            f.write(json.dumps(output_data) + '\n')


def main():
    parser = argparse.ArgumentParser(description='Run MMU-RAG Text-to-Text Pipeline')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--queries', type=str, 
                       help='Path to validation queries file')
    parser.add_argument('--corpus', type=str,
                       help='Path to text corpus directory')
    parser.add_argument('--output', type=str, default='outputs/text_responses.jsonl',
                       help='Output file for results')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch size for processing')
    
    args = parser.parse_args()
    
    try:
        # Initialize RAG system
        logger.info("Initializing MMU-RAG System...")
        rag_system = MMURAGSystem(args.config)
        
        # Setup data index
        if args.corpus:
            logger.info(f"Setting up data index from: {args.corpus}")
            rag_system.setup_data_index(args.corpus)
        
        # Load validation queries
        if args.queries:
            queries_path = args.queries
        else:
            # Use default from config
            queries_path = rag_system.config['data']['validation_queries']['text_to_text']
        
        if not Path(queries_path).exists():
            logger.error(f"Validation queries file not found: {queries_path}")
            return
        
        logger.info(f"Loading validation queries from: {queries_path}")
        queries = load_validation_queries(queries_path)
        logger.info(f"Loaded {len(queries)} queries")
        
        # Process queries
        logger.info("Processing queries...")
        results = []
        
        # Process in batches
        batch_size = args.batch_size
        for i in tqdm(range(0, len(queries), batch_size), desc="Processing batches"):
            batch = queries[i:i + batch_size]
            batch_results = rag_system.process_batch_text(batch)
            results.extend(batch_results)
        
        # Save results
        output_path = args.output
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving results to: {output_path}")
        save_results(results, output_path)
        
        # Print summary
        successful_results = [r for r in results if not r.get('error')]
        logger.info(f"Completed processing:")
        logger.info(f"  Total queries: {len(queries)}")
        logger.info(f"  Successful: {len(successful_results)}")
        logger.info(f"  Failed: {len(results) - len(successful_results)}")
        logger.info(f"  Results saved to: {output_path}")
        
    except Exception as e:
        logger.error(f"Error in text pipeline: {str(e)}")
        raise e


if __name__ == "__main__":
    main()
