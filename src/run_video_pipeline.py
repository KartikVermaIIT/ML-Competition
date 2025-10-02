"""
Main script to run text-to-video RAG pipeline for validation.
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
        for line in f:
            query_data = json.loads(line.strip())
            queries.append(query_data)
    return queries


def save_results(results: List[Dict], output_path: str):
    """Save results to JSONL file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        for result in results:
            if not result.get('error'):
                # Format for competition submission
                output_data = {
                    "query_id": result['query_id'],
                    "generated_video_fname": result['generated_video_fname']
                }
                f.write(json.dumps(output_data) + '\n')


def main():
    parser = argparse.ArgumentParser(description='Run MMU-RAG Text-to-Video Pipeline')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--queries', type=str,
                       help='Path to validation queries file')
    parser.add_argument('--corpus', type=str,
                       help='Path to text corpus directory')
    parser.add_argument('--output', type=str, default='outputs/video_responses.jsonl',
                       help='Output file for results')
    parser.add_argument('--batch-size', type=int, default=4,
                       help='Batch size for processing (smaller for video)')
    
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
            queries_path = rag_system.config['data']['validation_queries']['text_to_video']
        
        if not Path(queries_path).exists():
            logger.error(f"Validation queries file not found: {queries_path}")
            return
        
        logger.info(f"Loading validation queries from: {queries_path}")
        queries = load_validation_queries(queries_path)
        logger.info(f"Loaded {len(queries)} queries")
        
        # Process queries
        logger.info("Processing video queries...")
        results = []
        
        # Process individually (video generation is resource intensive)
        for i, query in enumerate(tqdm(queries, desc="Generating videos")):
            try:
                result = rag_system.generate_video_response(
                    query=query['query'],
                    query_id=query.get('query_id')
                )
                results.append(result)
                
                # Log progress
                if (i + 1) % 10 == 0:
                    logger.info(f"Processed {i + 1}/{len(queries)} queries")
                    
            except Exception as e:
                logger.error(f"Error processing query {query.get('query_id', i)}: {str(e)}")
                results.append({
                    'query_id': query.get('query_id'),
                    'error': True,
                    'message': str(e)
                })
        
        # Save results
        output_path = args.output
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving results to: {output_path}")
        save_results(results, output_path)
        
        # Print summary
        successful_results = [r for r in results if not r.get('error')]
        logger.info(f"Completed video processing:")
        logger.info(f"  Total queries: {len(queries)}")
        logger.info(f"  Successful: {len(successful_results)}")
        logger.info(f"  Failed: {len(results) - len(successful_results)}")
        logger.info(f"  Results saved to: {output_path}")
        
        # List generated video files
        video_dir = Path(rag_system.config['evaluation']['output_dir']) / \
                   rag_system.config['evaluation']['static_eval']['video_folder']
        
        if video_dir.exists():
            video_files = list(video_dir.glob('*.mp4'))
            logger.info(f"  Generated {len(video_files)} video files in: {video_dir}")
        
    except Exception as e:
        logger.error(f"Error in video pipeline: {str(e)}")
        raise e


if __name__ == "__main__":
    main()
