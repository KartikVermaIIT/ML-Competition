"""
Evaluation utilities for the MMU-RAG system.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class RAGEvaluator:
    """
    Evaluation utilities for RAG system performance.
    """
    
    def __init__(self, embedding_model=None):
        """Initialize evaluator with optional embedding model for semantic metrics."""
        self.embedding_model = embedding_model
    
    def evaluate_text_responses(self, responses_file: str, ground_truth_file: Optional[str] = None) -> Dict:
        """
        Evaluate text responses.
        
        Args:
            responses_file: Path to generated responses JSONL file
            ground_truth_file: Optional path to ground truth responses
            
        Returns:
            Dictionary of evaluation metrics
        """
        # Load responses
        responses = self._load_jsonl(responses_file)
        
        metrics = {
            'total_responses': len(responses),
            'avg_response_length': self._calculate_avg_length(responses),
            'response_length_stats': self._calculate_length_stats(responses)
        }
        
        # If ground truth is available, calculate additional metrics
        if ground_truth_file and Path(ground_truth_file).exists():
            ground_truth = self._load_jsonl(ground_truth_file)
            metrics.update(self._compare_with_ground_truth(responses, ground_truth))
        
        return metrics
    
    def evaluate_video_responses(self, responses_file: str, video_dir: str) -> Dict:
        """
        Evaluate video responses.
        
        Args:
            responses_file: Path to video responses JSONL file
            video_dir: Directory containing generated videos
            
        Returns:
            Dictionary of evaluation metrics
        """
        responses = self._load_jsonl(responses_file)
        video_path = Path(video_dir)
        
        # Check video file existence
        existing_videos = 0
        video_sizes = []
        
        for response in responses:
            video_fname = response.get('generated_video_fname')
            if video_fname:
                video_file = video_path / video_fname
                if video_file.exists():
                    existing_videos += 1
                    video_sizes.append(video_file.stat().st_size)
        
        metrics = {
            'total_video_responses': len(responses),
            'existing_videos': existing_videos,
            'video_generation_rate': existing_videos / len(responses) if responses else 0,
            'avg_video_size_mb': np.mean(video_sizes) / (1024 * 1024) if video_sizes else 0,
            'video_size_stats': {
                'min_mb': min(video_sizes) / (1024 * 1024) if video_sizes else 0,
                'max_mb': max(video_sizes) / (1024 * 1024) if video_sizes else 0,
                'std_mb': np.std(video_sizes) / (1024 * 1024) if video_sizes else 0
            }
        }
        
        return metrics
    
    def _load_jsonl(self, file_path: str) -> List[Dict]:
        """Load data from JSONL file."""
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line.strip()))
        return data
    
    def _calculate_avg_length(self, responses: List[Dict]) -> float:
        """Calculate average response length."""
        lengths = []
        for response in responses:
            text = response.get('generated_response', '')
            lengths.append(len(text.split()))
        return np.mean(lengths) if lengths else 0
    
    def _calculate_length_stats(self, responses: List[Dict]) -> Dict:
        """Calculate response length statistics."""
        lengths = []
        for response in responses:
            text = response.get('generated_response', '')
            lengths.append(len(text.split()))
        
        if not lengths:
            return {'min': 0, 'max': 0, 'std': 0, 'median': 0}
        
        return {
            'min': min(lengths),
            'max': max(lengths),
            'std': np.std(lengths),
            'median': np.median(lengths)
        }
    
    def _compare_with_ground_truth(self, responses: List[Dict], ground_truth: List[Dict]) -> Dict:
        """Compare responses with ground truth."""
        # Create lookup for ground truth
        gt_lookup = {item['query_id']: item for item in ground_truth}
        
        # Calculate semantic similarity if embedding model is available
        if self.embedding_model:
            similarities = []
            for response in responses:
                query_id = response['query_id']
                if query_id in gt_lookup:
                    pred_text = response['generated_response']
                    true_text = gt_lookup[query_id]['generated_response']
                    
                    # Calculate semantic similarity
                    pred_emb = self.embedding_model.encode([pred_text])
                    true_emb = self.embedding_model.encode([true_text])
                    sim = cosine_similarity(pred_emb, true_emb)[0][0]
                    similarities.append(sim)
            
            return {
                'semantic_similarity': {
                    'mean': np.mean(similarities) if similarities else 0,
                    'std': np.std(similarities) if similarities else 0,
                    'min': min(similarities) if similarities else 0,
                    'max': max(similarities) if similarities else 0
                },
                'matched_responses': len(similarities),
                'total_ground_truth': len(ground_truth)
            }
        
        return {
            'matched_responses': len([r for r in responses if r['query_id'] in gt_lookup]),
            'total_ground_truth': len(ground_truth)
        }
    
    def generate_report(self, text_responses_file: str, video_responses_file: str, 
                       video_dir: str, output_file: str):
        """Generate comprehensive evaluation report."""
        report = {
            'evaluation_timestamp': str(Path().cwd()),
            'text_evaluation': {},
            'video_evaluation': {},
            'summary': {}
        }
        
        # Evaluate text responses
        if Path(text_responses_file).exists():
            logger.info("Evaluating text responses...")
            report['text_evaluation'] = self.evaluate_text_responses(text_responses_file)
        
        # Evaluate video responses
        if Path(video_responses_file).exists():
            logger.info("Evaluating video responses...")
            report['video_evaluation'] = self.evaluate_video_responses(video_responses_file, video_dir)
        
        # Generate summary
        report['summary'] = {
            'total_text_responses': report['text_evaluation'].get('total_responses', 0),
            'total_video_responses': report['video_evaluation'].get('total_video_responses', 0),
            'video_generation_success_rate': report['video_evaluation'].get('video_generation_rate', 0),
            'avg_text_length_words': report['text_evaluation'].get('avg_response_length', 0)
        }
        
        # Save report
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Evaluation report saved to: {output_file}")
        return report


def main():
    """Main evaluation script."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate MMU-RAG system outputs')
    parser.add_argument('--text-responses', type=str, default='outputs/text_responses.jsonl',
                       help='Path to text responses file')
    parser.add_argument('--video-responses', type=str, default='outputs/video_responses.jsonl',
                       help='Path to video responses file')
    parser.add_argument('--video-dir', type=str, default='outputs/generated_videos',
                       help='Directory containing generated videos')
    parser.add_argument('--output', type=str, default='outputs/evaluation_report.json',
                       help='Output file for evaluation report')
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = RAGEvaluator()
    
    # Generate report
    report = evaluator.generate_report(
        text_responses_file=args.text_responses,
        video_responses_file=args.video_responses,
        video_dir=args.video_dir,
        output_file=args.output
    )
    
    # Print summary
    print("\n=== Evaluation Summary ===")
    print(f"Text responses: {report['summary']['total_text_responses']}")
    print(f"Video responses: {report['summary']['total_video_responses']}")
    print(f"Video generation success rate: {report['summary']['video_generation_success_rate']:.2%}")
    print(f"Average text length: {report['summary']['avg_text_length_words']:.1f} words")


if __name__ == "__main__":
    main()
