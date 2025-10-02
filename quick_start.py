#!/usr/bin/env python3
"""
Quick start script for MMU-RAG system
"""

import subprocess
import sys
from pathlib import Path


def run_command(cmd, description):
    """Run a command and handle errors."""
    print(f"\n{description}...")
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed:")
        print(f"Error: {e.stderr}")
        return False


def main():
    """Main function to run quick start."""
    print("MMU-RAG System Quick Start")
    print("=" * 40)
    
    # Check if we're in the right directory
    if not Path("configs/config.yaml").exists():
        print("Error: Please run this script from the project root directory")
        sys.exit(1)
    
    # Find Python executable
    python_exe = sys.executable
    
    # Test imports
    print("\n1. Testing system imports...")
    if not run_command(f'"{python_exe}" -c "from src.rag_system import MMURAGSystem; print(\'Import successful\')"', "Import test"):
        sys.exit(1)
    
    # Test text pipeline
    print("\n2. Testing text-to-text pipeline...")
    cmd = f'"{python_exe}" src/run_text_pipeline.py --config configs/config.yaml --corpus data/text_corpus --queries data/validation/text_queries.jsonl --output outputs/demo_text_responses.jsonl --batch-size 2'
    if not run_command(cmd, "Text pipeline test"):
        print("Note: Text pipeline test failed, but this might be due to configuration")
    
    # Test video pipeline
    print("\n3. Testing text-to-video pipeline...")
    cmd = f'"{python_exe}" src/run_video_pipeline.py --config configs/config.yaml --corpus data/text_corpus --queries data/validation/video_queries.jsonl --output outputs/demo_video_responses.jsonl --batch-size 1'
    if not run_command(cmd, "Video pipeline test"):
        print("Note: Video pipeline test failed, but this might be due to configuration")
    
    # Start API server (optional)
    print("\n4. API server setup...")
    print("To start the API server, run:")
    print(f'"{python_exe}" -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000')
    print("\nThen test with:")
    print("curl http://localhost:8000/health")
    
    print("\n" + "=" * 40)
    print("Quick start completed!")
    print("\nNext steps:")
    print("1. Configure your models in configs/config.yaml")
    print("2. Add your text corpus to data/text_corpus/")
    print("3. Run the pipelines with your data")
    print("4. Build Docker image: docker build -t mmu-rag .")
    print("5. Deploy to AWS ECR for competition submission")


if __name__ == "__main__":
    main()
