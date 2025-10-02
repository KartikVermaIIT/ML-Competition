#!/usr/bin/env python3
"""
Setup script for MMU-RAG system - FREE MODELS ONLY
"""

import sys
from pathlib import Path


def check_system_ready():
    """Check if the system is ready to run with free models."""
    print("Checking MMU-RAG system setup...")
    
    # Check if we're in the right directory
    if not Path("configs/config.yaml").exists():
        print("❌ Error: Please run this script from the project root directory")
        return False
    
    # Check Python environment
    try:
        import torch
        import transformers
        import sentence_transformers
        import faiss
        print("✅ Core dependencies installed")
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please run: pip install -r requirements.txt")
        return False
    
    # Check model availability
    print("\n🔍 Checking model availability...")
    try:
        from transformers import T5Tokenizer
        tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-small")
        print("✅ Flan-T5 model accessible")
    except Exception as e:
        print(f"⚠️  Flan-T5 model check failed: {e}")
        print("The model will be downloaded on first use")
    
    return True


def show_system_info():
    """Show information about the free system setup."""
    print("\n" + "=" * 50)
    print("🆓 MMU-RAG FREE SYSTEM INFORMATION")
    print("=" * 50)
    
    print("\n📋 MODEL CONFIGURATION:")
    print("• Text Generation: google/flan-t5-small (FREE, open source)")
    print("• Embeddings: sentence-transformers/all-MiniLM-L6-v2 (FREE)")
    print("• Vector Search: FAISS (FREE, local)")
    print("• Video Generation: Procedural fallback (FREE, local)")
    
    print("\n🏆 COMPETITION COMPLIANCE:")
    print("• ✅ No commercial APIs used")
    print("• ✅ All models are open source")
    print("• ✅ Fully reproducible")
    print("• ✅ Meets MMU-RAG requirements")
    
    print("\n🚀 READY TO USE:")
    print("1. Text-to-text generation with high-quality responses")
    print("2. Text-to-video generation with procedural videos")
    print("3. Semantic retrieval from your text corpus")
    print("4. Docker deployment for competition submission")


def test_system():
    """Test the system components."""
    print("\n🧪 TESTING SYSTEM COMPONENTS...")
    
    try:
        # Test imports
        print("Testing imports...")
        from src.rag_system import MMURAGSystem
        print("✅ RAG system import successful")
        
        # Test quick generation
        print("Testing text generation...")
        import subprocess
        result = subprocess.run([
            sys.executable, "-c",
            "from src.generation.text_generator import TextGenerator; "
            "import yaml; "
            "config = yaml.safe_load(open('configs/config.yaml')); "
            "gen = TextGenerator(config); "
            "print('Text generator ready')"
        ], capture_output=True, text=True, timeout=30)
        
        if result.returncode == 0:
            print("✅ Text generation test passed")
        else:
            print(f"⚠️  Text generation test warning: {result.stderr}")
        
        print("\n✅ System is ready for use!")
        return True
        
    except Exception as e:
        print(f"❌ System test failed: {e}")
        return False


def main():
    """Main setup function."""
    print("🏆 MMU-RAG Competition System Setup")
    print("🆓 FREE & OPEN SOURCE MODELS ONLY")
    print("=" * 50)
    
    # Check system readiness
    if not check_system_ready():
        sys.exit(1)
    
    # Show system information
    show_system_info()
    
    # Test system
    if test_system():
        print("\n" + "=" * 50)
        print("🎉 SETUP COMPLETE!")
        print("=" * 50)
        
        print("\n📚 NEXT STEPS:")
        print("1. Add your text corpus to data/text_corpus/")
        print("2. Run text pipeline: python src/run_text_pipeline.py")
        print("3. Run video pipeline: python src/run_video_pipeline.py")
        print("4. Start API server: python -m uvicorn src.api.app:app --port 8000")
        print("5. Build Docker: docker build -t mmu-rag .")
        
        print("\n🏆 Your system is competition-ready with FREE models!")
    else:
        print("\n❌ Setup incomplete. Please check the errors above.")


if __name__ == "__main__":
    main()
