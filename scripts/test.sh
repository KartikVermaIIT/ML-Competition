#!/bin/bash

# Test script for validating the MMU-RAG system

set -e

echo "Testing MMU-RAG System..."

# Check if config exists
if [ ! -f "configs/config.yaml" ]; then
    echo "Error: Configuration file not found. Please ensure configs/config.yaml exists."
    exit 1
fi

# Create sample data if it doesn't exist
if [ ! -d "data/text_corpus" ]; then
    echo "Creating sample corpus..."
    mkdir -p data/text_corpus
    
    cat > data/text_corpus/sample.txt << EOF
Artificial Intelligence (AI) is a branch of computer science that aims to create intelligent machines. Machine learning is a subset of AI that enables computers to learn and improve from experience without being explicitly programmed.

Natural Language Processing (NLP) is a field of AI that focuses on the interaction between computers and humans using natural language. It involves developing algorithms and models that can understand, interpret, and generate human language.

Computer vision is another important area of AI that deals with enabling machines to interpret and understand visual information from the world. This includes tasks like image recognition, object detection, and scene understanding.

Deep learning is a subset of machine learning that uses artificial neural networks with multiple layers to model and understand complex patterns in data. It has been particularly successful in areas like image recognition, speech recognition, and natural language processing.

Robotics combines AI with mechanical engineering to create autonomous systems that can perceive their environment and take actions to achieve specific goals. Modern robots use various AI techniques including computer vision, path planning, and decision making algorithms.
EOF
    
    echo "Sample corpus created in data/text_corpus/"
fi

# Create sample validation queries
if [ ! -f "data/validation/text_queries.jsonl" ]; then
    echo "Creating sample validation queries..."
    mkdir -p data/validation
    
    cat > data/validation/text_queries.jsonl << EOF
{"query_id": "test_001", "query": "What is artificial intelligence?"}
{"query_id": "test_002", "query": "Explain machine learning and its relationship to AI"}
{"query_id": "test_003", "query": "What are the main applications of computer vision?"}
EOF
    
    cat > data/validation/video_queries.jsonl << EOF
{"query_id": "video_001", "query": "Show me how neural networks work"}
{"query_id": "video_002", "query": "Demonstrate the concept of deep learning"}
EOF
    
    echo "Sample validation queries created"
fi

# Test text pipeline
echo ""
echo "Testing text-to-text pipeline..."
python src/run_text_pipeline.py \
    --config configs/config.yaml \
    --corpus data/text_corpus \
    --queries data/validation/text_queries.jsonl \
    --output outputs/test_text_responses.jsonl \
    --batch-size 2

if [ -f "outputs/test_text_responses.jsonl" ]; then
    echo "✓ Text pipeline test passed"
    echo "Sample output:"
    head -n 1 outputs/test_text_responses.jsonl
else
    echo "✗ Text pipeline test failed"
    exit 1
fi

# Test video pipeline (if enabled)
echo ""
echo "Testing text-to-video pipeline..."
python src/run_video_pipeline.py \
    --config configs/config.yaml \
    --corpus data/text_corpus \
    --queries data/validation/video_queries.jsonl \
    --output outputs/test_video_responses.jsonl \
    --batch-size 1

if [ -f "outputs/test_video_responses.jsonl" ]; then
    echo "✓ Video pipeline test passed"
    echo "Sample output:"
    head -n 1 outputs/test_video_responses.jsonl
    
    # Check if videos were generated
    if [ -d "outputs/generated_videos" ] && [ "$(ls -A outputs/generated_videos)" ]; then
        echo "✓ Video files generated:"
        ls -la outputs/generated_videos/
    fi
else
    echo "✗ Video pipeline test failed"
fi

echo ""
echo "Testing completed!"
echo ""
echo "Generated files:"
echo "- Text responses: outputs/test_text_responses.jsonl"
echo "- Video responses: outputs/test_video_responses.jsonl"
echo "- Video files: outputs/generated_videos/"
