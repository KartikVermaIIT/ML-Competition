#!/bin/bash

# Build script for MMU-RAG Docker image

set -e

echo "Building MMU-RAG Docker image..."

# Build the image
docker build --platform linux/amd64 -t mmu-rag:latest .

echo "Build completed successfully!"
echo ""
echo "To run the container locally:"
echo "  docker run -p 8000:8000 --gpus all mmu-rag:latest"
echo ""
echo "To test the API:"
echo "  curl http://localhost:8000/health"
