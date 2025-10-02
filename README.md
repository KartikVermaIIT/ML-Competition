# MMU-RAG Competition Submission

A comprehensive Retrieval-Augmented Generation (RAG) system for the MMU-RAG competition, supporting both text-to-text and text-to-video tracks.

## Project Overview

This project implements a state-of-the-art RAG system that can:
- Retrieve relevant information from text corpora
- Generate high-quality text responses (Track A)
- Generate contextual video responses (Track B)
- Support both live evaluation via RAG-Arena and static validation

## Features

- **🆓 Completely Free & Open Source**: Uses only free models - NO commercial APIs required
- **🏆 Competition Compliant**: Meets all MMU-RAG requirements, no commercial API-only systems
- **🧠 Smart Text Generation**: Uses Google's Flan-T5 for high-quality Q&A responses
- **🎥 Multi-modal RAG Pipeline**: Supports both text and video generation
- **🔍 Advanced Retrieval**: Implements semantic search with embedding-based retrieval
- **🐳 Docker Deployment**: Ready for AWS ECR deployment with <20GB image size
- **📊 Evaluation Ready**: Supports both live and static evaluation formats

## Model Details

### Text Generation
- **Primary**: `google/flan-t5-small` - Excellent for Q&A, completely free
- **Alternative**: `google/flan-t5-base` - Larger, better quality responses
- **Fallback**: `microsoft/DialoGPT-medium` - Conversational AI

### Retrieval
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **Vector Store**: FAISS (with automatic small dataset handling)
- **Semantic Search**: Cosine similarity with configurable thresholds

### Video Generation
- **Primary**: Stable Video Diffusion (when available)
- **Fallback**: Procedural video generation with context visualization

## Project Structure

```
├── src/
│   ├── models/           # Model implementations
│   ├── retrieval/        # Retrieval components
│   ├── generation/       # Generation components
│   ├── evaluation/       # Evaluation utilities
│   └── api/             # API endpoints for live evaluation
├── data/                # Data and corpora
├── configs/             # Configuration files
├── docker/              # Docker-related files
├── scripts/             # Utility scripts
├── tests/               # Test files
└── requirements.txt     # Python dependencies
```

## Quick Start

1. **Clone and Setup**:
   ```bash
   git clone <your-repo>
   cd ML competition
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On Unix/macOS:
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Quick Test**:
   ```bash
   python quick_start.py
   ```

3. **Configure the System**:
   ```bash
   # Edit configs/config.yaml with your preferred models and settings
   # Add your text corpus to data/text_corpus/
   ```

4. **Run Pipelines**:
   ```bash
   # Text-to-text
   python src/run_text_pipeline.py --config configs/config.yaml
   
   # Text-to-video  
   python src/run_video_pipeline.py --config configs/config.yaml
   ```

5. **Start API Server**:
   ```bash
   python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000
   ```

## Project Structure

### Track A: Text-to-Text
- Retrieves from text corpus
- Generates text responses
- Supports deep research systems with multi-hop retrieval

### Track B: Text-to-Video
- Retrieves from text corpus
- Generates video responses for queries that benefit from visual content

## Deployment

### Docker Build
```bash
docker build --platform linux/amd64 -t mmu-rag:latest .
```

### AWS ECR Deployment
```bash
# Authenticate to ECR
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account>.dkr.ecr.us-east-1.amazonaws.com

# Tag and push
docker tag mmu-rag:latest <account>.dkr.ecr.us-east-1.amazonaws.com/mmu-rag:latest
docker push <account>.dkr.ecr.us-east-1.amazonaws.com/mmu-rag:latest
```

## Submission Formats

### Static Evaluation (Text-to-Text)
```json
{
  "query_id": "string",
  "generated_response": "string"
}
```

### Static Evaluation (Text-to-Video)
```json
{
  "query_id": "string",
  "generated_video_fname": "string"
}
```

## Configuration

Edit `configs/config.yaml` to customize:
- Model selections
- Retrieval parameters
- Generation settings
- External API keys (if using proprietary models)

## External Resources

All external resources used are documented in `docs/external_resources.md` as required by competition rules.

## License

MIT License - See LICENSE file for details.

## Competition Information

- Competition: MMU-RAG
- Tracks: Text-to-Text, Text-to-Video
- Evaluation: Live (RAG-Arena) + Static (Validation Set)
- Prize Eligibility: Live evaluation submissions only for cash prizes
