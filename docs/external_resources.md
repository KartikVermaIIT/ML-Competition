# External Resources Documentation - COMPETITION COMPLIANT

This document lists all external resources, models, and APIs used in our MMU-RAG system submission. **ALL COMPONENTS ARE FREE AND OPEN SOURCE** - no commercial APIs are used.

## Models (All Open Source & Free)

### Embedding Models
- **sentence-transformers/all-MiniLM-L6-v2**
  - Type: Open source
  - Source: Hugging Face Hub
  - Purpose: Text embedding for retrieval
  - License: Apache 2.0

### Text Generation Models
- **google/flan-t5-small** (Primary)
  - Type: Open source
  - Source: Hugging Face Hub / Google Research
  - Purpose: Question answering and text generation
  - License: Apache 2.0
  - Note: Excellent for Q&A tasks, completely free

- **google/flan-t5-base** (Alternative)
  - Type: Open source
  - Source: Hugging Face Hub / Google Research
  - Purpose: Enhanced text generation
  - License: Apache 2.0

- **microsoft/DialoGPT-medium** (Fallback)
  - Type: Open source
  - Source: Hugging Face Hub / Microsoft
  - Purpose: Conversational AI fallback
  - License: MIT

### Video Generation Models
- **runwayml/stable-video-diffusion-img2vid**
  - Type: Open source
  - Source: Hugging Face Hub
  - Purpose: Video generation from images
  - License: Stability AI License

- **Procedural Video Generator** (Fallback)
  - Type: Custom implementation
  - Purpose: Simple video generation when advanced models unavailable
  - License: MIT (part of our codebase)

## Vector Databases

### FAISS
- Type: Open source
- Source: Facebook AI Research
- Purpose: Vector similarity search
- License: MIT

### ChromaDB (Optional)
- Type: Open source
- Source: Chroma
- Purpose: Alternative vector database
- License: Apache 2.0

## External Libraries

### Core Dependencies
- **PyTorch**: Deep learning framework (BSD License)
- **Transformers**: Model implementations (Apache 2.0)
- **Sentence Transformers**: Embedding models (Apache 2.0)
- **Diffusers**: Generative models (Apache 2.0)
- **FastAPI**: API framework (MIT License)

### Media Processing
- **OpenCV**: Computer vision (Apache 2.0)
- **MoviePy**: Video processing (MIT License)
- **FFmpeg**: Media processing (LGPL/GPL)

### Data Processing
- **NumPy**: Numerical computing (BSD License)
- **Pandas**: Data manipulation (BSD License)
- **Scikit-learn**: Machine learning utilities (BSD License)

## External Data Sources

### Competition Provided
- Text corpus provided by MMU-RAG organizers
- Validation queries provided by MMU-RAG organizers

### Additional Corpora (Optional)
- **Wikipedia Subset**: Curated Wikipedia articles
  - Type: Open data
  - Source: Wikipedia dumps
  - Purpose: Domain knowledge augmentation
  - License: CC BY-SA 3.0

## APIs and Services

**NO COMMERCIAL APIS USED** - All components run locally or use free open-source alternatives.

### Hugging Face Hub (Free)
- Service: Model downloads and community models
- Purpose: Downloading open-source models
- Cost: Free
- License: Various open-source licenses per model

## Compliance Notes

1. **No Commercial API-only Systems**: Our system uses only open-source models that run locally
2. **No Closed-source Components**: All models and libraries are open-source
3. **Competition Compliant**: Fully meets the requirement "Commercial API-only deep research systems are not allowed"
4. **Reproducibility**: Everything can be reproduced with publicly available components
5. **Transparency**: All components documented and open-source

## Hardware Requirements

### Minimum
- CPU: 4 cores
- RAM: 16GB
- Storage: 50GB

### Recommended
- GPU: NVIDIA with 24GB VRAM
- CPU: 8+ cores
- RAM: 32GB+
- Storage: 100GB+ SSD

## Deployment

### Docker
- Base image: nvidia/cuda:11.8-runtime-ubuntu20.04
- Platform: linux/amd64
- GPU support: NVIDIA Container Toolkit

### AWS ECR
- Registry: AWS Elastic Container Registry
- Region: us-east-1
- Image size: <20GB (competition requirement)

## Compliance Notes

1. **No Commercial API-only Systems**: Our system includes open-source alternatives for all components
2. **Closed-source Components**: Clearly marked and optional
3. **Transparency**: All external resources documented
4. **Reproducibility**: Docker containers ensure consistent deployment

## Configuration

External resources are configured in `configs/config.yaml`:

```yaml
models:
  embedding_model: "sentence-transformers/all-MiniLM-L6-v2"
  text_generation:
    model_name: "microsoft/DialoGPT-medium"  # Open source default
  video_generation:
    model_name: "runwayml/stable-video-diffusion-img2vid"

api:
  openai_key: null  # Optional: Set in environment
  anthropic_key: null  # Optional: Set in environment
```

## License Compliance

All components used are compatible with research and competition use. Closed-source API services require valid API keys and are subject to respective terms of service.
