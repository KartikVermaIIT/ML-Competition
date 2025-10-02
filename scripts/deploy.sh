#!/bin/bash

# Deployment script for AWS ECR

set -e

# Configuration - update these values
AWS_REGION="us-east-1"
AWS_ACCOUNT_ID="123456789012"  # Replace with your AWS account ID
ECR_REPOSITORY="mmu-rag"

echo "Deploying MMU-RAG to AWS ECR..."

# Check if AWS CLI is configured
if ! aws sts get-caller-identity > /dev/null 2>&1; then
    echo "Error: AWS CLI is not configured. Please run 'aws configure' first."
    exit 1
fi

# Get ECR login token
echo "Authenticating to ECR..."
aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com

# Build the image if it doesn't exist
if ! docker images | grep -q "mmu-rag:latest"; then
    echo "Building Docker image..."
    docker build --platform linux/amd64 -t mmu-rag:latest .
fi

# Tag for ECR
ECR_URI="$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY:latest"
echo "Tagging image for ECR: $ECR_URI"
docker tag mmu-rag:latest $ECR_URI

# Push to ECR
echo "Pushing to ECR..."
docker push $ECR_URI

echo "Deployment completed successfully!"
echo ""
echo "Image pushed to: $ECR_URI"
echo ""
echo "Next steps:"
echo "1. Fill out the Google form: https://forms.gle/9uNcyrwDuZNZA569A"
echo "2. Provide the ECR URI: $ECR_URI"
