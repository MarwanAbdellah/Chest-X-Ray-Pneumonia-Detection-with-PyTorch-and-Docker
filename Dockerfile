FROM pytorch/pytorch:2.6.0-cuda11.8-cudnn9-devel

WORKDIR /home/app

# Create model directories
RUN mkdir -p Alexnet/models \
    Densenet/models \
    Efficient_net/models \
    Resnet/models

# Copy only necessary files
COPY requirements.txt .
COPY Deployment.py .
COPY label_encoder.pkl .
COPY Alexnet/Inference_alexnet.py Alexnet/
COPY Alexnet/models/* Alexnet/models/
COPY Densenet/Inference_densenet.py Densenet/
COPY Densenet/models/* Densenet/models/
COPY Efficient_net/Inference_effinet.py Efficient_net/
COPY Efficient_net/models/* Efficient_net/models/
COPY Resnet/Inference_resnet.py Resnet/
COPY Resnet/models/* Resnet/models/

# Install dependencies
RUN apt-get update && \
    pip install -r requirements.txt && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Set environment variables
ENV MODEL_PATH=/home/app
ENV PORT=8000

# Run the FastAPI application
CMD ["sh", "-c", "uvicorn Deployment:app --host 0.0.0.0 --port ${PORT}"]
