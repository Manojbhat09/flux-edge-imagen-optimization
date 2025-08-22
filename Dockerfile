# FLUX Edge Optimization Framework Docker Image
# Multi-stage build for optimal production image

# Stage 1: Build stage
FROM pytorch/pytorch:2.0.0-cuda11.8-cudnn8-devel as builder

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    wget \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt requirements-dev.txt ./

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir -r requirements-dev.txt

# Copy source code
COPY . .

# Install the package in development mode
RUN pip install -e .

# Stage 2: Production stage
FROM pytorch/pytorch:2.0.0-cuda11.8-cudnn8-runtime

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV CUDA_VISIBLE_DEVICES=0

# Install runtime dependencies
RUN apt-get update && apt-get install -y \
    curl \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd --create-home --shell /bin/bash app && \
    mkdir -p /app && \
    chown -R app:app /app

# Set working directory
WORKDIR /app

# Copy Python dependencies from builder
COPY --from=builder /opt/conda/lib/python3.10/site-packages /opt/conda/lib/python3.10/site-packages
COPY --from=builder /opt/conda/bin /opt/conda/bin

# Copy source code
COPY --from=builder /app/src ./src
COPY --from=builder /app/examples ./examples
COPY --from=builder /app/results ./results

# Copy configuration files
COPY --from=builder /app/pyproject.toml .
COPY --from=builder /app/README.md .

# Set PATH to include conda
ENV PATH="/opt/conda/bin:$PATH"

# Switch to non-root user
USER app

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import flux_edge_optimization; print('OK')" || exit 1

# Default command
CMD ["python", "-c", "import flux_edge_optimization; print('🚀 FLUX Edge Optimization Framework loaded successfully!')"]

# Labels
LABEL maintainer="Your Name <your.email@example.com>"
LABEL version="1.0.0"
LABEL description="Advanced neural network optimization framework for FLUX models"
LABEL org.opencontainers.image.source="https://github.com/yourusername/flux-edge-optimization"
