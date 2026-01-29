FROM nvcr.io/nvidia/deepstream:6.3-triton-multiarch

# Install system dependencies for analytics
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-gi \
    python3-gst-1.0 \
    python-gi-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python requirements (if using external libs like pandas in the same container)
# Note: In production, clustering often runs in a separate lightweight container 
# to keep the DeepStream container lean.
COPY requirements.txt /app/requirements.txt
RUN pip3 install -r /app/requirements.txt

# Set working directory
WORKDIR /app

# Copy application assets
COPY deepstream_app_config.txt /app/
COPY safety_analytics_probe.py /app/
COPY models /app/models/

# Expose RTSP port if serving streams
EXPOSE 8554

# Set entrypoint to the DeepStream app
# Using C++ app by default, or python app if you switch to a custom python runner
ENTRYPOINT ["deepstream-app", "-c", "deepstream_app_config.txt"]
