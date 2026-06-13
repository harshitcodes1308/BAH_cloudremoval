FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

# Install system deps
RUN apt-get update && apt-get install -y \
    gdal-bin libgdal-dev python3-gdal \
    libspatialindex-dev git wget curl \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# GDAL via pip can fail against system libgdal; install best-effort, core deps required
RUN pip install --no-cache-dir -r requirements.txt || \
    pip install --no-cache-dir numpy pillow pyyaml tqdm rasterio opencv-python \
        scikit-image albumentations h5py matplotlib scipy einops click rich gradio lpips

COPY . .
RUN pip install -e .

# Default: run Gradio demo
EXPOSE 7860
CMD ["python", "demo/app.py"]
