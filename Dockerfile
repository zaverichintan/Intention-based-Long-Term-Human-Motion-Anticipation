FROM python:3.8-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir "numpy==1.23.5" "onnxruntime==1.16.3"

COPY scripts/quick_inference.py scripts/quick_inference.py
COPY onnx_models/ onnx_models/
COPY output/files/H36M/3D/clustered/h1024/n_in10/n_out20/99/ \
     output/files/H36M/3D/clustered/h1024/n_in10/n_out20/99/

ENTRYPOINT ["python", "scripts/quick_inference.py"]
CMD ["--action", "walking", "--output", "/app/outputs/prediction.npz"]
