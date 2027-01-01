FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=10000

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the 3 ungated Hindi Piper ONNX voices during build
RUN mkdir -p /app/piper_hindi_voices && python -c "\
import urllib.request; \
base = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/hi/hi_IN'; \
files = [ \
  ('rohan', f'{base}/rohan/medium/hi_IN-rohan-medium.onnx', f'{base}/rohan/medium/hi_IN-rohan-medium.onnx.json'), \
  ('priyamvada', f'{base}/priyamvada/medium/hi_IN-priyamvada-medium.onnx', f'{base}/priyamvada/medium/hi_IN-priyamvada-medium.onnx.json'), \
  ('pratham', f'{base}/pratham/medium/hi_IN-pratham-medium.onnx', f'{base}/pratham/medium/hi_IN-pratham-medium.onnx.json'), \
]; \
[urllib.request.urlretrieve(u, f'/app/piper_hindi_voices/{k}{ext}') for k,o,j in files for u,ext in ((o,'.onnx'),(j,'.onnx.json'))]"

COPY app.py .

EXPOSE 10000
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
