FROM python:3.11-slim

WORKDIR /app

# LightGBM requires libgomp1 on slim Debian images
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
COPY src/ src/
COPY models/ models/

RUN pip install --no-cache-dir .

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
