# Build from the repository root: docker build -f docker/Dockerfile -t microloan .
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
RUN useradd --create-home app && mkdir output && chown app output
USER app
ENTRYPOINT ["python", "-m", "src.pipeline"]
CMD ["--help"]
