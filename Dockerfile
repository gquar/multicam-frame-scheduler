# The evaluation pipeline, without a GPU. See compose.yaml.
FROM python:3.13-slim
WORKDIR /app
COPY pipeline/requirements.txt pipeline/requirements.txt
RUN pip install --no-cache-dir -r pipeline/requirements.txt
COPY simulator simulator
COPY pipeline pipeline
RUN useradd worker
USER worker
ENTRYPOINT ["python", "pipeline/run.py"]
