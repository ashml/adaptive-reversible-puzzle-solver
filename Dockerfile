FROM python:3.11-slim
RUN pip install --no-cache-dir numpy
COPY train.py solve.py Dockerfile /opt/participant/
WORKDIR /workspace
ENV PYTHONPATH=/workspace:/opt/participant
