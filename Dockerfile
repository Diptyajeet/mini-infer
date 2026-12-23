# CPU by default. For an NVIDIA GPU:
#   docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu130 .
FROM python:3.11-slim

WORKDIR /app

# PyTorch is by far the largest part. A layer of its own is reused when code changes.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX}

COPY pyproject.toml ./
COPY engine engine
COPY server server
RUN pip install --no-cache-dir .

# The model is downloaded here on the first start. Mount a volume to keep it.
ENV HF_HOME=/models
RUN useradd --create-home app && mkdir /models && chown app /models
USER app
VOLUME /models

EXPOSE 8000
# The first start downloads the model, so allow time before reporting a failure.
HEALTHCHECK --start-period=10m --interval=10s --timeout=5s \
    CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# Inside a container 127.0.0.1 would be unreachable from outside. Arguments of
# "docker run" are added at the end, for example --quantize int8.
ENTRYPOINT ["python", "-m", "server.app", "--host", "0.0.0.0"]
