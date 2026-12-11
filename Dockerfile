FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    JOBS_DIR=/data/jobs \
    ASR_BACKEND=none \
    OCR_BACKEND=none

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
ARG VIDEO_DATA_EXTRAS=api
RUN case ",${VIDEO_DATA_EXTRAS}," in \
      *,sscd,*) pip install --no-cache-dir 'torch>=2.6,<3' --index-url https://download.pytorch.org/whl/cpu ;; \
    esac \
    && pip install --no-cache-dir ".[${VIDEO_DATA_EXTRAS}]"

VOLUME ["/data"]
EXPOSE 8000
CMD ["video-data-api"]

