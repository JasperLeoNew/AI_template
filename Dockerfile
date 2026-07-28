FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN python -m pip install --user --upgrade pip \
    && python -m pip install --user -r requirements.txt

COPY --chown=user . .
RUN mkdir -p /home/user/app/data/jobs

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/health', timeout=4)"

CMD ["sh", "-c", "exec python capcut_job_server.py --host 0.0.0.0 --port ${PORT:-7860} --jobs-root /home/user/app/data/jobs --download-script /home/user/app/download_cloud.py --allow-origin ${FRAMEPICK_ALLOWED_ORIGIN:-https://framepick-template-lab.richie-kiwi.chatgpt.site}"]
