FROM python:3.12-slim  
#this is the base image for the container and is slim because it is a minimal image

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NLTK_DATA=/usr/local/share/nltk_data

WORKDIR /app

COPY pyproject.toml README.md ./
COPY graphsearch ./graphsearch
# nltk ships the sentence_nltk chunker; its tokenizer models are baked in so the
# container never needs network access at runtime.
RUN pip install --no-cache-dir ".[openai,anthropic,nltk]" \
 && python -m nltk.downloader -d "$NLTK_DATA" punkt punkt_tab

COPY data ./data
#this sets the database path and the port for the application
ENV GRAPHSEARCH_DATABASE_PATH=/data/graphsearch.db \
    GRAPHSEARCH_PORT=8000
#this creates a user and a group with the name graphsearch and assigns the data directory to the user and group
#this is done to avoid running the container as root
RUN useradd --create-home --uid 10001 graphsearch \
 && mkdir -p /data \
 && chown -R graphsearch:graphsearch /data /app
USER graphsearch

VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import os,sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:'+os.getenv('GRAPHSEARCH_PORT','8000')+'/health', timeout=3).status==200 else 1)"

CMD ["graphsearch"]
#Invalid env (e.g. CHUNK_OVERLAP >= CHUNK_SIZE) still fails at process start via pydantic 
#validation in config.py, so a bad config never sits healthy while uploads fail. 