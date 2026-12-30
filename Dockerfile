FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    SERVICE=backend

WORKDIR /app

RUN groupadd --system jobpilot \
    && useradd --system --gid jobpilot --create-home jobpilot \
    && mkdir -p /app /data /home/jobpilot/.cache/chroma \
    && chown -R jobpilot:jobpilot /app /data /home/jobpilot

COPY requirements.txt /app/requirements.txt
COPY backend/pyproject.toml /app/backend/pyproject.toml
COPY backend/jobpilot /app/backend/jobpilot
COPY streamlit_ui /app/streamlit_ui
COPY streamlit_app.py /app/streamlit_app.py
COPY docker-entrypoint.sh /usr/local/bin/jobpilot-entrypoint

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r /app/requirements.txt \
    && chmod 755 /usr/local/bin/jobpilot-entrypoint \
    && chown -R jobpilot:jobpilot /app /home/jobpilot

USER jobpilot

# Bake the embedding model into the image so resume ranking works without a download at run time.
RUN python -m jobpilot.init_semantic

EXPOSE 8000 8501

ENTRYPOINT ["/usr/local/bin/jobpilot-entrypoint"]
