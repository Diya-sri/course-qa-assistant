FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# The slim image uses the offline LSA embedder. To use MiniLM in Docker, also
# install requirements-ml.txt and drop this line.
ENV COURSEQA_EMBEDDER=lsa
EXPOSE 5000
CMD ["sh", "-c", "gunicorn \"app:create_app()\" --bind 0.0.0.0:${PORT:-5000} --workers 1 --timeout 120"]
