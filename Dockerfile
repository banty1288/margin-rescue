FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Copy only what the proxy needs, so keys and trace data never enter the image.
COPY marginrescue ./marginrescue
COPY rates.example.json approved_routes.example.yaml ./
RUN useradd --create-home app
USER app
EXPOSE 8080
CMD ["uvicorn", "marginrescue.proxy.gateway:app", "--host", "0.0.0.0", "--port", "8080"]
