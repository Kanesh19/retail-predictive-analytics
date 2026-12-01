FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml requirements.txt ./
COPY src ./src
COPY app.py ./
COPY data ./data
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .
EXPOSE 8000 8501
CMD ["sh", "-c", "python -m retail_ml.train --generate-data && (uvicorn retail_ml.api:app --host 0.0.0.0 --port 8000 &) && streamlit run app.py --server.address 0.0.0.0 --server.port 8501"]
