FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

RUN mkdir -p artifacts

EXPOSE 8000

CMD ["uvicorn", "ml_framework.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
