FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
RUN pip install --no-cache-dir --no-deps .
COPY alembic.ini ./
COPY dashboard ./dashboard
COPY examples ./examples
COPY migrations ./migrations
RUN useradd --system --create-home creditrisk
USER creditrisk
EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "credit_risk.api.main:app", "--host", "0.0.0.0", "--no-access-log"]
