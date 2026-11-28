FROM python:3.11-slim
RUN pip install --no-cache-dir "mlflow[auth]==3.18.0"
COPY entrypoint.sh /entrypoint.sh
EXPOSE 5000
ENTRYPOINT ["sh", "/entrypoint.sh"]
