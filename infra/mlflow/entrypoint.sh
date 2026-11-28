#!/bin/sh
set -e
: "${MLFLOW_ADMIN_PASSWORD:?set MLFLOW_ADMIN_PASSWORD in .env}"
mkdir -p /data/artifacts

if [ -z "$MLFLOW_FLASK_SERVER_SECRET_KEY" ]; then
  [ -f /data/flask_secret ] || python -c "import secrets; print(secrets.token_hex(32))" > /data/flask_secret
  export MLFLOW_FLASK_SERVER_SECRET_KEY="$(cat /data/flask_secret)"
fi

cat > /data/basic_auth.ini <<EOF
[mlflow]
default_permission = ${MLFLOW_DEFAULT_PERMISSION:-EDIT}
database_uri = sqlite:////data/basic_auth.db
admin_username = ${MLFLOW_ADMIN_USER:-admin}
admin_password = ${MLFLOW_ADMIN_PASSWORD}
authorization_function = mlflow.server.auth:authenticate_request_basic_auth
auth_cache_ttl_seconds = 60
EOF
export MLFLOW_AUTH_CONFIG_PATH=/data/basic_auth.ini
export MLFLOW_SERVER_ENABLE_JOB_EXECUTION="${MLFLOW_SERVER_ENABLE_JOB_EXECUTION:-false}"

exec mlflow server \
  --app-name basic-auth \
  --host 0.0.0.0 --port 5000 \
  --allowed-hosts "${DOMAIN:?set DOMAIN in .env}" \
  --cors-allowed-origins "https://${DOMAIN}" \
  --backend-store-uri sqlite:////data/mlflow.db \
  --serve-artifacts --artifacts-destination /data/artifacts \
  --workers 1
