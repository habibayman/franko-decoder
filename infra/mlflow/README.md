# Team MLflow server

One place for every training run: live loss and dev CER curves, hyperparameters,
final scores, and prediction files, from everyone's machine.

## 1. Start it on the VPS (once)

Needs Docker with the compose plugin and nginx.

```bash
git clone https://github.com/habibayman/franko-decoder && cd franko-decoder/infra/mlflow
cp .env.example .env && nano .env     # set DOMAIN and the admin password
docker compose up -d --build
docker compose logs -f                # wait until the server says it is listening on port 5000
```

The container listens on `127.0.0.1:5000` only (change it with `MLFLOW_PORT`), so nginx is
the only way in. Add a server block, then get a certificate with `certbot --nginx -d $DOMAIN`:

```nginx
server {
    listen 80;
    server_name mlflow.example.com;
    client_max_body_size 500M;

    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 300s;
    }
}
```

Two settings matter. `DOMAIN` in `.env` must equal `server_name`. And `proxy_set_header Host $host`
is required: MLflow rejects requests whose Host header isn't `DOMAIN`, and without that line
nginx sends `127.0.0.1:5000`. Use HTTPS. Logins are sent with every request.

## 2. Make an account for each teammate

Log in as admin, open `https://$DOMAIN/signup`, and create one user per person.
With `MLFLOW_DEFAULT_PERMISSION=EDIT`, everyone can log runs into shared experiments.

## 3. On each training machine

```bash
uv sync --extra tracking
```

Then set three environment variables. On Windows PowerShell, `setx` keeps them for new terminals:

```powershell
setx MLFLOW_TRACKING_URI "https://mlflow.example.com"
setx MLFLOW_TRACKING_USERNAME "your-name"
setx MLFLOW_TRACKING_PASSWORD "your-password"
```

On Linux/macOS, add `export ...` lines to `~/.bashrc`.

## 4. Log from a training script

`src/tracking.py` does nothing when `MLFLOW_TRACKING_URI` isn't set, and never raises,
so a server problem can't crash a training run.

```python
from tracking import Tracker

tracker = Tracker(run_name="e4_bpe4k", params=vars(args), tags={"repr": "bpe", "model": "lstm"})
# in the loop
tracker.metrics({"loss": loss.item(), "lr": lr}, step=step)
tracker.metrics({"dev400_CER": m["CER"], "dev400_WER": m["WER"]}, step=step)
# at the end
tracker.results(res)          # logs dev_lines_* and dev_sent_* from your results dict
tracker.files("runs/e4/results.json", "runs/e4/preds_dev_lines.jsonl")
tracker.model("runs/e4/model.pt")   # uploaded only when MLFLOW_LOG_MODEL=1
tracker.end()
```

Optional:
- `MLFLOW_EXPERIMENT=name` logs to a different experiment (default `arabizi`).
- `MLFLOW_LOG_MODEL=1` uploads checkpoints too. Watch the VPS disk.

## 5. Upload runs that finished before this

```bash
python src/backfill_mlflow.py               # every runs/*/results.json
python src/backfill_mlflow.py runs/e2       # or specific folders
```

It skips runs already uploaded, matched by run name.

## Comparing runs

Open the experiment, tick runs, then **Compare**. Add the `dev_lines_CER` column to the
table and sort by it to get a leaderboard. Only compare runs scored on the same split.

## Maintenance

- **Back up:** `docker run --rm -v mlflow_mlflow-data:/d -v $PWD:/b alpine tar czf /b/mlflow-backup.tgz -C /d .`
- **Update:** change the version in `Dockerfile` and the `tracking` extra in `pyproject.toml` together,
  then run `uv lock` and `docker compose up -d --build`.
- **Change the admin password:** the `.env` value is only used on first start.
  Afterwards, use `AuthServiceClient(uri).update_user_password("admin", "new")` from
  `mlflow.server.auth.client`, logged in as admin.
