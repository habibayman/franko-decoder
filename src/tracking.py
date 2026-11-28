import os, sys


class Tracker:
    def __init__(self, run_name, params, tags=None):
        self.ml = None
        if not os.environ.get('MLFLOW_TRACKING_URI'):
            return
        try:
            import mlflow
            exp = mlflow.set_experiment(os.environ.get('MLFLOW_EXPERIMENT', 'arabizi'))
            if 'mlflow.experimentKind' not in exp.tags:
                mlflow.set_experiment_tag('mlflow.experimentKind', 'custom_model_development')
            mlflow.start_run(run_name=run_name, tags=tags or {})
            mlflow.log_params({k: v for k, v in params.items() if v is not None})
            self.ml = mlflow
            print(f'[mlflow] logging run "{run_name}" to {mlflow.get_tracking_uri()}', flush=True)
        except Exception as e:
            print(f'[mlflow] disabled: {e}', file=sys.stderr, flush=True)

    def _safe(self, what, fn):
        if self.ml is None:
            return
        try:
            fn()
        except Exception as e:
            print(f'[mlflow] {what} failed: {e}', file=sys.stderr, flush=True)

    def metrics(self, d, step=None):
        clean = {k: float(v) for k, v in d.items() if isinstance(v, (int, float))}
        self._safe('log_metrics', lambda: self.ml.log_metrics(clean, step=step))

    def results(self, res):
        flat = {}
        for split in ('dev_lines', 'dev_sent'):
            for k, v in (res.get(split) or {}).items():
                if k != 'n' and isinstance(v, (int, float)):
                    flat[f'{split}_{k}'] = v
        for k in ('params', 'steps', 'epochs', 'train_minutes'):
            if isinstance(res.get(k), (int, float)):
                flat[k] = res[k]
        self.metrics(flat)

    def files(self, *paths):
        for p in paths:
            if os.path.isfile(p):
                self._safe(f'upload {p}', lambda p=p: self.ml.log_artifact(p))

    def model(self, path):
        if os.environ.get('MLFLOW_LOG_MODEL') == '1':
            self.files(path)

    def end(self, failed=False):
        self._safe('end_run', lambda: self.ml.end_run(status='FAILED' if failed else 'FINISHED'))
