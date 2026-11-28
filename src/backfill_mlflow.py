import glob, json, os, sys
import mlflow

if not os.environ.get('MLFLOW_TRACKING_URI'):
    sys.exit('Set MLFLOW_TRACKING_URI (and _USERNAME / _PASSWORD) first.')

exp = mlflow.set_experiment(os.environ.get('MLFLOW_EXPERIMENT', 'arabizi'))
if 'mlflow.experimentKind' not in exp.tags:
    mlflow.set_experiment_tag('mlflow.experimentKind', 'custom_model_development')
dirs = sys.argv[1:] or sorted(os.path.dirname(p) for p in glob.glob('runs/*/results.json'))
existing = {r.info.run_name for r in mlflow.search_runs(output_format='list')}

for d in dirs:
    name = os.path.basename(os.path.normpath(d))
    if name in existing:
        print(f'skip {name} (already uploaded)'); continue
    res = json.load(open(os.path.join(d, 'results.json'), encoding='utf-8'))
    with mlflow.start_run(run_name=name, tags={'repr': res.get('repr', 'char'), 'model': res.get('model', 'lstm'),
                                               'backfilled': 'true'}):
        mlflow.log_params({'train_lines': res.get('train_lines'), 'n_params': res.get('params')})
        for pt in res.get('curve', []):
            mlflow.log_metrics({'loss': pt['loss'], 'dev400_CER': pt['dev_CER'], 'dev400_WER': pt['dev_WER']},
                               step=pt['step'])
        final = {f'{s}_{k}': v for s in ('dev_lines', 'dev_sent') for k, v in (res.get(s) or {}).items()
                 if k != 'n' and isinstance(v, (int, float))}
        final.update({k: res[k] for k in ('steps', 'epochs', 'train_minutes') if isinstance(res.get(k), (int, float))})
        mlflow.log_metrics(final)
        for f in ('results.json', 'preds_dev_lines.jsonl', 'preds_dev_sent.jsonl', 'doc_results.json', 'train.log'):
            p = os.path.join(d, f)
            if os.path.isfile(p):
                mlflow.log_artifact(p)
    print(f'uploaded {name}: dev_lines CER {final.get("dev_lines_CER", float("nan")):.4f}')
