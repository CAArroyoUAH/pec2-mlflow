import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://127.0.0.1:5000")
client = MlflowClient()

exp = client.get_experiment_by_name("iris-pec2")
runs = client.search_runs([exp.experiment_id],
                              filter_string="metrics.cv_f1_macro > 0",
                              order_by=["metrics.f1_macro DESC",
                                        "metrics.cv_f1_macro DESC"])

print("Ranking de modelos:")
for r in runs:
    print(f"* {r.info.run_name:<20} f1={r.data.metrics['f1_macro']:.4f}  "
          f"cv_f1={r.data.metrics['cv_f1_macro']:.4f}")

mejor = runs[0]
print(f"Mejor modelo: {mejor.info.run_name}")
