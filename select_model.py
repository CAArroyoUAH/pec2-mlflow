import mlflow
from mlflow import MlflowClient
from config import EXPERIMENT, MODEL_NAME, OWNER, TRACKING_URI

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient()

exp = client.get_experiment_by_name(EXPERIMENT)
runs = client.search_runs([exp.experiment_id],
                              filter_string="metrics.cv_f1_macro > 0",
                              order_by=["metrics.f1_macro DESC",
                                        "metrics.cv_f1_macro DESC"])

print("Ranking de modelos:")
for r in runs:
    print(f"* {r.info.run_name:<20} f1={r.data.metrics['f1_macro']:.4f}  "
          f"cv_f1={r.data.metrics['cv_f1_macro']:.4f}")

mejor = runs[0]
for r in runs:
    print(f"* {r.info.run_name:<20} f1={r.data.metrics['f1_macro']:.4f}  "
          f"cv_f1={r.data.metrics['cv_f1_macro']:.4f}")

mejor = runs[0]
algoritmo = mejor.data.params["algorithm"]
print(f"\nGanador: {algoritmo} (run {mejor.info.run_id})")

# Registro del modelo ganador
mv = mlflow.register_model(f"runs:/{mejor.info.run_id}/model", MODEL_NAME)

# Etiquetas de gobernanza
client.set_registered_model_tag(MODEL_NAME, "stage", "production candidate")
client.set_registered_model_tag(MODEL_NAME, "dataset", "iris")
client.set_registered_model_tag(MODEL_NAME, "algorithm", algoritmo)
client.set_registered_model_tag(MODEL_NAME, "owner", OWNER)
