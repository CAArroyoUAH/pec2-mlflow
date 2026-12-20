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
tags = {
    "stage": "production candidate",
    "dataset": "iris",
    "algorithm": algoritmo,
    "owner": OWNER,
}
for key, value in tags.items():
    client.set_model_version_tag(MODEL_NAME, mv.version, key, value)

# Descripción y alias
client.update_model_version(
    MODEL_NAME,
    mv.version,
    description=f"{algoritmo} elegido por F1 macro y con desempate siguiendo "
                f"validación cruzada "
                f"({mejor.data.metrics['f1_macro']:.4f}, "
                f"CV {mejor.data.metrics['cv_f1_macro']:.4f}). "
                f"Run {mejor.info.run_id}.",
)
client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
print(f"Registrado {MODEL_NAME} v{mv.version} con alias 'champion'")
