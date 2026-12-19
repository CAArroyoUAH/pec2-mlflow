import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# MLflow experiment
mlflow.set_tracking_uri("http://127.0.0.1:5000")
experiment_name = "iris-pec2"
mlflow.set_experiment("iris-pec2")

# Datos
SEED = 42
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
    )

with mlflow.start_run(run_name="random_forest"):
    # Modelo
    model = RandomForestClassifier(n_estimators=100, random_state=SEED)
    model.fit(X_train, y_train)

    # Métricas
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("accuracy", acc)

    # Loggear modelo
    mlflow.sklearn.log_model(model, artifact_path="model",
                             skops_trusted_types=["sklearn.tree._tree.Tree"])

    print(f"🏁 Accuracy: {acc:.4f}")
