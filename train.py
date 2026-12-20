import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.svm import SVC

from config import EXPERIMENT, SEED, TRACKING_URI

# MLflow experiment
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT)

# Datos
X, y = load_iris(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

# Modelos
modelos = {
    "logistic_regression": LogisticRegression(max_iter=500),
    "random_forest": RandomForestClassifier(n_estimators=100,
                                            random_state=SEED),
    "svm": SVC(kernel="rbf", C=1.0),
}

for nombre, modelo in modelos.items():
    with mlflow.start_run(run_name=nombre):
        cv = cross_val_score(modelo, X_train, y_train,
                             cv=5, scoring="f1_macro")
        modelo.fit(X_train, y_train)
        pred = modelo.predict(X_test)

        mlflow.log_param("algorithm", nombre)
        mlflow.log_params(modelo.get_params())
        # Métricas
        metricas = {
            "accuracy": accuracy_score(y_test, pred),
            "f1_macro": f1_score(y_test, pred, average="macro"),
            "precision_macro": precision_score(y_test, pred, average="macro"),
            "recall_macro": recall_score(y_test, pred, average="macro"),
            "cv_f1_macro": cv.mean(),
            "cv_f1_macro_std": cv.std()
        }

        # Loggear métricas
        mlflow.log_metrics(metricas)

        # Loggear modelo
        mlflow.sklearn.log_model(
            modelo,
            name="model",
            input_example=X_train.head(3),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        print(f"🏁 {nombre:<20} f1={metricas['f1_macro']:.4f}  "
              f"cv_f1={cv.mean():.4f} ± {cv.std():.4f}")
