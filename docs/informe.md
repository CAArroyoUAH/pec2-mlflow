# PEC2: MLOps/MLflow

Autor: _Carlos Álvaro Arroyo Parejo_

Fecha: 20 _de diciembre de 2026_

Repositorio: [github.com/CAArroyoUAH/pec2-mlflow](https://github.com/CAArroyoUAH/pec2-mlflow)

1. Entrenar al menos 3 modelos de clasificación sobre el dataset iris (sklearn.datasets.load_iris).
2. Registrar experimentos, métricas y artefactos en MLflow.

   1. En cada run independiente loggear hiperparámetros, métricas (Accuracy, F1…), el artefacto del modelo.
3. Seleccionar automáticamente el mejor modelo según F1-score.
4. Registrar el modelo ganador en el Model Registry.
5. Etiquetar correctamente el modelo para garantizar gobernanza. Etiquetas obligatorias:

   * stage: production candidate
   * dataset: iris
   * algorithm: \<your algo\>
   * owner: \<your owner>

   <your algo>
6. Servir el modelo vía MLflow Model Serving (API REST).
7. Realizar una request HTTP de inferencia contra el modelo desplegado.

> Aunque no se pide, lhe realizado al PEC en un nuevo repositorio de GitHub para tener el control de cambios. Los _commits_: los mensajes seguirán la convención de prefijos de algunas de las librerías más conocidas como NumPy, SciPy o pandas (aunque se trate de una práctica sencilla) que ya utilicé en la PEC1. Ejemplos:
>
> - `ENH`: funcionalidad nueva
> - `BUG`: corrección de errores
> - `BLD`: build e imágenes Docker
> - `MAINT`: mantenimiento y ficheros de configuración
> - `DOC`: documentación e informe

---

## Introducción: creación del entorno y del servidor MLflow

Para intentar gestionar el entorno, librerías y versión que se va a utilizar durante la práctica se ha usado `uv` instalando las dependencias `mlflow`, `scikit-learn`, `pandas` y `requests` que son las que satisfacen las tareas que pide la práctica.

Una vez instalado MLflow, lo ejecutamos como un servidor local donde se registrarán y guardarán los experimentos, también ejecutamos el Model Registry en una base de datos que se SQLite (`mlflow.db`).

```Shell
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

![Interfaz de MLflow recién arrancada](img/01-mlflow-ui.png)

## Entrenamiento

Se ha partido del ejemplo de CI/CD visto en clase para empezar con el script de `train.py` donde se aplica un `RandomForestClassifier` sobre el _dataset_ de Iris, que registra en MLflow el número de árboles, la accuracy y el modelo.

```Python
# Datos
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y)

with mlflow.start_run(run_name="random_forest"):
    # Modelo
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)

    # Métricas
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("accuracy", acc)

    # Loggear modelo
    mlflow.sklearn.log_model(model, artifact_path="model")

    print(f"🏁 Accuracy: {acc:.4f}")
```

Al realizar una primera ejecución, me apareció un error de MLflow indicando que en mi versión los modelos de `scikit-learn` se guardan con `skops` que por lo que he visto es un tipo de formato en el cual se revisa los tipos de objetos que hay dentro y sólo se cargan aquellos que considera de confianza. El random forest contiene objetos `sklearn.tree._tree.Tree`, que `skops` no acepta por defecto por lo que se ha tenido que añadir el parámetro `skops_trusted_types=["sklearn.tree._tree.Tree"]` al método `sklearn.log_model` para solucionarlo como indicaba la propia solución del error.

![Error en MLflow por tipo de formato](img/02-error-mlflow.png)

Una vez solucionado el error se ha ejecutado el código un par de veces para hacer comprobaciones, principalmente revisar que salían resultados distintos en las métricas al no meter reproducibilidad y además comprobar las ejecuciones en la UI local de MLflow.

![Solución del error de MLflow y ejecución para revisar las métricas](img/03-error-mlflow-fixed.png)

![Interfaz de MLflow con el resultado de las ejecuciones](img/04-mlflow-ejecuciones.png)

Como vemos aparecen las tres ejecuciones, una de ellas indicando el error que hemos comentado antes. Además, también he añadido la columna de métricas para revisar aquí el resultado que tanto en la terminal como aquí es el mismo y es diferente en las dos ejecuciones correctas. La accuracy cambia de una ejecución a otra 1 y 0.9737. Ni `train_test_split` ni el random forest tienen semilla de reproducibilidad como se ha indicado antes, así que cada ejecución usa una partición de los datos y unos árboles distintos. Tenemos además dos avisos de MLflow: `artifact_path` está obsoleto en MLflow y el segundo indica que no ha podido averiguar la versión de `pip` y que la añadirá sin versión al fichero `conda.yaml` del modelo. Ocurre porque los entornos creados con `uv` no incluyen `pip`. También vemos que se han generado a nivel local **`mlflow.db`y`mlartifacts/`** que son datos generados por el servidor.
