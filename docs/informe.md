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

Solucionamos el error de `pip` añadiéndolo de forma explícita con `uv` y añadimos la semilla de reproducibilidad tanto en la partición como en el modelo. Además, añadirmos los parámetros `test_size=0.2` y `stratify=y`, para que el conjunto de test tenga la misma proporción. Al hacer la ejecución (ver la imagen siguiente) vemos que MLflow introduce las dos nuevas ejecuciones con el mismo resultado en _accuracy_.

![Ejecución tras añadir la semilla de reproducibilidad](img/05-mlflow-semilla.png)

La siguiente parte consiste en añadir otros dos modelos y registrar todas las métricas al igual que para el paso anterior. También se va a corregir el _warning_  referido a `artifact_path` que no había corregido anteriormente. Para ellos se van a añadir los modelos de regresión logística (`LogisticRegression()`) y de *Support Vector Machine* (SVM), o máquina de vectores de soporte (`SVC()`). En el enunciado se pide que cada modelo se entrene en un _run_ independiente y donde se haga _logging_ de:

* Hiperparámetros que los obtendremos con el metodo `get_params()` y se registrarán con `mlflow.log_params`.
* Métricas sobre el conjunto de test: accuracy, F1, *precision* y  *recall*.
* El modelo que se registrará con `mlflow.sklearn.log_model`.

Por tanto, nuestra nueva función quedará como:

```Python
# Datos
# Datos
SEED = 42
X, y = load_iris(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

# Modelos
modelos = {
    "logistic_regression": LogisticRegression(),
    "random_forest": RandomForestClassifier(n_estimators=100,
                                            random_state=SEED),
    "svm": SVC(kernel="rbf", C=1.0),
}

for nombre, modelo in modelos.items():
    with mlflow.start_run(run_name=nombre):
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

        print(f"🏁 {nombre:<10} accuracy={metricas['accuracy']:.4f} "
              f"f1={metricas['f1_macro']:.4f}")
```

Respecto a la versión anterior hay trescambios:

- **`load_iris(as_frame=True)`** carga los datos como un DataFrame de `pandas`.
- **`name="model"`** sustituye a `artifact_path` para eliminar el _warning_.
- **`input_example`** sirve para que MLflow tome, en este caso, tres filas de ejemplo (`head(3)`). Con el `as_frame=True` anterior, además, se incluyen los nombres de las columnas.

En cada _run_ he añadido el parámetro `algorithm` con el nombre del modelo ya que luego se nos pide etiquetar.

## Registro de experimentos, métricas y artefactos en MLflow

Con la actualización anterior ahora podemos comprobar cómo se han registrado nuestros modelos, artefactos y sus métricas en MLflow. Sobre las métricas:

- La accuracy es el porcentaje de flores bien clasificadas.
- La precision de una clase indica de lasflores que el modelo asigna a esa clase cuántas lo son realmente.
- El recall indica de las flores de una clase cuántas detecta el modelo.
- El F1 es la combina las métrica de _precision_ y _recall_, y solo es alto si las dos lo son.

Dado que Iris cuenta con tres clases, se utiliza la variante *macro* de cada métrica donde el F1 macro será la métrica que se usaremos en la siguiente parte para elegir el mejor modelo. En la siguiente imagen podemos ver la ejecución de los tres modelos y de sus métricas.

![Entrenamiento de los tres modelos](img/06-train.png)

En el detalle de cada _run_ y _model_ podemos ver que se guardan las diferentes métricas, parámetrros y artefactos. Estos últimos son interesantes porque consisten en diferentes archivos como **`MLmodel`** que describe cómo cargar el modelo e incluye su _signature,_ **`model.skops`** es el modelo serializado con skops y `requirements.txt`, `conda.yaml` y `python_env.yaml` contienen las dependencias necesarias para volver a ejecutarlo.

![Resumen de un run](img/07-detalle1.png)

![Detalle de artefactos en el run del modelo](img/08-detalle2.png)

## Selección automática del mejor modelo según F1-score

El siguiente punto pasa por elegir el mejor modelo en base a la métrica F1-score. Lo más sencillo es crear un segundo script (adicional para evitar que cada vez que se ejecute también se ejecute un _run_ de los modelos) que lea la métrica y los ordene en base a ella.
