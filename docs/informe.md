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

```Python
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
```

El código anterior hace una consulta en MLflow de los _runs_ del experimento y los ordena por F1 macro. El modelo ganador siempre es el primero que devuelve la consulta, es decir, no queda guardado en ningún lugar por lo que si se reentrena y cambian los resultados, la selección se actualiza sola. En un primer lugar la consulta también devolvía los _runs_ de la primera sección que o no tenían métrica o solo se había añadido la _accuracy_, peroesta corregido con el filtro `metrics.f1_macro > 0` que deja fuera los _runs_ sin F1. En un segundo lugar, al ejecutar nuestro entrenamiento hemos visto que hay dos modelos (regresión logística y SVM) que empatan en la métrica elegida (F1-score = 0.9666) por lo que es necesario realizar un desempate para quedarnos sólo con uno sde ellos. Para ello, en `train.py` he añadido una validación cruzada de *5-folds*, registrando, así, la media (`cv_f1_macro`) y la desviación típica (`cv_f1_macro_std`) del F1 macro.

```python
cv = cross_val_score(modelo, X_train, y_train, cv=5, scoring="f1_macro")
# ...
"cv_f1_macro": cv.mean(),
"cv_f1_macro_std": cv.std(),
```

Al añadir esta validación cruzada, la regresión logística mostró un `ConvergenceWarning`. Es decir, el optimizador del modelo no convergía en las 100 iteraciones que usa por defecto, así que he subido el límite a `max_iter=500`. Por tanto, el criterio de selección mira primero el F1 macro en test y, en caso de empate, el F1 medio de la validación cruzada.

| Modelo                | Accuracy         | F1 macro (test)  | F1 macro CV (media ± std) |
| --------------------- | ---------------- | ---------------- | --------------------------- |
| Regresión logística | 0.9667           | 0.9666           | 0.9665 ± 0.0167            |
| Random forest         | 0.9              | 0.8997           | 0.9496 ± 0.0171            |
| **SVM**         | **0.9667** | **0.9666** | **0.9749 ± 0.0205**  |

![Clasificación de los últmos runs](img/11-mejor-modelo.png)

Por tanto, el mejor modelo es **SVM** con un F1 medio de 0.9749 en la validación cruzada frente al 0.9665 de la regresión logística. La interfaz de MLflow también permite comparar los _runs_ entre sí, seleccionándolos y pulsando _Compare._

![Comparación de modelos en MLflow](img/12-comparacion-modelo.png)

## Registrar el modelo ganador en el Model Registry

El siguiente paso es registrar el modelo en el Model Registry de MLflow. En la pestaña _Experiments_ > _iris-pec2_ >_Models_ se ve qué modelo ha quedado registrado, en nuestro caso el del SVM de la última ejecución aparece enlazado a `iris-classifier v1`.

![Modelos del experimento: el SVM queda registrado como iris-classifier v1](img/13-modelregistry1.png)

Cada vez que se registra un modelo con el mismo nombre se genera una nueva versión de modo que podemos consutlar el historial en caso de que cambiásemos algo y tocase revisarlo. Esto es tremendamente útil durante las fases de desarollo, por ejemplo, ejecuté varias veces `select_model.py` varias veces para corregir las etiquedas o la descripción y cada ejecución creó una versión.  En este caso se pueden consultar los cambios, obviamente en este caso es algo menor, pero resulta de gran utilidad si la complejidad se incrementase. Una posible sería comprobar si el _run_ ganador ya está registrado antes de crear una versión nueva, de ahí que haya creado un alias, en este caso `champion`, también en este punto y que se verá en las imágenes de la gobernanza

```python
client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
```

## Etiquetado del modelo para la gobernanza

El enunciado pide cuatro etiquetas obligatorias:

* **`stage: production candidate`** que indica el estado de la versión.
* **`dataset: iris`** registra con qué datos se entrenó el modelo, lo cual es algo útil para seguir la trazabilidad.
* **`algorithm`** indica qué tipo de modelo se ha elegido.
* **`owner`** dice quién es el responsable de la versión. De nuevo, muy útil en equipos para controlar la trazabilidad.

En la primera versión del script,  añadí las etiquetas se añadieron con `set_registered_model_tag`:

```python
client.set_registered_model_tag(MODEL_NAME, "stage", "production candidate")
client.set_registered_model_tag(MODEL_NAME, "dataset", "iris")
client.set_registered_model_tag(MODEL_NAME, "algorithm", algoritmo)
client.set_registered_model_tag(MODEL_NAME, "owner", OWNER)
```

En la interfaz se ve que quedan asociadas al modelo registrado:

![Etiquetas en el modelo y versión 1 sin etiquetas](img/14-modelregistry2.png)

Esto como vimos es un problema de gobernanza ya que `stage` y `algorithm` describen una versión concreta y si en un reentrenamiento ganase otro algoritmo, una única etiqueta `algorithm` para todo el modelo sería «incorrecta» para alguna de las versiones. Por ellos, las etiquetas se han movido a la versión con `set_model_version_tag`:

```python
tags = {

    "stage": "production candidate",
    "dataset": "iris",
    "algorithm": algoritmo,
    "owner": OWNER,

}
for clave, valor in tags.items():
    client.set_model_version_tag(MODEL_NAME, mv.version, clave, valor)
```

![Versión con las cuatro etiquetas obligatorias](img/15-modelregistry3.png)

Además de las etiquetas, se ha añadido una descripción generada automáticamente mediante las variables de nuestro código, sus métricas y el identificador del _run_ del que procede. De nuevo, por temas de trazabilidad esto es excelente. Y se ha añadido como hemos indicado antes el alias.

```python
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
```

En el apartado _Schema_ también se ve la _signature_ guardada con el modelo:

![Versión 7: etiquetas, descripción y alias champion](img/16-modelregistry5.png)

## Modelo vía MLflow Model Serving

La idea ahora es exponer el modelo a través de una API para hacer _requests_, es decir, enviar y recibir desde la propia API. En este caso, MLflow lo hace con `mlflow models serve`, que descarga el modelo del registry que hemos hecho en la sección anterior y levanta un servidor REST. El primer intento falló porque no se indicó dónde estaba el servidor de MLflow. Sin la variable `MLFLOW_TRACKING_URI`, MLflow busca una base de datos `mlflow.db` en la carpeta actual. Como el comando se lanzó desde fuera del repositorio por error, creó una base de datos nueva y vacía, en la que no existía el modelo.

![Error al servir el modelo sin MLFLOW_TRACKING_URI](img/17-serve-error.png)

Se ha solucionado definiendo la variable antes de lanzar el comando. Como además en la PEC siempre se pide reproducibilidad he añadido un script de bash con este comando precisamente para evitar problemas y para poder repetirlo:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
uv run mlflow models serve -m "models:/iris-classifier@champion" -p 5001 --env-manager local
```

- **`models:/iris-classifier@champion`** carga la versión a la que apunta el alias `champion` que hemos generado antes.
- **`-p 5001`** indica el puerto. En este caso 5001, porque el 5000 está ocupado la ejecución normal MLflow.
- **`--env-manager local`** usa el entorno de uv del proyecto en lugar de crear uno nuevo.

![Servicio del modelo en marcha](img/18-serving.png)

El servicio se ejecuta con `uvicorn` en `127.0.0.1:5001`. Vamos a comprobar qe la API está activa con`/ping`. La comprobación con `/ping` devuelve `200 OK`, así que el servicio está listo para recibir peticiones.

![Comprobación del servicio con /ping](img/19-ping.png)

## Realizar una request HTTP de inferencia contra el modelo desplegado

Como ya tenemos nuestro HTTP vamos a enviarle _requests_. La primera de ella se ha hecho con un `curl` enviando sólo los valores de una flor y se ha obtenido el error `SHEMA_ENFORCEMENT_FAILED` que es bastante autoexplicativo, MLflow comprueba los daots contra el _signature_ y no se cumple ese esquema ya que el modelo espera cuatro columnas obligatorias. 

![Error de esquema en la primera petición](img/20-error-requests.png)

El formato correcto es `dataframe_split`, que envía por separado los nombres de las columnas y los datos y aquí si se obtiene una predicción válida:

![Petición correcta con curl](img/21-request-valido.png)

donde `{"predictions": [0]}` nos indica la clase 0 que corresponde a _setosa_, que es la especie de esa flor. Para no escribir a mano los nombres de las columnas y probar más de una flor, la petición se ha pasado al script `request.py`. 

```python
payload = {"dataframe_split": muestras.to_dict(orient="split", index=False)}
resp = requests.post(URL, json=payload, timeout=30)
```

![Predicción de una flor de cada especie](img/22-e2e.png)

Las tres predicciones (0, 53 y 107, elegidas aleatoriamente) coinciden con la especie real. Como estas flores forman parte del _dataset_ con el que se entrenó el modelo, la prueba demuestra que el servicio funciona _end-to-end_, pero no sirve para evaluar el modelo.

---

## Historial de commits

Se ha ejecutado `git log --oneline` para mostrar el historial decommits. Únicamente faltará el de la actualización última que no saldrá

![Log de Git](img/23-gitlog.png)
