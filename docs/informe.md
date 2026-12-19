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

![1797679939201](image/informe/1797679939201.png)
