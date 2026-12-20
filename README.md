# PEC 2

_Despligue y escalabilidad_

## Objetivos

Esta PEC utiliza una de las herramientas principales de MLOps: el registry, gobierno y serving de modelos, con la tecnología MLflow.

El objetivo a nivel general es replicar el ciclo de vida de un modelo de machine learning a través de la herramienta de MLFlow.

## Se Pide

Se te pide construir un pipeline completo de MLOps sobre un problema clásico de clasificación: el dataset Iris.

1. Entrenar al menos 3 modelos de clasificación sobre el dataset iris (sklearn.datasets.load_iris)
2. Registrar experimentos, métricas y artefactos en MLflow
   1. En cada run independiente loggear hiperparámetros, métricas (Accuracy, F1…), el artefacto del modelo
3. Seleccionar automáticamente el mejor modelo según F1-score
4. Registrar el modelo ganador en el Model Registry.
5. Etiquetar correctamente el modelo para garantizar gobernanza.
   * Etiquetas obligatorias:
     * stage: production candidate
     * dataset: iris
     * algorithm:
     * owner:
6. Servir el modelo vía MLflow Model Serving (API REST).
7. Realizar una request HTTP de inferencia contra el modelo desplegado.

## Fecha de Entrega

20/12/2026

## Entrega de nota

04/01/2027

## Evaluación

La PEC tendrá un peso del 70% sobre la nota siguiendo la rubrica definida a continuación.

Uso correcto de MLflow: 25%

Selección automática del mejor modelo: 20%

Gobernanza (tags, registry): 20%

Serving funcional: 20%

Código limpio y reproducible: 15%

La entrega debe ser en formato PDF con capturas de cada uno de los pasos y un zip con todo el código desarrollado en notebook o en script. El código debe ser reproducible y ejecutable.

---

# Requisitos

- [uv](https://docs.astral.sh/uv/). Instala Python 3.12 y las dependencias de `uv.lock`.

## Estructura

| Fichero             | Contenido                                                                                |
| ------------------- | ---------------------------------------------------------------------------------------- |
| `config.py`       | Configuración común                                                                    |
| `train.py`        | Entrena los tres modelos y registra parámetros, métricas y artefactos en MLflow        |
| `select_model.py` | Elige el mejor run por F1 (desempate por validación cruzada), lo registra y lo etiqueta |
| `serve.sh`        | Sirve la versión con alias `champion` en el puerto 5001                               |
| `request.py`      | Envía una flor de cada especie al servicio y muestra las predicciones                   |
| `docs/`           | Informe y capturas                                                                       |

## Ejecución

Desde la raíz del repositorio, en este orden:

```bash
uv sync

# Terminal 1: servidor de MLflow (no cerrar)
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000

# Terminal 2
uv run train.py
uv run select_model.py

# Terminal 3: serving (no cerrar)
./serve.sh

# Terminal 2
uv run request.py
```

La interfaz de MLflow queda en http://127.0.0.1:5000
