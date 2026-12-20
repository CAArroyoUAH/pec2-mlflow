import sys

import requests
from sklearn.datasets import load_iris

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5001/invocations"

iris = load_iris(as_frame=True)
filas = [0, 53, 107]
muestras = iris.data.iloc[filas]
reales = iris.target.iloc[filas].tolist()

payload = {"dataframe_split": muestras.to_dict(orient="split", index=False)}
resp = requests.post(URL, json=payload, timeout=30)
resp.raise_for_status()

print(f"URL {URL} -> {resp.status_code}")
print(resp.json())
for p, r in zip(resp.json()["predictions"], reales):
    print(f"* predicción: {iris.target_names[p]:<12}"
          f"| real: {iris.target_names[r]}")
