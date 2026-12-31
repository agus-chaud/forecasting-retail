"""
Paso 3: predice los próximos 8 días y los guarda en predicciones.csv.

Cómo lanzarlo, desde esta carpeta:  python ejecucion.py
"""

import pickle

import pandas as pd

import modelo_unico as mu


def pronosticar(guardado, datos):
    """Predice los 8 días que siguen a la última fecha con ventas."""
    # El modelo identifica cada serie por un número. Si faltara una, los números se
    # correrían y se mezclarían los productos.
    if mu.listar_series(datos) != guardado["series"]:
        raise ValueError(
            "Las series de DatosParaProduccion.csv no son las del entrenamiento. "
            "Volvé a correr preparar_datos.py y reentrenamiento.py."
        )
    corte = datos.loc[datos["ventas"].notna(), "date"].max()
    pronostico = mu.predecir(guardado["modelo"], mu.crear_tabla(datos), corte)
    return pronostico.rename(columns={"pronostico": "ventas"})


if __name__ == "__main__":
    with open("./modelo_unico.pkl", "rb") as archivo:
        guardado = pickle.load(archivo)
    datos = pd.read_csv("./DatosParaProduccion.csv", sep=";", parse_dates=["date"])

    salida = pronosticar(guardado, datos)[["date"] + mu.SERIE + ["ventas"]]
    salida = salida.sort_values(["date"] + mu.SERIE)
    salida.to_csv("./predicciones.csv", index=False)
    print(
        f"predicciones.csv: {len(salida)} filas, "
        f"de {salida['date'].min().date()} a {salida['date'].max().date()}"
    )
