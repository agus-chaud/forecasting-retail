"""
Paso 2: entrena con train.pkl y guarda todo en modelo_unico.pkl: el modelo único (pronóstico)
y un modelo por cada nivel de servicio (stock, DEC-022).

Cómo lanzarlo, desde esta carpeta:  python reentrenamiento.py
"""

import pickle

import pandas as pd

import modelo_unico as mu
import stock


def entrenar_con_todo(datos):
    """Entrena con toda la historia. Devuelve también qué series vio el modelo."""
    tabla = mu.crear_tabla(datos)
    filas = mu.filas_para_entrenar(tabla, corte=datos["date"].max())
    return {
        "modelo": mu.entrenar(filas),
        "modelos_stock": stock.entrenar_niveles(filas),
        "series": mu.listar_series(datos),
    }


if __name__ == "__main__":
    datos = pd.read_pickle("./train.pkl")
    guardado = entrenar_con_todo(datos)
    with open("./modelo_unico.pkl", "wb") as archivo:
        pickle.dump(guardado, archivo)
    print(f"Modelos entrenados con {len(guardado['series'])} series: modelo_unico.pkl")
