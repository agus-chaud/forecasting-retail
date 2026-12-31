"""
Paso 2: entrena el modelo único con train.pkl y lo guarda en modelo_unico.pkl.

Cómo lanzarlo, desde esta carpeta:  python reentrenamiento.py
"""

import pickle

import pandas as pd

import modelo_unico as mu


def entrenar_con_todo(datos):
    """Entrena con toda la historia. Guarda también qué series vio el modelo."""
    tabla = mu.crear_tabla(datos)
    modelo = mu.entrenar(mu.filas_para_entrenar(tabla, corte=datos["date"].max()))
    return {"modelo": modelo, "series": mu.listar_series(datos)}


if __name__ == "__main__":
    datos = pd.read_pickle("./train.pkl")
    guardado = entrenar_con_todo(datos)
    with open("./modelo_unico.pkl", "wb") as archivo:
        pickle.dump(guardado, archivo)
    print(f"Modelo entrenado con {len(guardado['series'])} series: modelo_unico.pkl")
