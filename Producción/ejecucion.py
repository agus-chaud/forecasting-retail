"""
Paso 3: calcula los próximos 8 días y guarda dos archivos:

* predicciones.csv: cuánto se espera vender.
* stock_por_nivel.csv: cuánto stock hace falta para que alcance 50, 80, 90 o 95 de cada
  100 días (DEC-022).

Cómo lanzarlo, desde esta carpeta:  python ejecucion.py
"""

import pickle

import pandas as pd

import modelo_unico as mu
import stock


def revisar_series(guardado, datos):
    """Frena si los productos no son los mismos que vio el modelo."""
    # El modelo identifica cada serie por un número. Si faltara una, los números se
    # correrían y se mezclarían los productos.
    if mu.listar_series(datos) != guardado["series"]:
        raise ValueError(
            "Las series de DatosParaProduccion.csv no son las del entrenamiento. "
            "Volvé a correr preparar_datos.py y reentrenamiento.py."
        )


def ultimo_dia_conocido(datos):
    return datos.loc[datos["ventas"].notna(), "date"].max()


def pronosticar(guardado, datos):
    """Predice los 8 días que siguen a la última fecha con ventas."""
    revisar_series(guardado, datos)
    corte = ultimo_dia_conocido(datos)
    pronostico = mu.predecir(guardado["modelo"], mu.crear_tabla(datos), corte)
    return pronostico.rename(columns={"pronostico": "ventas"})


def stock_necesario(guardado, datos):
    """Stock de esos mismos 8 días, con una columna por nivel de servicio."""
    revisar_series(guardado, datos)
    if "modelos_stock" not in guardado:
        raise ValueError(
            "modelo_unico.pkl es de una versión anterior, sin los modelos de stock. "
            "Volvé a correr reentrenamiento.py."
        )
    corte = ultimo_dia_conocido(datos)
    return stock.calcular_stock(guardado["modelos_stock"], mu.crear_tabla(datos), corte)


if __name__ == "__main__":
    with open("./modelo_unico.pkl", "rb") as archivo:
        guardado = pickle.load(archivo)
    datos = pd.read_csv("./DatosParaProduccion.csv", sep=";", parse_dates=["date"])

    salidas = {
        "predicciones.csv": pronosticar(guardado, datos)[["date"] + mu.SERIE + ["ventas"]],
        "stock_por_nivel.csv": stock_necesario(guardado, datos),
    }
    for nombre, salida in salidas.items():
        salida = salida.set_index(["date"] + mu.SERIE).sort_index().reset_index()
        salida.to_csv(f"./{nombre}", index=False)
        print(
            f"{nombre}: {len(salida)} filas, "
            f"de {salida['date'].min().date()} a {salida['date'].max().date()}"
        )
