"""
Cuánto stock hace falta para que alcance 50, 80, 90 o 95 de cada 100 días (DEC-022).

El modelo único predice un solo número: la venta "del medio". Acá se entrena un modelo por
cada nivel de servicio, con las mismas variables y la misma tabla. Lo único que cambia es
qué error se castiga más:

* nivel 50: quedarse corto y pasarse pesan igual (es el modelo único).
* nivel 90: quedarse corto pesa 9 veces más que pasarse, así que predice más alto.

A esto se le llama regresión por cuantiles.
"""

import numpy as np

import modelo_unico as mu

NIVELES_SERVICIO = [50, 80, 90, 95]  # de cada 100 días, en cuántos tiene que alcanzar


def entrenar_niveles(filas, niveles=NIVELES_SERVICIO):
    """Un modelo por nivel de servicio. Devuelve {nivel: modelo}."""
    return {
        nivel: mu.entrenar(
            filas, parametros={**mu.PARAMETROS, "loss": "quantile", "quantile": nivel / 100}
        )
        for nivel in niveles
    }


def a_unidades(valores):
    """
    Convierte las predicciones (una columna por nivel, de menor a mayor) en stock.

    Se redondea para arriba: si hacen falta 24,3 unidades, con 24 no alcanza. Y como cada
    nivel es un modelo aparte, a veces el de 90 queda por debajo del de 80: en ese caso se
    usa el más alto de los dos, porque más servicio no puede pedir menos stock.
    """
    # El round(6) evita que un 24,0000001 por error de cálculo se convierta en 25
    enteros = np.ceil(valores.clip(lower=0).round(6))
    return enteros.cummax(axis=1).astype(int)


def calcular_stock(modelos, tabla, corte):
    """Stock para cada uno de los 8 días que siguen al corte: una columna por nivel."""
    filas = tabla.loc[tabla["origen"] == corte]
    salida = filas[mu.SERIE + ["date"]].copy()
    for nivel, modelo in modelos.items():
        salida[f"stock_{nivel}"] = modelo.predict(filas[mu.VARIABLES]) * (filas["nivel"] + 1)
    columnas = [f"stock_{nivel}" for nivel in modelos]
    salida[columnas] = a_unidades(salida[columnas])
    salida.loc[mu.es_navidad(salida["date"]), columnas] = 0  # tiendas cerradas
    return salida.sort_values(mu.SERIE + ["date"]).reset_index(drop=True)
