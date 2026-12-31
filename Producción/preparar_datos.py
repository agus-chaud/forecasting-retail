"""
Crea los dos archivos que necesitan reentrenamiento.py y ejecucion.py.

Parte de tablon_analitico.parquet (lo genera el notebook 01) y guarda en esta carpeta:

* train.pkl: la historia para entrenar, hasta FIN_TRAIN.
* DatosParaProduccion.csv: los últimos 23 días, de los cuales se predicen los 8 finales.

Cómo lanzarlo, desde esta carpeta:  python preparar_datos.py
"""

from pathlib import Path

import pandas as pd

RUTA_TABLON = Path("../02_datos/03_Entrenamiento/tablon_analitico.parquet")

# Último día de entrenamiento: el mismo corte que usan los notebooks (DEC-002)
FIN_TRAIN = "2015-11-10"

DIAS_A_PREDECIR = 8
# El modelo mira hasta 15 días hacia atrás, así que hacen falta 15 días conocidos
DIAS_DE_HISTORIA = 15


def separar_datos(tablon, fin_train=FIN_TRAIN):
    """Recibe el tablón con la fecha como índice y devuelve (train, produccion)."""
    # Sin precio = el producto todavía no se vendía en esa tienda (DEC-001)
    tablon = tablon.loc[tablon["sell_price"].notna()].sort_index(kind="stable")

    train = tablon.loc[tablon.index <= fin_train]

    fechas = tablon.index.unique().sort_values()
    produccion = tablon.loc[
        tablon.index >= fechas[-(DIAS_DE_HISTORIA + DIAS_A_PREDECIR)]
    ].copy()

    # Las ventas de los días a predecir se borran (quedan en 0): en la vida real
    # todavía no se conocen, y así es imposible usarlas por error.
    produccion.loc[produccion.index >= fechas[-DIAS_A_PREDECIR], "ventas"] = 0

    return train, produccion


if __name__ == "__main__":
    train, produccion = separar_datos(pd.read_parquet(RUTA_TABLON))
    train.to_pickle("./train.pkl")
    produccion.to_csv("./DatosParaProduccion.csv", sep=";", index_label="date")
    print(f"train.pkl: {len(train)} filas, hasta {train.index.max().date()}")
    print(
        f"DatosParaProduccion.csv: {len(produccion)} filas, "
        f"de {produccion.index.min().date()} a {produccion.index.max().date()}"
    )
