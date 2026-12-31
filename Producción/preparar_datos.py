"""
Paso 1: crea los dos archivos que necesitan reentrenamiento.py y ejecucion.py.

Parte de tablon_analitico.parquet (lo genera el notebook 01) y guarda en esta carpeta:

* train.pkl: toda la historia conocida, para entrenar.
* DatosParaProduccion.csv: los últimos días conocidos y los 8 días a predecir, con las
  ventas de esos 8 vacías.

Cómo lanzarlo, desde esta carpeta:  python preparar_datos.py
"""

from pathlib import Path

import pandas as pd

from modelo_unico import HORIZONTE, SERIE

RUTA_TABLON = Path("../02_datos/03_Entrenamiento/tablon_analitico.parquet")
COLUMNAS = SERIE + ["date", "ventas", "sell_price"]

# El modelo mira 56 días hacia atrás, más 7 para reemplazar la Navidad
DIAS_DE_HISTORIA = 63


def separar_datos(tablon):
    """Recibe el tablón con la fecha como índice y devuelve (train, produccion)."""
    # Sin precio = el producto todavía no se vendía en esa tienda (DEC-001)
    datos = tablon.loc[tablon["sell_price"].notna()].reset_index()[COLUMNAS]
    datos = datos.sort_values(SERIE + ["date"]).reset_index(drop=True)

    corte = datos["date"].max() - pd.Timedelta(days=HORIZONTE)  # último día conocido
    train = datos.loc[datos["date"] <= corte]

    desde = corte - pd.Timedelta(days=DIAS_DE_HISTORIA)
    produccion = datos.loc[datos["date"] > desde].copy()
    # En la vida real estas ventas todavía no existen: se dejan vacías para que sea
    # imposible usarlas por error
    produccion["ventas"] = produccion["ventas"].astype(float)
    produccion.loc[produccion["date"] > corte, "ventas"] = float("nan")
    return train, produccion


if __name__ == "__main__":
    train, produccion = separar_datos(pd.read_parquet(RUTA_TABLON))
    train.to_pickle("./train.pkl")
    produccion.to_csv("./DatosParaProduccion.csv", sep=";", index=False)
    print(f"train.pkl: {len(train)} filas, hasta {train['date'].max().date()}")
    print(
        f"DatosParaProduccion.csv: {len(produccion)} filas, "
        f"de {produccion['date'].min().date()} a {produccion['date'].max().date()}"
    )
