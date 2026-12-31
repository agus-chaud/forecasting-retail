"""
Un solo modelo de árboles para las 20 series (DEC-019).

La idea en tres pasos:

1. crear_tabla: arma una fila por cada combinación de serie, día en que se predice y
   cantidad de días hacia adelante (1 a 8). Cada fila resume lo que se sabía ese día.
2. entrenar: un único modelo aprende de las filas de todas las series juntas.
3. predecir: usa ese modelo para los 8 días que siguen al último día conocido.

Los datos entran siempre como una tabla con store_id, item_id, date, ventas y sell_price.
En los días a predecir, ventas va vacía (NaN).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

SERIE = ["store_id", "item_id"]
HORIZONTE = 8

# Lo que vendió la serie en los últimos días
VARIABLES_NIVEL = ["nivel", "media_7", "media_14", "media_56", "ultimo_dia", "variacion"]
# Qué pasó los mismos días de la semana (los últimos sábados, si se predice un sábado)
VARIABLES_SEMANA = ["mismo_dia_1", "mismo_dia_4"]
# El día que se predice
VARIABLES_CALENDARIO = ["dias_adelante", "dia_semana", "dia_mes", "mes", "precio_relativo"]
# Rachas sin ventas. Se probaron y no mejoraron el resultado, así que el modelo no las
# usa (notebook 06, DEC-020). Se calculan igual para poder repetir la prueba.
VARIABLES_CEROS = ["racha_ceros", "ceros_14", "ceros_56", "media_con_ventas"]

VARIABLES = ["serie"] + VARIABLES_NIVEL + VARIABLES_SEMANA + VARIABLES_CALENDARIO

PARAMETROS = {
    "loss": "absolute_error",  # se entrena para bajar la misma métrica con que se mide
    "max_iter": 300,
    "learning_rate": 0.05,
}


def es_navidad(fechas):
    """True los 25 de diciembre, cuando las tiendas cierran."""
    fechas = pd.DatetimeIndex(fechas)
    return (fechas.month == 12) & (fechas.day == 25)


def listar_series(datos):
    """Lista ordenada de series, por ejemplo ("CA_3", "FOODS_3_090")."""
    return sorted(set(zip(datos["store_id"], datos["item_id"])))


def _a_columnas(datos, valor):
    """Pasa a una tabla con una fila por fecha y una columna por serie."""
    tabla = datos.pivot(index="date", columns=SERIE, values=valor)
    return tabla.astype(float).asfreq("D")


def _racha_de_ceros(ventas):
    """Cuántos días seguidos lleva cada serie sin vender, contando hasta cada fecha."""
    cero = ventas == 0
    acumulado = cero.cumsum()
    # Al acumulado se le resta el valor que tenía el último día con ventas
    return acumulado - acumulado.where(~cero).ffill().fillna(0)


def crear_tabla(datos, conoce_precio_futuro=True):
    """
    Una fila por serie, día en que se predice ("origen") y días hacia adelante.

    Todas las variables de ventas miran del origen hacia atrás. Del día a predecir solo se
    usa lo que se conoce de antemano: el calendario y el precio. Si la empresa no fijó
    todavía los precios, conoce_precio_futuro=False usa el último conocido.
    """
    ventas = _a_columnas(datos, "ventas")
    precio = _a_columnas(datos, "sell_price")

    # Navidad no es demanda cero, es tienda cerrada: para las variables se reemplaza
    # por la semana anterior (DEC-012)
    historia = ventas.copy()
    navidad = es_navidad(historia.index)
    historia[navidad] = historia.shift(7)[navidad]

    nivel = historia.rolling(28).mean()
    # Todo se expresa en relación al nivel de cada serie: así un producto que vende 4 y
    # otro que vende 127 se pueden aprender juntos
    escala = nivel + 1

    por_origen = {
        "nivel": nivel,
        "media_7": historia.rolling(7).mean() / escala,
        "media_14": historia.rolling(14).mean() / escala,
        "media_56": historia.rolling(56, min_periods=28).mean() / escala,
        "ultimo_dia": historia / escala,
        "variacion": historia.rolling(28).std() / escala,
        "racha_ceros": _racha_de_ceros(historia),
        "ceros_14": (historia == 0).rolling(14).mean(),
        "ceros_56": (historia == 0).rolling(56, min_periods=28).mean(),
        "media_con_ventas": historia.where(historia > 0).rolling(56, min_periods=1).mean()
        / escala,
    }
    precio_habitual = precio.rolling(56, min_periods=1).median()

    tablas = []
    for dias in range(1, HORIZONTE + 1):
        # Último día conocido que cae el mismo día de la semana que el que se predice
        atras = -dias % 7
        mismos = [historia.shift(atras + 7 * k) for k in range(4)]
        variables = {
            **por_origen,
            "mismo_dia_1": mismos[0] / escala,
            "mismo_dia_4": sum(mismos) / 4 / escala,
            "precio_relativo": (precio.shift(-dias) if conoce_precio_futuro else precio)
            / precio_habitual,
            "ventas": ventas.shift(-dias),
        }
        tabla = pd.concat(
            {nombre: t.stack(SERIE, future_stack=True) for nombre, t in variables.items()},
            axis=1,
        ).reset_index()
        tablas.append(tabla.rename(columns={"date": "origen"}).assign(dias_adelante=dias))

    tabla = pd.concat(tablas, ignore_index=True)
    tabla["date"] = tabla["origen"] + pd.to_timedelta(tabla["dias_adelante"], unit="D")
    tabla["dia_semana"] = tabla["date"].dt.dayofweek
    tabla["dia_mes"] = tabla["date"].dt.day
    tabla["mes"] = tabla["date"].dt.month
    tabla["serie"] = tabla.groupby(SERIE).ngroup()  # un número por serie
    return tabla


def filas_para_entrenar(tabla, corte):
    """Filas cuyo resultado ya se conocía en el corte. Se excluye Navidad."""
    sirve = (
        (tabla["date"] <= corte)
        & tabla["ventas"].notna()
        & tabla["nivel"].notna()
        & ~es_navidad(tabla["date"])
    )
    return tabla.loc[sirve]


def entrenar(filas, variables=VARIABLES, parametros=PARAMETROS):
    """Entrena el modelo único. Devuelve el modelo ajustado."""
    escala = filas["nivel"] + 1
    modelo = HistGradientBoostingRegressor(
        categorical_features=["serie"],
        early_stopping=False,
        random_state=0,
        **parametros,
    )
    # Predice ventas / escala. El peso devuelve cada error a unidades reales.
    return modelo.fit(filas[variables], filas["ventas"] / escala, sample_weight=escala)


def predecir(modelo, tabla, corte, variables=VARIABLES):
    """Pronóstico de los 8 días que siguen al corte, en unidades enteras."""
    filas = tabla.loc[tabla["origen"] == corte].copy()
    pronostico = modelo.predict(filas[variables]) * (filas["nivel"] + 1)
    filas["pronostico"] = pronostico.clip(lower=0).round().astype(int)
    filas.loc[es_navidad(filas["date"]), "pronostico"] = 0  # tiendas cerradas
    columnas = SERIE + ["date", "pronostico"]
    return filas[columnas].sort_values(columnas[:3]).reset_index(drop=True)
