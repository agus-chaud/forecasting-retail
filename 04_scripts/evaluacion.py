"""
Una sola forma de medir todos los modelos del proyecto (DEC-018).

La prueba es siempre la misma: 13 momentos a lo largo de un año. En cada uno, el modelo
conoce las ventas hasta un día (el "corte"), predice los 8 días siguientes de las 20
series y se compara con lo que pasó. Todo queda dentro de train: no toca valid ni reserva.

Un "método" es una función que recibe (datos, corte) y devuelve una tabla con las columnas
store_id, item_id, date y pronostico. Para medir un modelo nuevo alcanza con escribir su
método y pasárselo a evaluar().
"""

import os
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

RAIZ = Path(__file__).resolve().parents[1]
RUTA_TABLON = RAIZ / "02_datos" / "03_Entrenamiento" / "tablon_analitico.parquet"
sys.path.insert(0, str(RAIZ / "Producción"))
sys.path.insert(0, str(RAIZ / "Producción" / "anterior"))

SERIE = ["store_id", "item_id"]  # una serie = una tienda + un producto
CLAVE = SERIE + ["date"]
FIN_TRAIN = pd.Timestamp("2015-11-10")  # DEC-002
HORIZONTE = 8  # días a predecir, como pide el caso
N_CORTES = 13  # 13 cortes cada 28 días cubren un año
DIAS_ENTRE_CORTES = 28


# ---------------------------------------------------------------------
# DATOS Y CORTES


def cargar_datos(ruta=RUTA_TABLON, hasta=FIN_TRAIN):
    """Lee el tablón, saca las filas sin precio (DEC-001) y corta en el fin de train."""
    datos = pd.read_parquet(ruta).reset_index()
    datos = datos.loc[datos["sell_price"].notna() & (datos["date"] <= hasta)]
    return datos.sort_values(CLAVE).reset_index(drop=True)


def crear_cortes(fin=FIN_TRAIN, n_cortes=N_CORTES, cada=DIAS_ENTRE_CORTES):
    """Últimos días conocidos de cada prueba, del más viejo al más nuevo."""
    ultimo = pd.Timestamp(fin) - pd.Timedelta(days=HORIZONTE)
    return [ultimo - pd.Timedelta(days=cada * n) for n in reversed(range(n_cortes))]


# Medición final: tres pronósticos sobre reserva (9 al 31 de diciembre de 2015). El último
# es el que hace Producción/. El día 16 cae en los dos primeros, porque 23 días no se
# dividen justo en tramos de 8.
CORTES_RESERVA = [pd.Timestamp(d) for d in ("2015-12-08", "2015-12-15", "2015-12-23")]
FIN_RESERVA = pd.Timestamp("2015-12-31")


def dias_a_predecir(corte):
    """Las 8 fechas que siguen al corte."""
    return pd.date_range(corte + pd.Timedelta(days=1), periods=HORIZONTE)


def ocultar_futuro(datos, corte):
    """Deja solo los 8 días a predecir como futuro, y con las ventas borradas (NaN)."""
    visibles = datos.loc[datos["date"] <= dias_a_predecir(corte)[-1]].copy()
    visibles["ventas"] = visibles["ventas"].astype(float)
    visibles.loc[visibles["date"] > corte, "ventas"] = np.nan
    return visibles


# ---------------------------------------------------------------------
# MÉTODOS


def _por_serie(datos, corte, pronosticar):
    """Aplica pronosticar(ventas_conocidas) a cada serie y arma la tabla de salida."""
    tablas = []
    for (tienda, producto), grupo in datos.groupby(SERIE):
        conocidas = grupo.loc[grupo["date"] <= corte].set_index("date")["ventas"]
        tablas.append(
            pd.DataFrame(
                {
                    "store_id": tienda,
                    "item_id": producto,
                    "date": dias_a_predecir(corte),
                    "pronostico": pronosticar(conocidas),
                }
            )
        )
    return pd.concat(tablas, ignore_index=True)


def semana_pasada(datos, corte):
    """Regla simple: cada día se predice igual al mismo día de la última semana conocida."""
    return _por_serie(
        datos, corte, lambda y: np.resize(y.iloc[-7:].to_numpy(), HORIZONTE)
    )


def media_4_semanas(datos, corte):
    """Regla simple: promedio de los últimos 4 iguales (los últimos 4 lunes, etc.)."""

    def promedio(y):
        return np.resize(y.iloc[-28:].to_numpy().reshape(4, 7).mean(axis=0), HORIZONTE)

    return _por_serie(datos, corte, promedio)


def _ola_anual(fechas):
    """Un par seno/coseno que dibuja una ola suave por año (Fourier K = 1, DEC-009)."""
    angulo = 2 * np.pi * fechas.dayofyear.to_numpy() / 365.25
    return np.column_stack([np.sin(angulo), np.cos(angulo)])


def _sarimax_una_serie(y):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y = y.asfreq("D")
    # 25 de diciembre: tienda cerrada, se reemplaza por la semana anterior (DEC-012)
    navidad = (y.index.month == 12) & (y.index.day == 25)
    y = y.where(~navidad, y.shift(7))

    futuro = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=HORIZONTE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ajuste = SARIMAX(
            y,
            exog=_ola_anual(y.index),
            order=(1, 0, 0),
            seasonal_order=(1, 0, 1, 7),
            trend="c",
        ).fit(disp=False, maxiter=200)
        pronostico = ajuste.forecast(HORIZONTE, exog=_ola_anual(futuro))
    return pronostico.clip(lower=0).to_numpy()


def sarimax(datos, corte):
    """El modelo elegido en el notebook 04 (DEC-015), ajustado a cada serie por separado."""
    return _por_serie(datos, corte, _sarimax_una_serie)


def modelo_anterior(datos, corte):
    """El código anterior de Producción/: un modelo por serie, pronóstico recursivo."""
    import funciones as f

    variables = SERIE + ["event_name_1", "month", "sell_price", "wday", "weekday"]
    tabla = datos.set_index("date")[variables + ["ventas"]]

    carpeta_original = os.getcwd()
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as carpeta,
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        os.chdir(carpeta)  # así no pisa los modelos guardados en Producción/
        try:
            historia = tabla.loc[tabla.index <= corte]
            f.lanzar_entrenamiento(f.crear_variables(f.calidad_datos(historia)))
            # Necesita 15 días conocidos; las ventas futuras van en 0 (no se conocen)
            ultimos = tabla.loc[tabla.index > corte - pd.Timedelta(days=15)].fillna(
                {"ventas": 0}
            )
            salida = f.forecast_recursivo(ultimos)
        finally:
            os.chdir(carpeta_original)
    salida = salida.loc[salida.index > corte].reset_index()
    return salida[CLAVE + ["ventas"]].rename(columns={"ventas": "pronostico"})


def modelo_unico(datos, corte):
    """Un solo modelo de árboles para las 20 series, pronóstico directo (DEC-019)."""
    import modelo_unico as mu

    tabla = mu.crear_tabla(datos)
    modelo = mu.entrenar(mu.filas_para_entrenar(tabla, corte))
    return mu.predecir(modelo, tabla, corte)


METODOS = {
    "semana pasada": semana_pasada,
    "media 4 semanas": media_4_semanas,
    "SARIMAX": sarimax,
    "modelo anterior": modelo_anterior,
    "modelo único": modelo_unico,
}


# ---------------------------------------------------------------------
# MEDICIÓN


def _una_prueba(nombre, metodo, datos, corte):
    pronostico = metodo(ocultar_futuro(datos, corte), corte)
    futuro = datos.loc[datos["date"].isin(dias_a_predecir(corte)), CLAVE + ["ventas"]]
    tabla = futuro.merge(pronostico, on=CLAVE, how="left", validate="1:1")
    if tabla["pronostico"].isna().any():
        raise ValueError(f"A '{nombre}' le faltan pronósticos en el corte {corte.date()}")
    return tabla.assign(metodo=nombre, corte=corte)


def evaluar(metodos, datos, cortes=None, procesos=1):
    """Corre cada método en cada corte. Devuelve una fila por método, serie y día."""
    cortes = crear_cortes() if cortes is None else cortes
    pruebas = Parallel(n_jobs=procesos)(
        delayed(_una_prueba)(nombre, metodo, datos, corte)
        for nombre, metodo in metodos.items()
        for corte in cortes
    )
    return pd.concat(pruebas, ignore_index=True)


def error_medio(resultados, por):
    """MAE (unidades por día) agrupado por las columnas `por`, con un método por columna."""
    error = (resultados["pronostico"] - resultados["ventas"]).abs()
    tabla = error.groupby([resultados[c] for c in por + ["metodo"]]).mean()
    return tabla.unstack("metodo")


def tabla_comparativa(resultados, referencia="semana pasada"):
    """
    La tabla única: una fila por método, del menor al mayor error.

    * error_medio: por cuántas unidades por día se equivoca, en promedio.
    * error_pct: el mismo error como % de las ventas.
    * sesgo: negativo si predice de menos, positivo si predice de más.
    * error_relativo: error de cada serie dividido por el de la referencia, y
      promediado (media geométrica). Menor que 1 = mejor que la referencia. Todas las
      series pesan igual, vendan 4 o 127 unidades por día.
    * series_ganadas y cortes_ganados: en cuántos le gana a la referencia.
    """
    diferencia = resultados["pronostico"] - resultados["ventas"]
    metodo = resultados["metodo"]
    por_serie = error_medio(resultados, SERIE)
    por_corte = error_medio(resultados, ["corte"])
    relativo = por_serie.div(por_serie[referencia], axis=0)
    ventas = resultados["ventas"].groupby(metodo).sum()

    tabla = pd.DataFrame(
        {
            "error_medio": diferencia.abs().groupby(metodo).mean(),
            "error_pct": 100 * diferencia.abs().groupby(metodo).sum() / ventas,
            "sesgo": diferencia.groupby(metodo).mean(),
            "error_relativo": np.exp(np.log(relativo).mean()),
            "series_ganadas": por_serie.lt(por_serie[referencia], axis=0).sum(),
            "cortes_ganados": por_corte.lt(por_corte[referencia], axis=0).sum(),
        }
    )
    return tabla.sort_values("error_medio")
