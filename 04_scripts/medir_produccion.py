"""
Mide cuánto se equivoca el código de Producción/ en 8 momentos de 2015.

En cada momento entrena con lo que se conocía hasta ese día, predice los 8 días
siguientes de las 20 series y compara con lo que pasó. Al lado muestra el error de
una regla simple: repetir la semana pasada.

Todas las fechas están dentro de train, así que no toca valid ni reserva (DEC-002).

Cómo lanzarlo, desde la raíz del repo:  python 04_scripts/medir_produccion.py
"""

import os
import sys
import tempfile
import warnings
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RUTA_TABLON = RAIZ / "02_datos" / "03_Entrenamiento" / "tablon_analitico.parquet"
sys.path.insert(0, str(RAIZ / "Producción"))

import funciones as f  # noqa: E402

HORIZONTE = 8
N_CORTES = 8
DIAS_ENTRE_CORTES = 42  # seis semanas, para cubrir de enero a noviembre
ULTIMO_DIA = pd.Timestamp("2015-11-10")  # fin de train
CLAVE = ["store_id", "item_id"]
VARIABLES = CLAVE + ["event_name_1", "month", "sell_price", "wday", "weekday", "ventas"]


def pronosticar(tablon, fin):
    """Pronóstico de Producción/ para los 8 días que terminan en `fin`."""
    corte = fin - pd.Timedelta(days=HORIZONTE)  # último día conocido
    train = tablon.loc[tablon.index <= corte]
    f.lanzar_entrenamiento(f.crear_variables(f.calidad_datos(train)))

    desde = corte - pd.Timedelta(days=15)
    datos = tablon.loc[(tablon.index > desde) & (tablon.index <= fin)].copy()
    datos.loc[datos.index > corte, "ventas"] = 0  # el futuro no se conoce
    salida = f.forecast_recursivo(datos)
    salida = salida.loc[salida.index > corte].reset_index()
    return salida[["date"] + CLAVE + ["ventas"]].rename(
        columns={"ventas": "produccion"}
    )


def semana_pasada(tablon, fin):
    """Regla simple: cada día se pronostica con el mismo día de la última semana conocida."""
    corte = fin - pd.Timedelta(days=HORIZONTE)
    ventas = tablon.reset_index()[["date"] + CLAVE + ["ventas"]]
    tablas = []
    for dia in range(1, HORIZONTE + 1):
        fecha = corte + pd.Timedelta(days=dia)
        # Para el día 8 no alcanza con ir 7 días atrás: ese día tampoco se conoce
        atras = 7 if dia <= 7 else 14
        copia = ventas.loc[ventas["date"] == fecha - pd.Timedelta(days=atras)]
        tablas.append(copia.assign(date=fecha))
    return pd.concat(tablas).rename(columns={"ventas": "semana_pasada"})


def main():
    warnings.filterwarnings("ignore")
    tablon = pd.read_parquet(RUTA_TABLON)
    tablon = tablon.loc[tablon["sell_price"].notna(), VARIABLES]

    resultados = []
    os.chdir(tempfile.mkdtemp())  # los modelos de prueba no pisan los de Producción/
    for n in reversed(range(N_CORTES)):
        fin = ULTIMO_DIA - pd.Timedelta(days=DIAS_ENTRE_CORTES * n)
        real = tablon.reset_index()[["date"] + CLAVE + ["ventas"]]
        tabla = (
            pronosticar(tablon, fin)
            .merge(semana_pasada(tablon, fin), on=["date"] + CLAVE, validate="1:1")
            .merge(real, on=["date"] + CLAVE, validate="1:1")
        )
        resultados.append(tabla.assign(fin=fin.date()))
        print(f"Listo el corte que termina el {fin.date()}", flush=True)

    todo = pd.concat(resultados)
    metodos = ["produccion", "semana_pasada"]
    errores = todo[metodos].astype(float).sub(todo["ventas"], axis=0)
    print("\nError medio (unidades por día) en cada corte:")
    print(errores.abs().groupby(todo["fin"]).mean().round(1).to_string())
    print("\nResumen de los 8 cortes:")
    resumen = pd.DataFrame(
        {
            "error_medio": errores.abs().mean(),
            "error_%_de_las_ventas": 100 * errores.abs().sum() / todo["ventas"].sum(),
            "sesgo": errores.mean(),  # negativo = predice de menos
        }
    )
    print(resumen.round(1).to_string())


if __name__ == "__main__":
    main()
