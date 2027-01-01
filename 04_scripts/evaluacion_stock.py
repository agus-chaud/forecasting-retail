"""
Mide si el stock calculado para cada nivel de servicio alcanza lo que promete (DEC-022).

Usa los mismos 13 momentos de un año que evaluacion.py (DEC-018). Cambia la pregunta: en vez
de "¿por cuánto se equivoca?", "¿en qué porcentaje de los días alcanzó el stock?".

Un "método" es una función que recibe (datos, corte) y devuelve una tabla con store_id,
item_id, date y una columna stock_50, stock_80... por cada nivel.

Cómo lanzarlo, desde la raíz del repo:  python 04_scripts/evaluacion_stock.py
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import evaluacion as ev  # también agrega Producción/ a las rutas de Python
import modelo_unico as mu
import stock

DIAS_PERCENTIL = 56


# ---------------------------------------------------------------------
# MÉTODOS


def percentil_simple(datos, corte):
    """
    Regla simple, sin modelo: mirar las últimas 8 semanas de cada serie.

    Para el nivel 90 usa el número que alcanzó en 90 de cada 100 de esos días. Es el mismo
    stock para los 8 días.
    """
    desde = corte - pd.Timedelta(days=DIAS_PERCENTIL)
    ultimos = datos.loc[(datos["date"] > desde) & (datos["date"] <= corte)]
    cuantiles = [nivel / 100 for nivel in stock.NIVELES_SERVICIO]
    tabla = ultimos.groupby(ev.SERIE)["ventas"].quantile(cuantiles).unstack()
    tabla.columns = [f"stock_{nivel}" for nivel in stock.NIVELES_SERVICIO]
    dias = pd.DataFrame({"date": ev.dias_a_predecir(corte)})
    return stock.a_unidades(tabla).reset_index().merge(dias, how="cross")


def modelo_por_nivel(datos, corte):
    """El de Producción/: un modelo por cuantil."""
    tabla = mu.crear_tabla(datos)
    modelos = stock.entrenar_niveles(mu.filas_para_entrenar(tabla, corte))
    return stock.calcular_stock(modelos, tabla, corte)


METODOS = {"percentil simple": percentil_simple, "modelo por nivel": modelo_por_nivel}


# ---------------------------------------------------------------------
# MEDICIÓN


def _una_prueba(nombre, metodo, datos, corte):
    pedido = metodo(ev.ocultar_futuro(datos, corte), corte)
    pedido = pedido.melt(ev.CLAVE, var_name="nivel", value_name="stock")
    pedido["nivel"] = pedido["nivel"].str.removeprefix("stock_").astype(int)

    futuro = datos.loc[datos["date"].isin(ev.dias_a_predecir(corte)), ev.CLAVE + ["ventas"]]
    tabla = futuro.merge(pedido, on=ev.CLAVE, how="left")
    if len(tabla) != len(futuro) * len(stock.NIVELES_SERVICIO) or tabla["stock"].isna().any():
        raise ValueError(f"A '{nombre}' le faltan días o niveles en el corte {corte.date()}")
    return tabla.assign(metodo=nombre, corte=corte)


def evaluar(metodos, datos, cortes=None, procesos=1):
    """Corre cada método en cada corte. Una fila por método, serie, día y nivel."""
    cortes = ev.crear_cortes() if cortes is None else cortes
    pruebas = Parallel(n_jobs=procesos)(
        delayed(_una_prueba)(nombre, metodo, datos, corte)
        for nombre, metodo in metodos.items()
        for corte in cortes
    )
    return agregar_medidas(pd.concat(pruebas, ignore_index=True))


def agregar_medidas(tabla):
    """
    Qué pasó cada día con ese stock. Cada día se mira solo: lo que sobra no pasa al siguiente.

    * alcanza: 100 si las ventas no superaron el stock, 0 si lo superaron.
    * sobra y falta: unidades de más o de menos.
    * perdida: el error que minimiza cada modelo (pérdida de cuantil o "pinball"). En el
      nivel 90, cada unidad que falta cuesta 0,9 y cada una que sobra, 0,1. Sirve para
      comparar métodos: menor es mejor.
    """
    diferencia = tabla["stock"] - tabla["ventas"]
    sobra, falta = diferencia.clip(lower=0), (-diferencia).clip(lower=0)
    peso = tabla["nivel"] / 100
    return tabla.assign(
        alcanza=np.where(diferencia >= 0, 100.0, 0.0),
        sobra=sobra,
        falta=falta,
        perdida=peso * falta + (1 - peso) * sobra,
    )


def resumen(resultados, por=("metodo", "nivel")):
    """Promedio por día de cada medida."""
    medidas = ["alcanza", "stock", "sobra", "falta", "perdida"]
    return resultados.groupby(list(por))[medidas].mean()


def main():
    print("Midiendo 13 momentos; tarda unos minutos...", flush=True)
    resultados = evaluar(METODOS, ev.cargar_datos(), procesos=4)
    print("\nalcanza = % de días en que el stock cubrió las ventas; lo demás, unidades por día")
    print(resumen(resultados).round(1).to_string())


if __name__ == "__main__":
    main()
