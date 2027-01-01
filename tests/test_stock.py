"""
Tests del stock por nivel de servicio (DEC-022). Usan ventas inventadas.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "04_scripts"))
sys.path.insert(0, str(RAIZ / "Producción"))

import evaluacion as ev  # noqa: E402
import evaluacion_stock as es  # noqa: E402
import stock  # noqa: E402
from ejecucion import stock_necesario  # noqa: E402
from preparar_datos import separar_datos  # noqa: E402
from reentrenamiento import entrenar_con_todo  # noqa: E402

COLUMNAS = ["stock_50", "stock_80", "stock_90", "stock_95"]


def crear_tablon(fin="2015-12-31"):
    """Dos productos con ventas al azar alrededor de 100 y de 5 por día."""
    azar = np.random.default_rng(0)
    fechas = pd.date_range(end=fin, periods=300, name="date")
    tablas = [
        pd.DataFrame({"ventas": azar.poisson(media, 300)}, index=fechas).assign(
            store_id="CA_3", item_id=item, sell_price=2.0
        )
        for item, media in {"GRANDE": 100, "CHICA": 5}.items()
    ]
    return pd.concat(tablas)


@pytest.fixture(scope="module")
def corrida():
    """Corre preparar, entrenar y calcular el stock una sola vez."""
    train, produccion = separar_datos(crear_tablon())
    guardado = entrenar_con_todo(train)
    return guardado, produccion, stock_necesario(guardado, produccion)


def test_mas_servicio_nunca_pide_menos_stock(corrida):
    salida = corrida[2]
    assert len(salida) == 2 * 8
    assert (salida[COLUMNAS].diff(axis=1).iloc[:, 1:] >= 0).all().all()
    sin_navidad = salida[salida["date"] != "2015-12-25"]
    assert sin_navidad["stock_95"].mean() > sin_navidad["stock_50"].mean()


def test_navidad_no_necesita_stock(corrida):
    navidad = corrida[2].loc[lambda t: t["date"] == "2015-12-25"]
    assert len(navidad) == 2
    assert (navidad[COLUMNAS] == 0).all().all()


def test_avisa_si_el_modelo_guardado_es_viejo(corrida):
    guardado, produccion, _ = corrida
    viejo = {k: v for k, v in guardado.items() if k != "modelos_stock"}
    with pytest.raises(ValueError, match="reentrenamiento.py"):
        stock_necesario(viejo, produccion)


def test_a_unidades_redondea_arriba_y_ordena():
    valores = pd.DataFrame({"stock_80": [24.3, 30.2, -1.0], "stock_90": [24.0000000001, 28.0, 0.4]})
    # 1ª fila: 24,3 necesita 25, y el nivel 90 no puede quedar en 24
    assert stock.a_unidades(valores).to_numpy().tolist() == [[25, 25], [31, 31], [0, 1]]


def test_medidas_calculadas_a_mano():
    """Nivel 90, stock 10. Vender 10 alcanza justo; vender 12 deja 2 afuera."""
    tabla = pd.DataFrame({"nivel": 90, "stock": 10, "ventas": [10, 7, 12]})
    medidas = es.agregar_medidas(tabla)
    assert medidas["alcanza"].tolist() == [100, 100, 0]
    assert medidas["sobra"].tolist() == [0, 3, 0]
    assert medidas["falta"].tolist() == [0, 0, 2]
    assert medidas["perdida"].tolist() == pytest.approx([0, 0.3, 1.8])


def test_percentil_simple_no_mira_el_futuro():
    """Con ventas 1 a 56 en las últimas 8 semanas, el del medio es 28,5: hacen falta 29."""
    fechas = pd.date_range("2015-01-01", periods=64)
    datos = pd.DataFrame({"date": fechas, "ventas": np.arange(1, 65), "sell_price": 2.0})
    datos = datos.assign(store_id="CA_3", item_id="A")
    salida = es.percentil_simple(datos, fechas[55])
    assert salida["stock_50"].tolist() == [29] * 8
    assert salida["date"].min() == fechas[56]


def test_el_modelo_no_mira_el_futuro():
    """Con otras ventas futuras, el stock tiene que ser idéntico."""
    corte = pd.Timestamp("2015-10-01")
    datos = crear_tablon(fin="2015-10-09").reset_index()
    otro = datos.copy()
    otro.loc[otro["date"] > corte, "ventas"] = 9999
    pedidos = [es.modelo_por_nivel(d, corte) for d in (datos, otro)]
    pd.testing.assert_frame_equal(*pedidos)


def test_avisa_si_falta_un_dia():
    datos = crear_tablon().reset_index()

    def incompleto(datos, corte):
        return es.percentil_simple(datos, corte).iloc[1:]

    with pytest.raises(ValueError, match="faltan días"):
        es.evaluar({"incompleto": incompleto}, datos, cortes=[pd.Timestamp("2015-10-01")])
