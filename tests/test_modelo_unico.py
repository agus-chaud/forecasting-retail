"""
Tests del modelo único y de los tres pasos de Producción/ (DEC-019 a DEC-021).

Usan ventas inventadas, así que corren sin la base de datos.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Producción"))

import modelo_unico as mu  # noqa: E402
from ejecucion import pronosticar  # noqa: E402
from preparar_datos import separar_datos  # noqa: E402
from reentrenamiento import entrenar_con_todo  # noqa: E402

FIN = pd.Timestamp("2015-12-31")
CORTE = pd.Timestamp("2015-12-23")  # los 8 días siguientes incluyen Navidad
NIVELES = {"GRANDE": 100, "CHICA": 5}


def crear_tablon():
    """Dos productos, uno que vende 100 por día y otro 5, con más venta el fin de semana."""
    azar = np.random.default_rng(0)
    fechas = pd.date_range(end=FIN, periods=250, name="date")
    tablas = []
    for item, nivel in NIVELES.items():
        media = nivel * np.where(fechas.day_of_week >= 5, 1.5, 1.0)
        ventas = pd.DataFrame({"ventas": azar.poisson(media)}, index=fechas)
        tablas.append(ventas.assign(store_id="CA_3", item_id=item, sell_price=2.0))
    return pd.concat(tablas)


@pytest.fixture(scope="module")
def corrida():
    """Corre los tres pasos una sola vez: preparar, entrenar y predecir."""
    train, produccion = separar_datos(crear_tablon())
    guardado = entrenar_con_todo(train)
    return train, produccion, guardado, pronosticar(guardado, produccion)


def test_preparar_datos_no_filtra_el_futuro(corrida):
    """Se entrena hasta el corte y los 8 días a predecir llegan sin ventas."""
    train, produccion, _, _ = corrida
    assert train["date"].max() == CORTE
    futuro = produccion["date"] > CORTE
    assert produccion.loc[futuro, "ventas"].isna().all()
    assert produccion.loc[~futuro, "ventas"].notna().all()


def test_predice_8_dias_por_serie(corrida):
    salida = corrida[3]
    assert len(salida) == 2 * 8
    assert salida["date"].min() == CORTE + pd.Timedelta(days=1)
    assert salida["date"].max() == FIN


def test_navidad_se_predice_en_cero(corrida):
    """Las tiendas cierran el 25 de diciembre. Los demás días no pueden quedar en 0."""
    salida = corrida[3]
    es_navidad = salida["date"] == "2015-12-25"
    assert (salida.loc[es_navidad, "ventas"] == 0).all()
    assert (salida.loc[~es_navidad, "ventas"] > 0).all()


def test_un_solo_modelo_respeta_el_nivel_de_cada_serie(corrida):
    """Que aprendan juntas no quiere decir que se predigan iguales."""
    salida = corrida[3].loc[lambda t: t["date"] != "2015-12-25"]
    media = salida.groupby("item_id")["ventas"].mean()
    for item, nivel in NIVELES.items():
        assert nivel * 0.8 < media[item] < nivel * 1.6


def test_las_ventas_del_futuro_no_cambian_nada():
    """Fuga de información: con otro futuro, el pronóstico debe ser idéntico."""
    datos = crear_tablon().reset_index()
    otro_futuro = datos.copy()
    otro_futuro.loc[otro_futuro["date"] > CORTE, "ventas"] = 9999

    def pronostico(d):
        tabla = mu.crear_tabla(d)
        modelo = mu.entrenar(mu.filas_para_entrenar(tabla, CORTE))
        return mu.predecir(modelo, tabla, CORTE)

    pd.testing.assert_frame_equal(pronostico(datos), pronostico(otro_futuro))


def test_variables_calculadas_a_mano():
    """Ventas 0, 1, 2, 3... El origen es el día en que se venden 69."""
    fechas = pd.date_range("2015-01-01", periods=80)
    datos = pd.DataFrame({"date": fechas, "ventas": np.arange(80.0), "sell_price": 2.0})
    tabla = mu.crear_tabla(datos.assign(store_id="CA_3", item_id="A"))
    fila = tabla.loc[tabla["origen"] == fechas[69]].set_index("dias_adelante")

    nivel = np.arange(42, 70).mean()  # promedio de los últimos 28 días
    assert fila.loc[1, "nivel"] == pytest.approx(nivel)
    # Día 1 (vende 70): el mismo día de la semana pasada vendió 63
    assert fila.loc[1, "mismo_dia_1"] * (nivel + 1) == pytest.approx(63)
    # Día 7 (vende 76): vendió 69, el último día conocido
    assert fila.loc[7, "mismo_dia_1"] * (nivel + 1) == pytest.approx(69)
    # Día 8 (vende 77): 70 todavía no se conoce, así que va dos semanas atrás
    assert fila.loc[8, "mismo_dia_1"] * (nivel + 1) == pytest.approx(63)
    assert fila.loc[8, "ventas"] == 77


def test_racha_de_ceros():
    ventas = pd.DataFrame({"a": [5, 0, 0, 3, 0, 0, 0]})
    assert mu._racha_de_ceros(ventas)["a"].tolist() == [0, 1, 2, 0, 1, 2, 3]


def test_avisa_si_falta_una_serie(corrida):
    """Si falta un producto, los números de serie se correrían y se mezclarían."""
    _, produccion, guardado, _ = corrida
    with pytest.raises(ValueError, match="no son las del entrenamiento"):
        pronosticar(guardado, produccion.loc[produccion["item_id"] != "CHICA"])
