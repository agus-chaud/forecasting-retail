"""
Tests de la medición común (04_scripts/evaluacion.py, DEC-018).

Si la forma de medir tiene un error, todas las comparaciones entre modelos quedan mal.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_scripts"))

import evaluacion as ev  # noqa: E402

CORTE = pd.Timestamp("2015-03-01")


@pytest.fixture
def datos():
    """Dos series inventadas. En "A" las ventas son 0, 1, 2, 3... para calcular a mano."""
    fechas = pd.date_range("2015-01-01", periods=80)
    a = pd.DataFrame({"item_id": "A", "date": fechas, "ventas": np.arange(80)})
    b = pd.DataFrame({"item_id": "B", "date": fechas, "ventas": 10})
    return pd.concat([a, b], ignore_index=True).assign(store_id="CA_3")


def adivino(datos_completos):
    """Método tramposo que conoce el futuro: su error tiene que ser 0."""

    def metodo(datos, corte):
        dias = datos_completos["date"].isin(ev.dias_a_predecir(corte))
        tabla = datos_completos.loc[dias, ev.CLAVE + ["ventas"]]
        return tabla.rename(columns={"ventas": "pronostico"})

    return metodo


def test_los_cortes_cubren_un_año_dentro_de_train():
    cortes = ev.crear_cortes()
    assert len(cortes) == 13
    assert ev.dias_a_predecir(cortes[-1])[-1] == ev.FIN_TRAIN
    assert (cortes[-1] - cortes[0]).days == 12 * 28


def test_el_metodo_no_ve_las_ventas_del_futuro(datos):
    """Las ventas a predecir llegan borradas, y no llega nada posterior a los 8 días."""
    visibles = ev.ocultar_futuro(datos, CORTE)
    futuro = visibles["date"] > CORTE
    assert visibles.loc[futuro, "ventas"].isna().all()
    assert visibles.loc[~futuro, "ventas"].notna().all()
    assert visibles["date"].max() == ev.dias_a_predecir(CORTE)[-1]


def test_reglas_simples_calculadas_a_mano(datos):
    """El último día conocido, la serie A vende 59 (y 53 seis días antes)."""
    semana = ev.semana_pasada(datos, CORTE).query("item_id == 'A'")["pronostico"]
    assert semana.tolist() == [53, 54, 55, 56, 57, 58, 59, 53]
    media = ev.media_4_semanas(datos, CORTE).query("item_id == 'A'")["pronostico"]
    # Día 1: promedio de 53, 46, 39 y 32
    assert media.iloc[0] == 42.5


def test_un_pronostico_perfecto_tiene_error_cero(datos):
    metodos = {"semana pasada": ev.semana_pasada, "adivino": adivino(datos)}
    tabla = ev.tabla_comparativa(ev.evaluar(metodos, datos, cortes=[CORTE]).query("item_id == 'A'"))
    assert tabla.index[0] == "adivino"
    assert tabla.loc["adivino", "error_medio"] == 0
    # La serie crece 1 por día: copiar 7 días atrás falla por 7, y el día 8 por 14
    assert tabla.loc["semana pasada", "error_medio"] == (7 * 7 + 14) / 8
    assert tabla.loc["semana pasada", "sesgo"] < 0


def test_avisa_si_faltan_pronosticos(datos):
    """Un método que se saltea series no puede salir favorecido."""

    def incompleto(datos, corte):
        return ev.semana_pasada(datos, corte).query("item_id == 'A'")

    with pytest.raises(ValueError, match="faltan pronósticos"):
        ev.evaluar({"incompleto": incompleto}, datos, cortes=[CORTE])
