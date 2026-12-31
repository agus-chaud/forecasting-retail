"""
Tests de la carpeta Producción. Cada uno cuida un error que ya ocurrió (DEC-016).

Usan ventas inventadas, así que corren sin la base de datos.
Cómo lanzarlos, desde la raíz del repo:  python -m pytest
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CARPETA = Path(__file__).resolve().parents[1] / "Producción"
sys.path.insert(0, str(CARPETA))

import funciones as f  # noqa: E402
from preparar_datos import separar_datos  # noqa: E402

# Ventas medias por día: una serie grande y una chica, para que se note si se mezclan
NIVELES = {"FOODS_A": 100, "FOODS_B": 5}
TIENDA = "CA_3"


def crear_ventas(dias=150):
    """Ventas inventadas con más venta el fin de semana, una fila por producto y día."""
    azar = np.random.default_rng(0)
    fechas = pd.date_range("2015-01-01", periods=dias, name="date")
    tablas = []
    for item, nivel in NIVELES.items():
        finde = np.where(fechas.day_of_week >= 5, 1.4, 1.0)
        tablas.append(
            pd.DataFrame(
                {
                    "store_id": TIENDA,
                    "item_id": item,
                    "event_name_1": None,
                    "month": fechas.month,
                    "sell_price": 2.0,
                    "wday": (fechas.day_of_week + 2) % 7 + 1,
                    "weekday": fechas.day_name(),
                    "ventas": azar.poisson(nivel * finde),
                },
                index=fechas,
            )
        )
    return pd.concat(tablas)


@pytest.fixture(scope="module")
def carpeta_entrenada(tmp_path_factory):
    """Entrena una sola vez, en una carpeta temporal, y la comparten los tests."""
    carpeta = tmp_path_factory.mktemp("produccion")
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(carpeta)
        datos = crear_ventas()
        historia = datos.loc[datos.index <= "2015-05-22"]
        f.lanzar_entrenamiento(f.crear_variables(f.calidad_datos(historia)))
    return carpeta


def datos_a_predecir():
    """Los últimos 23 días: 15 conocidos y 8 a predecir."""
    datos = crear_ventas()
    return datos.loc[datos.index >= datos.index.max() - pd.Timedelta(days=22)]


def pronosticar(datos):
    """Corre el pronóstico de 8 días y lo devuelve ordenado por producto y fecha."""
    salida = f.forecast_recursivo(datos).reset_index()
    salida = salida.set_index(["item_id", "date"])["ventas"].sort_index()
    return salida.astype(int)


class ModeloFijo:
    """Modelo de mentira: siempre predice el mismo número."""

    feature_names_in_ = ["ventas_lag_1"]

    def __init__(self, valor):
        self.valor = valor

    def __getitem__(self, posicion):
        return self

    def predict(self, x):
        return np.full(len(x), self.valor)


def test_calidad_datos_conserva_el_producto():
    """Con pandas 3 se perdía la columna item_id y el entrenamiento fallaba."""
    assert "item_id" in f.calidad_datos(crear_ventas()).columns


def test_cada_producto_usa_sus_propios_encoders(carpeta_entrenada, monkeypatch):
    """Antes, todos los productos usaban los números del último entrenado."""
    monkeypatch.chdir(carpeta_entrenada)
    sabado = pd.DataFrame({"month": [3], "wday": [1], "weekday": ["Saturday"]})
    for item, nivel in NIVELES.items():
        _, ruta_te = f.rutas_encoders(f"{TIENDA}_{item}")
        with open(ruta_te, "rb") as archivo:
            valores = pickle.load(archivo).transform(sabado)
        # Los números tienen que parecerse a las ventas de ESE producto
        assert np.all((valores > nivel * 0.7) & (valores < nivel * 1.6))


def test_el_modelo_usa_todas_las_variables():
    """Antes se descartaban las dos primeras, que eran las más útiles."""
    azar = np.random.default_rng(0)
    x = pd.DataFrame(azar.normal(size=(100, 4)), columns=["a", "b", "c", "d"])
    modelo = f.modelizar(x, x["a"] * 2)
    assert list(modelo[0].feature_names_in_) == ["a", "b", "c", "d"]


@pytest.mark.parametrize("predicho, esperado", [(4.9, 5), (4.2, 4), (-1.3, 0)])
def test_redondea_al_entero_mas_cercano(
    carpeta_entrenada, monkeypatch, tmp_path, predicho, esperado
):
    """Antes 4,9 pasaba a 4. Tampoco puede haber ventas negativas."""
    producto = f"{TIENDA}_FOODS_A"
    monkeypatch.setattr(f, "CARPETA_ENCODERS", carpeta_entrenada / "encoders")
    monkeypatch.chdir(tmp_path)
    with open("lista_modelos_retail.pkl", "wb") as archivo:
        pickle.dump([(producto, ModeloFijo(predicho))], archivo)
    variables = f.crear_variables(f.calidad_datos(datos_a_predecir()))
    assert f.lanzar_ejecucion(variables)["prediccion"].tolist() == [esperado]


def test_el_orden_del_archivo_no_cambia_el_pronostico(carpeta_entrenada, monkeypatch):
    """Antes, con las filas en otro orden, se cruzaban los productos."""
    monkeypatch.chdir(carpeta_entrenada)
    datos = datos_a_predecir()
    al_reves = datos.sort_values("item_id", ascending=False, kind="stable")
    pd.testing.assert_series_equal(pronosticar(datos), pronosticar(al_reves))


def test_no_usa_las_ventas_del_futuro(carpeta_entrenada, monkeypatch):
    """Si cambian las ventas de los días a predecir, el pronóstico debe ser igual."""
    monkeypatch.chdir(carpeta_entrenada)
    datos = datos_a_predecir()
    alterados = datos.copy()
    futuro = alterados.index > alterados.index.max() - pd.Timedelta(days=8)
    alterados.loc[futuro, "ventas"] = 9999
    pd.testing.assert_series_equal(pronosticar(datos), pronosticar(alterados))


def test_preparar_datos_separa_bien():
    """Entrena hasta el corte, deja 23 días para producción y borra los 8 a predecir."""
    train, produccion = separar_datos(crear_ventas(), fin_train="2015-04-30")
    assert train.index.max() == pd.Timestamp("2015-04-30")
    assert produccion.index.nunique() == 23
    ultimos_8 = produccion.index.unique().sort_values()[-8:]
    assert (produccion.loc[produccion.index.isin(ultimos_8), "ventas"] == 0).all()
    assert (produccion.loc[~produccion.index.isin(ultimos_8), "ventas"] > 0).any()
