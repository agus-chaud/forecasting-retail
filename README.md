# Forecasting de ventas retail

Predicción de las ventas diarias de los próximos 8 días para 10 productos en 2 tiendas (20 series), con tres años de historia de un hipermercado (2013 a 2015).

**Resultado:** un solo modelo para las 20 series se equivoca **7,5 unidades por día**, un **29 % menos** que repetir la semana pasada y un 10 % menos que los 20 modelos separados que había antes.

![Ventas reales y pronósticos de diciembre de 2015](06_resultados/pronostico_reserva.png)

| Método | Error medio en 13 momentos de un año | Error medio en datos reservados (diciembre de 2015) |
|---|---|---|
| **Modelo único (el actual)** | **7,5** | **5,6** |
| Modelo anterior: uno por serie | 8,3 | 9,1 |
| SARIMAX | 9,3 | 9,8 |
| Media de las últimas 4 semanas | 10,5 | 11,2 |
| Repetir la semana pasada | 10,6 | 8,8 |

El error está en unidades por día (MAE). Los datos reservados se usaron una sola vez, al final. Las dos columnas no se comparan entre sí, porque en diciembre se vendió menos.

**¿Y cuánto stock tener?** El proyecto también calcula cuántas unidades hacen falta según cada cuántos días se acepta quedarse corto, sin suponer costos:

| Nivel de servicio | Alcanzó de verdad | Stock por día | Sobra por día |
|---|---|---|---|
| 80 | 82 % de los días | 33,8 | 8,2 |
| **90** | **91 %** | **38,7** | **12,2** |
| 95 | 94 % | 43,2 | 16,3 |

En el nivel 90 sobra un **27 % menos** que con una regla simple que cubre casi los mismos días. Son promedios por serie en los mismos 13 momentos.

## La historia en seis pasos

1. **Entender los datos.** Había series con hasta 361 días seguidos en cero y tiendas cerradas en Navidad: ceros que no son falta de demanda.
2. **Empezar por lo simple.** Un SARIMAX sobre la serie más limpia ganaba en las pruebas, pero perdió contra un promedio simple al medirlo en un mes nuevo. Quedó documentado así.
3. **Corregir el código de producción.** Tenía errores que no lo hacían fallar, pero empeoraban el pronóstico. El principal: los 20 productos usaban las transformaciones aprendidas del último. Corregirlos bajó el error de 9,6 a 8,4 en la prueba de ese momento.
4. **Medir todo con la misma vara.** 13 momentos de un año, 20 series, 8 días y dos reglas simples como referencia.
5. **Reemplazar 20 modelos por uno.** Aprende de todos los productos juntos y ganó también en los datos reservados.
6. **Pasar del pronóstico al stock.** Un modelo por nivel de servicio, y la comprobación de que cada nivel alcanza lo que promete.

## Qué se puede ver acá

| Tema | Dónde |
|---|---|
| Modelo global con pronóstico directo | [`Producción/modelo_unico.py`](Producción/modelo_unico.py) |
| Comparación de variantes, importancia de variables y medición final | [notebook 06](03_notebooks/06_Modelo_Unico.ipynb) |
| Regresión por cuantiles para decidir stock, y su calibración | [`Producción/stock.py`](Producción/stock.py) y [notebook 07](03_notebooks/07_Stock_Nivel_Servicio.ipynb) |
| Backtesting sin fuga de información | [`04_scripts/evaluacion.py`](04_scripts/evaluacion.py) |
| Series de tiempo clásicas: estacionariedad, ACF/PACF, SARIMAX | [notebook 04](03_notebooks/04_SARIMA.ipynb) |
| Tests de los datos, el modelo y la medición | [`tests/`](tests) |
| Por qué se tomó cada decisión | [`decisions.md`](decisions.md) y [`decisions_detalle.md`](decisions_detalle.md) |

## ¿Volvés al proyecto después de un tiempo?

Leé las guías en orden. Están escritas para entender todo sin abrir el código:

1. [Producción corregida](01_Documentos/guia_01_produccion_corregida.md): qué errores tenía el código y qué enseña cada uno.
2. [Una sola forma de medir](01_Documentos/guia_02_una_sola_forma_de_medir.md): cómo comparar modelos sin engañarse.
3. [Un solo modelo](01_Documentos/guia_03_un_solo_modelo.md): cómo funciona el modelo actual y cómo contarlo en una entrevista.
4. [Cuánto stock tener](01_Documentos/guia_04_stock_por_nivel_de_servicio.md): cómo pasar del pronóstico a una decisión de compra.

La teoría de series de tiempo está en [`fundamentos_series_tiempo.md`](01_Documentos/fundamentos_series_tiempo.md).

## Estado del plan

| Subentregable | Qué incluye | Estado |
|---|---|---|
| 1. Producción corregida | Arreglos en `Producción/`, tests, medición y guía de estudio | Hecho |
| 2. Una sola forma de medir | Todos los modelos a 8 días, en las 20 series, contra las mismas reglas simples | Hecho |
| 3. Un solo modelo para las 20 series | Modelo único, prueba con las rachas de ceros, regla de Navidad y medición final | Hecho |
| Mejora: stock por nivel de servicio | Modelos por cuantil, calibración y tabla de stock contra sobrante | Hecho; falta medirlo con ventas nuevas |

## Problema

Con series diarias de ventas hay tres cosas que pueden sesgar el resultado :

- **Fuga de información:** un split al azar mete días futuros en el entrenamiento y la validación sale mejor que la realidad.
- **Ceros que no son demanda:** productos que todavía no existían, tiendas cerradas y rachas largas sin ventas se leen como "demanda cero".
- **Evaluar sobre muy pocos datos:** 28 días de validación son una sola prueba; elegir el modelo mirando ese mes lo sobreajusta.

## Objetivo

Predecir las ventas diarias de los próximos 8 días por producto y tienda. El estudio del SARIMAX (notebook 04) se hizo a 28 días.

## Enfoque técnico

1. **Importación** (`01_Importacion_Datos*.ipynb`): conexión a `hipermercado.db` (SQLite) con SQLAlchemy, tablas `calendar`, `sales` y `sell_prices`; hecho en pandas y repetido en SQL.
2. **Tablón analítico:** `melt` de `sales` a formato largo y `left join` con calendario y precios: una fila por producto, tienda y día.
3. **Limpieza y split temporal** (`02_Limpieza_EDA.ipynb`): se eliminan las filas de un producto que aún no se vendía y se separa en `train`, `valid` y `reserva`.
4. **Calidad profunda y EDA** (`03_Calidad_Datos_EDA.ipynb`): ceros, extremos, precio, patrones y ficha de alertas por cada una de las 20 series.
5. **Modelado clásico** (`04_SARIMA.ipynb`): descomposición, estacionariedad, ACF/PACF, líneas base, SARIMAX con Fourier, backtesting y medición en `valid` sobre `CA_3` / `FOODS_3_586`.
6. **Comparación de modelos** (`05_Comparacion_Modelos.ipynb`): todos los modelos a 8 días, en las 20 series y en 13 momentos de un año, con las funciones de `04_scripts/evaluacion.py`.
7. **Modelo único** (`06_Modelo_Unico.ipynb`): variantes, comparación y medición final en `reserva`.
8. **Stock** (`07_Stock_Nivel_Servicio.ipynb`): cuánto stock hace falta para cada nivel de servicio y si cumple.
9. **Producción** (`Producción/`): preparación de datos, reentrenamiento, predicción a 8 días con el modelo único y stock por nivel (ver [`explicacion.md`](Producción/instrucciones/explicacion.md)).
10. **Documentación:** cada decisión no obvia queda en `decisions.md`.

## Decisiones técnicas importantes

El detalle completo (alternativas descartadas, código afectado) está en [`decisions_detalle.md`](decisions_detalle.md). Acá las que más condicionan el resultado.

### Un solo modelo, con ventas en relación al nivel (DEC-019)

Un producto vende 127 unidades por día y otro, 4. Para que aprendan juntos, el modelo predice cuánto se vende respecto del promedio de los últimos 28 días de cada serie. Predice los 8 días por separado, sin apoyarse en sus propias predicciones.

### Lo que no funcionó también cuenta (DEC-020)

Se esperaba que las variables sobre rachas de ceros ayudaran. No mejoraron (7,7 contra 7,5), y sacar esas rachas del entrenamiento empeoró (8,2). Con una regla fijada antes de medir, quedó la versión más simple.

### Nivel de servicio en vez de costos supuestos (DEC-022)

Los costos de faltante y sobrante no están en los datos. En lugar de inventarlos, se entrena un modelo por cuantil para los niveles 50, 80, 90 y 95, y el negocio elige mirando cuánto sobrante suma cada paso.

### Split temporal en tres partes (DEC-002)

 Se separó por fecha: `train` hasta 2015-11-10 (20.809 filas), `valid` 28 días (560) y `reserva` 23 días (460). 28 días son 4 semanas completas: cada día de la semana aparece 4 veces.

### Eliminar 71 filas sin precio (DEC-001)

Las 71 filas de `FOODS_3_288` sin `sell_price` (0,32 % del tablón) tienen 0 ventas: el producto aún no existía. Imputar el precio habría enseñado ceros falsos.

### Una sola serie para aprender SARIMA (DEC-006)

ARIMA/SARIMA son univariados y suponen una serie continua alrededor de un nivel. Se eligió `CA_3` / `FOODS_3_586`: 0,19 % de ceros (solo los dos 25 de diciembre) y el menor CV (0,24). Las series con 30-45 % de ceros son demanda intermitente y necesitan otros métodos.

### Estacionalidad anual con Fourier, no con `s = 365` (DEC-009)

Con 2,86 años de datos, MSTL sobreajusta el ciclo anual: salta 9,8 unidades por día y copia los 25 de diciembre. Con 2 pares de Fourier sale una curva suave de 18,5 unidades de rango que explica el 42 % de la variación lenta. Un SARIMA con `s = 365` es inviable.

En simple: la serie tiene un ritmo semanal (7 días) y uno anual (365 días). SARIMA aprende un ritmo mirando "qué pasó hace `s` días"; con `s = 365` haría falta mucha más historia (cada día del calendario aparece solo 2 o 3 veces) y el modelo sería muy lento. Por eso SARIMA se queda con el ciclo semanal. Para el anual se usan términos de Fourier: unas pocas ondas seno/coseno que dibujan una curva suave con 4 números en vez de 365, y que entran a `SARIMAX` como variables externas.

### Sin diferenciar: `d = 0`, `D = 0` (DEC-010, DEC-013)

Las cuatro combinaciones pasan ADF y KPSS, así que los tests no deciden. `D = 1` deja −0,45 de autocorrelación en el retardo 7 (sobrediferenciación) y sube el desvío de 17,7 a 19,3. La autocorrelación plana en múltiplos de 7 es la de un ciclo fijo, que se modela con términos estacionales. En el paso 5 el modelo con `Q = 1` dejó el coeficiente estacional en 0,98 y se comportó igual que `D = 1` (empate en el backtesting): el ciclo semanal parece moverse despacio, y se mantiene `D = 0` solo por desempate.

### Modelo del paso 5 y su resultado (DEC-015)

Se eligió SARIMAX(1, 0, 0)(1, 0, 1)₇ con un par de términos de Fourier (`K = 1`). En el backtesting de 6 cortes comete MAE 11,7 contra 13,7 de la media de 4 semanas, y le gana en los 6. Pero en `valid`, medido una sola vez, comete 10,4 contra 9,2. En noviembre-diciembre de 2013 y 2014 la ventaja baja a 7 %. Con tan pocas ventanas no se separa un modelo flojo de un mes con mala suerte, así que no se afirma que supere a la línea base. No se retocó el modelo con el resultado de `valid`.

### Evaluación fijada antes de modelar (DEC-011)

Horizonte de 28 días, MAE como métrica, dos líneas base y backtesting con 6 cortes dentro de `train`. Los órdenes del modelo se eligen con el backtesting y `valid` se usa una sola vez, al final.

## Resultados principales

| Área analizada | Hallazgo | Interpretación |
|---|---|---|
| Calidad por serie | 8 series sin alertas, 6 con 3-4 | Las 8 limpias sirven de primer caso; las otras 6 tienen rachas largas de ceros |
| Ceros | Rachas de hasta 361 días con precio cargado | No es demanda normal; el modelo único las maneja sin tratamiento especial (DEC-020) |
| `valid` vs `train` | Mann-Whitney p = 0,88; 5,9 % de ceros contra 14,0 % | Se parece a `train`; la diferencia de media es compatible con la época del año |
| Estacionalidad | Fin de semana +17 % / +23 % | El ciclo semanal es la señal principal |
| Estacionariedad | ADF p = 0,006, KPSS p ≈ 0,07 | Sin tendencia: se parte de `d = 0` |
| Línea base | MAE 13,7 (media de 4 semanas) contra 18,2 (naive estacional) | Un SARIMA debe bajar de 13,7 para justificarse |
| SARIMAX en el backtesting | MAE 11,7 con Fourier `K = 1` (13,3 y 13,4 sin Fourier) | La ola anual es lo que más mejora; le gana a la línea base en 6 de 6 cortes |
| SARIMAX en `valid` | MAE 10,4 contra 9,2 de la media de 4 semanas | No le gana a la línea base; en nov-dic de 2013 y 2014 la ventaja es de 7 % (DEC-015) |
| Comparación única (8 días, 20 series, 13 cortes) | Producción 8,3; SARIMAX 9,3; media de 4 semanas 10,5; semana pasada 10,6 | El modelo anterior ganaba en 11 de 13 cortes y en 17 de 20 series (DEC-018) |
| Modelo único (misma comparación) | 7,5; gana en 13 de 13 cortes y en 20 de 20 series | Aprender de todas las series juntas rinde más que hacerlo por separado (DEC-019) |
| Medición final en `reserva` | 5,6 contra 9,1 del modelo anterior; sin Navidad, 5,9 contra 8,4 | Reemplaza al anterior en `Producción/` (DEC-021) |
| Stock por nivel de servicio | Los niveles 80, 90 y 95 alcanzaron 82, 91 y 94 % de los días | Cumplen lo prometido en promedio; por serie, el nivel 90 va de 85 % a 100 % (DEC-022) |
| Autocorrelación | PACF se corta tras el retardo 1 (0,43); ACF en múltiplos de 7 entre 0,29 y 0,40 | AR(1) más ciclo semanal fijo: se parte de SARIMA(1, 0, 0)(1, 0, 0)₇ y se comparan 6 candidatos (DEC-014) |

## Estructura del proyecto

```
.
├── 01_Documentos/           # Guías de estudio: fundamentos, producción corregida, medición, modelo único y stock
├── 02_datos/
│   ├── 01_Originales/       # hipermercado.db (SQLite, no versionada)
│   ├── 02_Validacion/       # validacion.parquet y reserva.parquet
│   ├── 03_Entrenamiento/    # tablon_analitico, tablon_limpio y train (parquet)
│   └── 04_Caches/           # Intermedios regenerables
├── 03_notebooks/            # 01 importación (pandas y SQL), 02 limpieza/EDA, 03 calidad, 04 SARIMA, 05 comparación, 06 modelo único, 07 stock
├── 04_scripts/              # evaluacion.py (medición común), medir_produccion.py y evaluacion_stock.py
├── 05_modelos/              # Vacía: modelos entrenados
├── 06_resultados/           # Gráficos del pronóstico final y del stock
├── 07_despliegue/           # Vacía
├── 99_otros/                # Diagrama de relaciones entre tablas
├── Producción/              # preparar_datos.py, reentrenamiento.py, ejecucion.py, modelo_unico.py, stock.py e instrucciones
│   └── anterior/            # El modelo por serie que se usaba antes, solo para comparar
├── tests/                   # Tests de Producción/ y de la medición
├── decisions.md             # Índice y pendientes de decisiones
├── decisions_detalle.md     # Razonamiento completo de cada decisión
├── pytest.ini               # Configuración de los tests
├── Forecasting Retail.pdf   # Enunciado del caso
└── requirements.txt         # Dependencias de Python
```

## Cómo reproducir

**Requisitos:** Python 3.12 y la base `hipermercado.db` (material del caso, `Material descargable Caso 2.zip`). Los datos (`*.db`, `*.parquet`, `*.csv`) no están versionados.

**Entorno en Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m ipykernel install --user --name agentic_ds_forecasting_retail --display-name agentic_ds_forecasting_retail
```

**Entorno en macOS / Linux:**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name agentic_ds_forecasting_retail --display-name agentic_ds_forecasting_retail
```

**Ejecución:**

1. Copiar `hipermercado.db` a `02_datos/01_Originales/`.
2. Abrir `03_notebooks/` con el kernel `agentic_ds_forecasting_retail` y correr en orden: `01_Importacion_Datos.ipynb`, `02_Limpieza_EDA.ipynb`, `03_Calidad_Datos_EDA.ipynb`, `04_SARIMA.ipynb`, `05_Comparacion_Modelos.ipynb`, `06_Modelo_Unico.ipynb`, `07_Stock_Nivel_Servicio.ipynb`. (`01_Importacion_Datos_SQL.ipynb` es la versión en SQL del 01.)
3. Para producción: ver [`Producción/instrucciones/explicacion.md`](Producción/instrucciones/explicacion.md). Desde esa carpeta, con el notebook 01 ya corrido: `python preparar_datos.py`, `python reentrenamiento.py` y `python ejecucion.py`.
4. Para revisar que todo siga funcionando, desde la raíz: `python -m pytest`. Para medir el error de producción: `python 04_scripts/medir_produccion.py`. Para comprobar los niveles de stock: `python 04_scripts/evaluacion_stock.py`.

**Ojo con los nombres:** la carpeta es `Producción` (con tilde). En Linux y macOS el casing importa.

## Limitaciones y próximos pasos

- **El pronóstico se queda corto:** predice entre 1 y 2 unidades menos por día. Para comprar mercadería conviene usar `stock_por_nivel.csv` (DEC-022) y no `predicciones.csv`.
- **El stock es por día y se basa en ventas, no en demanda.** No hay que sumar los 8 días para una compra semanal, porque da de más. Si un producto se agotó, los datos muestran menos de lo que se quería comprar.
- **El stock por nivel no tiene una medición limpia todavía:** los 13 momentos se usaron para elegir el método.
- **La medición final son tres pronósticos de un solo mes**, y los datos reservados ya se usaron. Para medir limpio un próximo cambio hacen falta ventas nuevas.
- **El SARIMAX se ajustó a fondo en una sola serie**, `CA_3` / `FOODS_3_586`. En las otras 19 se usa la misma especificación.
- **El SARIMAX no supera de forma consistente la línea base** (paso 5 del notebook 04, DEC-015). `valid` ya se usó y no se retoca el modelo con él. El modelo único lo supera, así que no es prioritario mejorarlo.
- **Decisiones pendientes** (en `decisions.md`): qué nivel de servicio usar, el precio 1,00 de `FOODS_3_090` (¿relleno o descuento real?, no verificado), la promoción de agosto-septiembre 2013 y un posible efecto del día del mes (SNAP).
- **Solo 2,86 años de datos:** no alcanza para estimar bien el ciclo anual día por día.
- **Los precios de los próximos 8 días se suponen conocidos.** Sin ellos el error casi no cambia (7,6).
- **No cubre** promociones planificadas ni nuevos productos.
