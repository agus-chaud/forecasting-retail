# Forecasting de ventas retail 

Predicción de ventas diarias de 10 productos en 2 tiendas (`CA_3`, `CA_4`), a partir de la base de datos `hipermercado.db`. Ventana: 2013-01-01 a 2015-12-31 (1.095 días, 21.900 filas).

Registro de decisiones: [`decisions.md`](decisions.md) (resumen) y [`decisions_detalle.md`](decisions_detalle.md) (razonamiento completo). Fundamentos teóricos: [`01_Documentos/fundamentos_series_tiempo.md`](01_Documentos/fundamentos_series_tiempo.md).

**¿Volvés al proyecto después de un tiempo?** Leé las guías en orden. La [guía 1](01_Documentos/guia_01_produccion_corregida.md) explica qué hace el código de producción y qué errores tenía. La [guía 2](01_Documentos/guia_02_una_sola_forma_de_medir.md), cómo se comparan los modelos y cuál gana.

## Estado del plan

| Subentregable | Qué incluye | Estado |
|---|---|---|
| 1. Producción corregida | Arreglos en `Producción/`, tests, medición y guía de estudio | Hecho |
| 2. Una sola forma de medir | Todos los modelos a 8 días, en las 20 series, contra las mismas reglas simples | Hecho |
| 3. Un solo modelo para las 20 series | Modelo único, reglas para ceros y Navidad, medición final en `reserva` | Pendiente |

## Hallazgos clave

- **8 de las 20 series no tienen ninguna alerta de calidad** (menos de 2,5 % de ceros, sin semanas hundidas) y **6 tienen 3 o 4 alertas**: rachas de ceros de hasta **361 días** con el precio cargado, que no son demanda normal.
- **sábado y domingo venden +17 % y +23 % sobre el promedio**. El ciclo anual es débil (julio alto, diciembre bajo) y no hay tendencia (medias anuales de la serie estudiada: 72,8, 75,3 y 73,2).
- **Los 25 de diciembre venden 0 en las 20 series**: estan cerrada las tiendas.
- **La vara a superar es MAE = 13,7 unidades/día (18,6 % de la media)** a 28 días, la de la mejor línea base (media de las últimas 4 semanas) en la serie `CA_3` / `FOODS_3_586`. Repetir la semana pasada comete 18,2.
- **El SARIMAX no supera a esa vara de forma consistente:** en el backtesting comete 11,7 (15 % menos), pero en `valid` comete 10,4 contra 9,2 de la media de 4 semanas.
- **Con una misma prueba para todos (8 días, 20 series, 13 momentos de un año), gana el código de producción:** comete 8,3 unidades/día de error, contra 9,3 del SARIMAX, 10,5 de la media de 4 semanas y 10,6 de repetir la semana pasada (DEC-018).
- **Ningún método gana en todas las series:** en los productos con rachas largas de ceros todavía conviene una regla simple.

## Resumen ejecutivo

 Se armó el tablón analítico desde la base SQLite, se limpió, se separó por fecha y se auditó la calidad serie por serie. Se ajustó un SARIMAX sobre una serie limpia: gana en el backtesting pero pierde en `valid` contra la línea base, así que antes de pasar a las 20 series hay que decidir cómo seguir.

## Problema

Con series diarias de ventas hay tres cosas que pueden sesgar el resultado :

- **Fuga de información:** un split al azar mete días futuros en el entrenamiento y la validación sale mejor que la realidad.
- **Ceros que no son demanda:** productos que todavía no existían, tiendas cerradas y rachas largas sin ventas se leen como "demanda cero".
- **Evaluar sobre muy pocos datos:** 28 días de validación son una sola prueba; elegir el modelo mirando ese mes lo sobreajusta.

## Objetivo

Predecir las ventas diarias a 28 días por producto y tienda.

## Enfoque técnico

1. **Importación** (`01_Importacion_Datos*.ipynb`): conexión a `hipermercado.db` (SQLite) con SQLAlchemy, tablas `calendar`, `sales` y `sell_prices`; hecho en pandas y repetido en SQL.
2. **Tablón analítico:** `melt` de `sales` a formato largo y `left join` con calendario y precios: una fila por producto, tienda y día.
3. **Limpieza y split temporal** (`02_Limpieza_EDA.ipynb`): se eliminan las filas de un producto que aún no se vendía y se separa en `train`, `valid` y `reserva`.
4. **Calidad profunda y EDA** (`03_Calidad_Datos_EDA.ipynb`): ceros, extremos, precio, patrones y ficha de alertas por cada una de las 20 series.
5. **Modelado clásico** (`04_SARIMA.ipynb`): descomposición, estacionariedad, ACF/PACF, líneas base, SARIMAX con Fourier, backtesting y medición en `valid` sobre `CA_3` / `FOODS_3_586`.
6. **Comparación de modelos** (`05_Comparacion_Modelos.ipynb`): todos los modelos a 8 días, en las 20 series y en 13 momentos de un año, con las funciones de `04_scripts/evaluacion.py`.
7. **Producción** (`Producción/`): preparación de datos, reentrenamiento y predicción a 8 días con un modelo por serie (ver [`explicacion.md`](Producción/instrucciones/explicacion.md)).
8. **Documentación:** cada decisión no obvia queda en `decisions.md`.

## Decisiones técnicas importantes

El detalle completo (alternativas descartadas, código afectado) está en [`decisions_detalle.md`](decisions_detalle.md). Acá las que más condicionan el resultado.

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
| Calidad por serie | 8 series sin alertas, 6 con 3-4 | Las 8 limpias sirven de primer caso; las 6 dependen de cómo se traten las rachas de ceros |
| Ceros | Rachas de hasta 361 días con precio cargado | No es demanda normal; decisión pendiente |
| `valid` vs `train` | Mann-Whitney p = 0,88; 5,9 % de ceros contra 14,0 % | Se parece a `train`; la diferencia de media es compatible con la época del año |
| Estacionalidad | Fin de semana +17 % / +23 % | El ciclo semanal es la señal principal |
| Estacionariedad | ADF p = 0,006, KPSS p ≈ 0,07 | Sin tendencia: se parte de `d = 0` |
| Línea base | MAE 13,7 (media de 4 semanas) contra 18,2 (naive estacional) | Un SARIMA debe bajar de 13,7 para justificarse |
| SARIMAX en el backtesting | MAE 11,7 con Fourier `K = 1` (13,3 y 13,4 sin Fourier) | La ola anual es lo que más mejora; le gana a la línea base en 6 de 6 cortes |
| SARIMAX en `valid` | MAE 10,4 contra 9,2 de la media de 4 semanas | No le gana a la línea base; en nov-dic de 2013 y 2014 la ventaja es de 7 % (DEC-015) |
| Comparación única (8 días, 20 series, 13 cortes) | Producción 8,3; SARIMAX 9,3; media de 4 semanas 10,5; semana pasada 10,6 | Producción gana en 11 de 13 cortes y en 17 de 20 series: el modelo único tiene que bajar de 8,3 (DEC-018) |
| Autocorrelación | PACF se corta tras el retardo 1 (0,43); ACF en múltiplos de 7 entre 0,29 y 0,40 | AR(1) más ciclo semanal fijo: se parte de SARIMA(1, 0, 0)(1, 0, 0)₇ y se comparan 6 candidatos (DEC-014) |

## Estructura del proyecto

```
.
├── 01_Documentos/           # Guías de estudio: fundamentos, producción corregida y medición
├── 02_datos/
│   ├── 01_Originales/       # hipermercado.db (SQLite, no versionada)
│   ├── 02_Validacion/       # validacion.parquet y reserva.parquet
│   ├── 03_Entrenamiento/    # tablon_analitico, tablon_limpio y train (parquet)
│   └── 04_Caches/           # Intermedios regenerables
├── 03_notebooks/            # 01 importación (pandas y SQL), 02 limpieza/EDA, 03 calidad, 04 SARIMA, 05 comparación
├── 04_scripts/              # evaluacion.py (medición común) y medir_produccion.py
├── 05_modelos/              # Vacía: modelos entrenados
├── 06_resultados/           # Vacía
├── 07_despliegue/           # Vacía
├── 99_otros/                # Diagrama de relaciones entre tablas
├── Producción/              # preparar_datos.py, reentrenamiento.py, ejecucion.py, funciones.py e instrucciones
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
2. Abrir `03_notebooks/` con el kernel `agentic_ds_forecasting_retail` y correr en orden: `01_Importacion_Datos.ipynb`, `02_Limpieza_EDA.ipynb`, `03_Calidad_Datos_EDA.ipynb`, `04_SARIMA.ipynb`, `05_Comparacion_Modelos.ipynb`. (`01_Importacion_Datos_SQL.ipynb` es la versión en SQL del 01.)
3. Para producción: ver [`Producción/instrucciones/explicacion.md`](Producción/instrucciones/explicacion.md). Desde esa carpeta, con el notebook 01 ya corrido: `python preparar_datos.py`, `python reentrenamiento.py` y `python ejecucion.py`.
4. Para revisar que todo siga funcionando, desde la raíz: `python -m pytest`. Para medir el error de producción: `python 04_scripts/medir_produccion.py`.

**Ojo con los nombres:** la carpeta es `Producción` (con tilde). En Linux y macOS el casing importa.

## Limitaciones y próximos pasos

- **Producción predice ventas para el 25 de diciembre**, cuando las tiendas cierran, y pierde contra las reglas simples en los productos con rachas largas de ceros. Se trata en el subentregable 3.
- **Solo una serie está modelada a fondo.** Los resultados de SARIMA valen para `CA_3` / `FOODS_3_586`, la más fácil; las series intermitentes (30-45 % de ceros) necesitan otros métodos, como Croston.
- **El SARIMAX no supera de forma consistente la línea base** (paso 5 del notebook 04, DEC-015). `valid` ya se usó y no se retoca el modelo con él. Falta decidir cómo seguir: backtesting que cubra noviembre-diciembre y todo el año, reevaluar `p = 2` (la prueba falló por un ajuste degenerado) o usar `reserva` como nueva medición.
- **Decisiones pendientes** (en `decisions.md`): rachas largas de ceros, el precio 1,00 de `FOODS_3_090` (¿relleno o descuento real?, no verificado), el 25 de diciembre para el resto de las series, la promoción de agosto-septiembre 2013 y un posible efecto del día del mes (SNAP).
- **Solo 2,86 años de datos:** no alcanza para estimar bien el ciclo anual día por día.
- **No cubre** precios futuros, promociones planificadas ni nuevos productos.
