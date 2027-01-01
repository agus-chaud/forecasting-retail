# Registro de Decisiones Técnicas

Por qué se tomó cada decisión, el código ya explica qué se hizo.
Formato corto: decisión → por qué (con la cifra clave) → regla a futuro.

**El razonamiento completo, con todas las cifras, alternativas descartadas y
código afectado, está en [`decisions_detalle.md`](decisions_detalle.md)** —
mismos IDs, mismo orden. Las decisiones superadas no se borran de ninguno de
los dos archivos.

---

## Índice

| ID | Área | Decisión |
|----|------|----------|
| DEC-001 | calidad-datos | Eliminar las 71 filas de `FOODS_3_288` sin precio (0,32 % del tablón) |
| DEC-002 | evaluacion | Split temporal: train hasta 2015-11-10, valid 28 días, reserva 23 días |
| DEC-003 | calidad-datos | `year`, `month` y `wday` como `category` ordenada (no `object`) |
| DEC-004 | transversal | Conservar `state_id`, `dept_id` y `cat_id` aunque hoy sean constantes |
| DEC-005 | transversal | Análisis en funciones reutilizables con parámetros, para pasar a `04_scripts/` |
| DEC-006 | modelado | Aprender ARIMA/SARIMA con una sola serie: `CA_3` / `FOODS_3_586` (0,19 % de ceros, CV 0,24) |
| DEC-007 | transversal | Entorno en `.venv/` del repo con `requirements.txt`, registrado como kernel `agentic_ds_forecasting_retail` |
| DEC-008 | modelado | Descomposición aditiva (la amplitud semanal no crece con el nivel: correlación 0,11) |
| DEC-009 | modelado | Estacionalidad anual con términos de Fourier como variables externas de SARIMAX, no con MSTL ni `s = 365` |
| DEC-010 | modelado | Estacionariedad con ADF y KPSS juntos (KPSS alrededor de un nivel); sin diferencia simple como punto de partida (`d = 0`) |
| DEC-011 | evaluacion | MAE a 28 días, líneas base y backtesting de 6 cortes dentro de `train`; `valid` una sola vez al final |
| DEC-012 | modelado | En la serie de aprendizaje, los 25 de diciembre se imputan con el mismo día de la semana anterior (`y[t-7]`) |
| DEC-013 | modelado | Sin diferenciar: `d = 0` y `D = 0`; el ciclo semanal (fijo) se modela con términos estacionales `P`, `Q` (`s = 7`); `D = 1` solo como alternativa en el backtesting (en el paso 5 empató con `Q = 1`, que ya se comporta como `D = 1`; ver DEC-015) |
| DEC-014 | modelado | Órdenes leídos de ACF/PACF: partida SARIMA(1, 0, 0)(1, 0, 0)₇ y lista corta de 6 candidatos a comparar en el backtesting, sin elegir uno a ojo ni probar todo |
| DEC-015 | modelado | Modelo del paso 5: SARIMAX(1, 0, 0)(1, 0, 1)₇ con Fourier `K = 1`; gana en el backtesting (MAE 11,7 contra 13,7) pero pierde en `valid` (10,4 contra 9,2): no supera de forma consistente a la línea base |
| DEC-016 | produccion | Corregir `Producción/funciones.py`: encoders por serie, todas las variables, redondeo y predicciones unidas por clave (error de 9,6 a 8,4) |
| DEC-017 | evaluacion | Medir `Producción/` a 8 días, en las 20 series y en 8 cortes de 2015 dentro de `train`, contra repetir la semana pasada (**superada por DEC-018**) |
| DEC-018 | evaluacion | Una sola medición para todos los modelos: 8 días, 20 series y 13 cortes que cubren un año. Producción es la vara: MAE 8,3 |
| DEC-019 | modelado | Un solo modelo de árboles para las 20 series, con pronóstico directo y ventas en relación al nivel de cada una (MAE 7,5 contra 8,3) |
| DEC-020 | modelado | Rachas de ceros: ni variables propias ni filas excluidas, porque ninguna mejoró. El 25 de diciembre se predice 0 por regla |
| DEC-021 | produccion | El modelo único reemplaza al anterior en `Producción/` después de ganar la medición final en `reserva` (5,6 contra 9,1) |
| DEC-022 | modelado | Stock por nivel de servicio (50, 80, 90 y 95) con un modelo por cuantil y sin suponer costos; en los 13 cortes alcanza 61, 82, 91 y 94 % de los días |

---

## Pendientes reales

| Decisión | Área |
|---|---|
| Qué nivel de servicio usar para cada producto (DEC-022). Lo decide el negocio; si se conocen los costos, el mejor nivel es faltante / (faltante + sobrante) | produccion |
| Medir el stock por nivel con ventas que no se usaron para elegir el método. Candidatas: las de 2016 de M5, que siguen sin tocarse | evaluacion |
| Si se compra una vez por semana, entrenar los cuantiles sobre el total de 8 días: sumar los stocks diarios da de más (DEC-022) | modelado |
| `reserva` ya se usó (DEC-021). Para medir limpio un próximo cambio hacen falta ventas posteriores a 2015 | evaluacion |
| Confirmar con quien conozca el origen de los datos si el precio 1,00 de `FOODS_3_090` (`CA_3`) es un relleno por falta de disponibilidad o un descuento real | calidad-datos |
| Cómo representar la promoción de agosto-septiembre 2013 de `FOODS_3_090` (por ejemplo, precio relativo a la mediana de la serie) | feature-engineering |
| Probar un efecto de día del mes como variable externa del SARIMAX (por ejemplo, primera o segunda mitad del mes, o Fourier del día del mes). Mirada rápida en `CA_3` / `FOODS_3_586`: los días 1 a 13 venden entre 1 % y 10 % más que la media y los días 22 a 31 entre 0 % y 14 % menos (posible efecto del cobro o de la ayuda alimentaria SNAP, columna `snap_CA` que el tablón no tiene). Sin test todavía; se conserva solo si baja el error del backtesting | modelado |
| El coeficiente estacional del modelo elegido quedó pegado a 1 (0,9997, DEC-015): probar variables indicadoras del día de la semana en vez de términos estacionales, o dejar `D = 1` con `(0, 1, 1)₇` | modelado |
| Reevaluar `p = 2` (los residuos dejan el retardo 2 en 0,10): la prueba del paso 5 cayó en un ajuste degenerado y hay que repetirla con valores iniciales de la solución de `p = 1` | modelado |
| Cómo seguir mejorando el SARIMAX sin un `valid` limpio: cortes de backtesting que cubran noviembre-diciembre y todo el año (ya disponibles a 8 días, DEC-018). `reserva` ya no sirve para esto: se usó en DEC-021 | evaluacion |

---

## Decisiones

**DEC-001 — Eliminar las 71 filas sin precio.** Se eliminan las 71 filas de `FOODS_3_288` con `sell_price` nulo (0,32 % del tablón). **Por qué:** tienen 0 ventas y son días en que el producto no existía; imputar el precio dejaría ceros falsos. **Regla:** Distinguir siempre "no existía" (se elimina) de "no se vendió" (se conserva el cero), y confirmar con un `assert` que las filas no tienen ventas.

**DEC-002 — Split temporal.** `train` hasta 2015-11-10 (20.809 filas), `valid` 28 días (560) y `reserva` 23 días (460). **Por qué:** un split al azar mete días futuros en `train`; 28 días son 4 semanas completas y `reserva` coincide con `DatosParaProduccion.csv`. **Regla:** Nunca partir series de tiempo al azar; `valid` en múltiplos de 7 días y los umbrales aprendidos se calculan solo con `train`.

**DEC-003 — Tipos categóricos.** `year`, `month` (`"01".."12"`) y `wday` (`"1".."7"`, 1 = sábado) pasan a `category` ordenada, igual en `train`, `valid` y `reserva`. **Por qué:** son etiquetas, no cantidades, y `category` pesa 55 veces menos que `object` (21.048 contra 1.168.403 bytes en `weekday`). **Regla:** Usar `category` ordenada con lista explícita de categorías y dejar que la función falle ante valores no declarados.

**DEC-004 — Columnas constantes.** Se conservan `state_id` (solo `CA`), `dept_id` (solo `FOODS_3`) y `cat_id` (solo `FOODS`). **Por qué:** más adelante se podrán crear datos ficticios con más estados, departamentos y categorías. **Regla:** Nunca asumir un solo estado, departamento o categoría; si una constante estorba en un modelo, excluirla ahí y no en el tablón.

**DEC-005 — Funciones reutilizables.** El análisis se escribe en funciones que reciben un DataFrame y rutas con `Path`, sin valores fijos. **Por qué:** las ventas son datos incrementales y el proyecto practica reentrenamiento; con funciones, un dato nuevo se procesa llamando de nuevo, no editando celdas. **Regla:** Toda celda repetible con datos nuevos se convierte en función con parámetros explícitos.

**DEC-006 — Una sola serie para aprender SARIMA.** Se usa `CA_3` / `FOODS_3_586`: empata en primer lugar con menos ceros (0,19 %, solo los dos 25 de diciembre), tiene el menor CV (0,24) y 73,8 unidades por día de media. **Por qué:** ARIMA/SARIMA son univariados (un modelo por serie) y suponen una serie que se mueve de forma continua alrededor de un nivel; las series con 30-45 % de ceros son demanda intermitente y necesitan otros métodos. **Regla:** Para aprender un método, empezar por la serie que mejor cumple sus supuestos; recién después pasar a las difíciles.

**DEC-007 — Entorno reproducible en el repo.** El entorno vive en `.venv/` (ya ignorado por git), las librerías están en `requirements.txt` y se registra como kernel `agentic_ds_forecasting_retail`. **Por qué:** el kernel original no estaba en este usuario de Windows y no había lista de dependencias para rearmarlo. **Regla:** Toda librería nueva se agrega a `requirements.txt` antes de usarla en un notebook.

**DEC-008 — Descomposición aditiva.** La serie se descompone como `tendencia + estacionalidad + residuo`. **Por qué:** la amplitud del ciclo semanal no crece con el nivel (correlación 0,11 entre los 35 meses); enero de 2013 (nivel 62,1) y agosto de 2014 (nivel 90,1) tienen la misma amplitud, unas 30 unidades. **Regla:** Antes de elegir entre aditiva y multiplicativa, medir si la amplitud estacional crece con el nivel; no elegir a ojo.

**DEC-009 — Ciclo anual con Fourier.** El ciclo anual entra al modelo como pares seno/coseno (términos de Fourier) usados como variables externas de `SARIMAX`; el ciclo semanal lo modela SARIMA con `s = 7`. **Por qué:** con 2,86 años de datos, MSTL sobreajusta el ciclo anual (salta 9,8 unidades por día de media y copia los 25 de diciembre); con 2 pares de Fourier sale una curva suave de 18,5 unidades de rango que explica el 42 % de la variación lenta. Un SARIMA con `s = 365` es inviable. **Regla:** No estimar una estacionalidad día por día sin al menos 3 ciclos completos; con pocos ciclos, usar una forma suave con pocos parámetros.

**DEC-010 — ADF y KPSS juntos, `d = 0` de partida.** La estacionariedad se diagnostica con los dos tests a la vez; KPSS con `regression="c"` (alrededor de un nivel). En la serie original ADF da p = 0,006 (rechaza la raíz unitaria) y KPSS p ≈ 0,07 (no rechaza la estacionariedad al 5 %), así que se parte de `d = 0`. **Por qué:** tienen hipótesis nulas opuestas; un solo test que no rechaza no prueba nada, dos que coinciden sí. No hay tendencia (medias anuales 72,8, 75,3 y 73,2), por eso `"c"` y no `"ct"`. **Regla:** Nunca decidir la diferenciación con un único test, y recordar que ninguno de los dos mide la estacionalidad: `D` se decide aparte (paso 3, parte B).

**DEC-011 — Cómo se mide, fijado antes de modelar.** Horizonte de 28 días, métrica MAE (también como % de la media; RMSE como métrica secundaria, solo diagnóstico), dos líneas base (naive estacional `y[t-7]` y media de las últimas 4 semanas por día) y backtesting *rolling origin* con 6 cortes de 28 días dentro de `train`. Los órdenes de SARIMA y `K` de Fourier se eligen con el backtesting; `valid` se usa una sola vez, al final del paso 5. **Por qué:** `valid` son 28 días, una sola prueba; elegir órdenes mirando su error ajusta el modelo a ese mes. La mejor línea base (media de 4 semanas) comete 13,7 unidades/día (18,6 % de la media), contra 18,2 de la naive estacional: esa es la vara a superar. **Regla:** Fijar métrica, horizonte y línea base antes de ajustar cualquier modelo, y no tomar decisiones con el conjunto que se usa para la medición final.

**DEC-012 — 25 de diciembre imputado en la serie de aprendizaje.** En `CA_3` / `FOODS_3_586` los dos 25 de diciembre (ventas 0, tienda cerrada) se reemplazan por el valor del mismo día de la semana anterior: 67 en 2013 y 73 en 2014 (`y_modelo`). **Por qué:** los pasos 3 y 4 usan la serie sola, sin variables externas, así que una variable indicadora recién podría entrar en el paso 5; mientras tanto esos ceros contaminan la descomposición (MSTL los copió como −59). Ni `valid` ni los cortes del backtesting incluyen un 25 de diciembre, así que la evaluación no cambia, y los tests ADF/KPSS dan casi lo mismo (ADF −3,57 en las dos versiones). **Regla:** Un cero por tienda cerrada no es demanda: tratarlo antes de modelar y pronosticar los cierres futuros con una regla (cerrado = 0), no con el modelo.

**DEC-013 — Sin diferenciar (`d = 0`, `D = 0`).** El SARIMA base es (p, 0, q)(P, 0, Q)₇ sobre `y_modelo`; la variante con `D = 1` se compara en el backtesting del paso 5. **Por qué:** las cuatro combinaciones pasan ADF y KPSS, así que los tests no deciden. `d = 1` deja −0,29 en el retardo 1 y sube el desvío de 17,7 a 18,8; `D = 1` deja −0,45 en el retardo 7 (huella de sobrediferenciación) y sube el desvío a 19,3. La fuerza estacional semanal es 0,46, por debajo del umbral de 0,64 para `D = 1`. La autocorrelación plana en los múltiplos de 7 (0,40 a 0,33) es la de un ciclo fijo, que se modela con términos estacionales y no se resta. **Regla:** Usar la menor cantidad de diferencias que deja la serie estacionaria; cuando los tests no discriminan, decidir con la autocorrelación en el retardo diferenciado (−0,5 = sobra) y con el desvío.

**DEC-014 — Lista corta de candidatos leída de ACF/PACF.** El paso 5 compara el modelo de partida SARIMA(1, 0, 0)(1, 0, 0)₇ y cinco variantes: `q = 1`, `p = 2`, `Q = 1`, `P = 2` y `D = 1` con (0, 1, 1)₇. **Por qué:** en los retardos cortos la PACF se corta después del 1 (0,43; luego 0,01, −0,05 y 0,00) y la ACF decae (0,43, 0,20, 0,05): AR(1). En los múltiplos de 7 la ACF no se corta ni decae (0,40 a 0,33) y la PACF baja de a poco (0,24, 0,16, 0,17): la lectura no da un único modelo. **Regla:** Usar ACF/PACF para acotar candidatos y elegir entre ellos con el backtesting, no al revés.

**DEC-015 — Modelo del paso 5 y resultado.** Se elige SARIMAX(1, 0, 0)(1, 0, 1)₇ con constante y Fourier `K = 1`, ajustado con todo `train`. **Por qué:** en el backtesting de 6 cortes, `Q = 1` y `D = 1` empatan (13,4 y 13,3 sin Fourier; 11,7 y 11,6 con `K = 1`) y le ganan a la media de 4 semanas (13,7) solo con la ola anual; `K = 1, 2 y 3` dan casi lo mismo y se toma el más simple. Pero en `valid` (medición única) el elegido comete 10,4 contra 9,2 de la media de 4 semanas, y en noviembre-diciembre de 2013 y 2014 la ventaja es de solo 7 % (12,3 contra 13,2). El coeficiente estacional quedó en 0,9997: el modelo se comporta como uno con `D = 1`, lo que matiza DEC-013. **Regla:** Los cortes del backtesting deben cubrir las épocas del año que se pronostican; no afirmar que un modelo supera a la línea base si pierde en la medición final; y no retocar el modelo con el resultado de `valid`.

**DEC-016 — Corrección de `Producción/`.** Cada serie guarda sus propios encoders, el modelo usa todas las variables elegidas, los pronósticos se redondean en vez de cortarse y cada predicción se escribe buscando su fecha, tienda y producto. **Por qué:** las 20 series usaban los encoders de la última y se descartaban las dos variables más útiles; el error medio bajó de 9,6 a 8,4 unidades por día. **Regla:** Lo que se aprende al entrenar se guarda junto a su modelo; elegir columnas por nombre y unir datos por clave, nunca por posición; cada error corregido deja un test.

**DEC-017 — Cómo se mide producción (superada por DEC-018).** Horizonte de 8 días (lo que pide el caso), las 20 series, MAE, y 8 cortes cada 42 días entre enero y noviembre de 2015, siempre dentro de `train`. Se compara con repetir la semana pasada (8,8). **Por qué:** los notebooks miden a 28 días en una sola serie, y ese número no dice nada sobre producción. **Regla:** Todo cambio en `Producción/` se mide con `04_scripts/medir_produccion.py` antes de aceptarlo; diferencias de 0,1 son ruido.

**DEC-018 — Una sola forma de medir.** Todos los modelos pasan por la misma prueba: 8 días de horizonte, las 20 series y 13 cortes cada 28 días que cubren un año, dentro de `train`. Decide el MAE; el error relativo a la semana pasada (media geométrica por serie) muestra si la mejora es general o solo de los productos grandes. **Por qué:** el SARIMAX se medía a 28 días en una serie y producción a 8 días en 20, y así no se pueden comparar. Resultado: producción 8,3, SARIMAX 9,3, media de 4 semanas 10,5 y semana pasada 10,6. **Regla:** Un modelo nuevo se agrega como un método de `04_scripts/evaluacion.py` y reemplaza a producción solo si baja de 8,3 sin empeorar el error relativo (0,84). Los cortes no se cambian después de ver resultados.

**DEC-019 — Un solo modelo para las 20 series.** Un único modelo de árboles (`HistGradientBoostingRegressor`) aprende de todas las series. Predice cada uno de los 8 días por separado (pronóstico directo) y su objetivo es `ventas / (media de 28 días + 1)`. **Por qué:** en los 13 cortes comete 7,5 contra 8,3 del modelo anterior, baja el error relativo de 0,84 a 0,75 y es el primero que le gana a la semana pasada en las 20 series. No depende de conocer los precios futuros (7,6 sin ellos). **Regla:** Para juntar series de tamaños distintos, expresar el objetivo en relación al nivel de cada una; y probar un modelo global antes de mantener uno por serie.

**DEC-020 — Rachas de ceros y Navidad.** El modelo no usa variables de rachas de ceros ni excluye esas filas del entrenamiento. El 25 de diciembre se predice 0 con una regla, y en la historia se reemplaza por la semana anterior. **Por qué:** las variables de ceros dieron 7,7 y excluir las rachas 8,2, contra 7,5 de la versión simple. Las tiendas cierran en Navidad y dos ejemplos no alcanzan para aprenderlo. **Regla:** Una variante más compleja se adopta solo si baja el MAE 0,2 o más, o el error relativo 0,03 o más sin empeorar el MAE. Lo que se sabe con certeza va como regla, no se le pide al modelo.

**DEC-021 — El modelo único pasa a `Producción/`.** Reemplaza a los 20 modelos por serie, que quedan en `Producción/anterior/` solo para comparar. **Por qué:** en `reserva`, medida una sola vez, comete 5,6 contra 9,1 del anterior y 8,8 de la semana pasada; sin contar Navidad, 5,9 contra 8,4 y 8,3. **Regla:** `reserva` queda usada: no se retoca el modelo con ese resultado. Predice de menos, así que para comprar mercadería hay que sumar un stock de seguridad.

**DEC-022 — Stock por nivel de servicio.** Además del pronóstico, `Producción/` calcula el stock para que alcance 50, 80, 90 o 95 de cada 100 días, con un modelo por cuantil y las mismas variables del modelo único. **Por qué:** el pronóstico apunta a la mediana y comprar con él deja corto casi 4 de cada 10 días; los costos no están en los datos y no se quisieron inventar. En los 13 cortes, los niveles 80, 90 y 95 alcanzaron 82,2, 90,7 y 94,3 % de los días, y en el 90 sobra un 27 % menos que con el percentil de las últimas 8 semanas (12,2 contra 16,9 unidades por día). **Regla:** Un nivel de servicio se acepta solo si en días no vistos cubre lo prometido, con 3 puntos de margen, y siempre se informa junto al sobrante. Los stocks diarios no se suman para una compra semanal.

---
