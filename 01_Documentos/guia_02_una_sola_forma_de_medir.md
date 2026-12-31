# Guía 2: una sola forma de medir los modelos

Esta guía explica cómo se comparan los modelos del proyecto, por qué se hace así y cómo leer el resultado. El código está en `04_scripts/evaluacion.py` y los resultados en el notebook `05_Comparacion_Modelos.ipynb`.

**Resultado:** de los cuatro métodos que había, el mejor era el código de producción. Se equivoca **8,3 unidades por día**, contra 10,6 de repetir la semana pasada.

> **Qué pasó después:** el modelo único bajó ese error a **7,5** con esta misma prueba, y hoy es el que está en `Producción/`. Ver la [guía 3](guia_03_un_solo_modelo.md). En esta guía, "producción" es el modelo anterior, que ahora está en `Producción/anterior/`.

---

## 1. El problema: comparábamos cosas distintas

| Modelo | Cómo se medía antes | Error |
|---|---|---|
| SARIMAX | 28 días, 1 serie | 11,7 |
| Producción | 8 días, 20 series | 8,4 |

¿Producción es mejor que el SARIMAX? **Con esos números no se puede saber.** Predecir 8 días es más fácil que predecir 28, y la serie del SARIMAX vende 74 unidades por día cuando el promedio de las 20 es 27. Un error de 11,7 sobre 74 es *mejor*, en proporción, que uno de 8,4 sobre 27.

**Para recordar:** dos errores solo se comparan si se midieron sobre las mismas series, los mismos días y el mismo horizonte.

## 2. La prueba, paso a paso

Se simula 13 veces estar en el pasado. Cada vez:

1. Se elige un **corte**: el último día que el modelo conoce.
2. Se le dan las ventas hasta ese día. Las siguientes se borran.
3. Predice los 8 días que siguen, para las 20 series.
4. Se compara con lo que pasó de verdad.

Los cortes están cada 28 días, así que los 13 cubren un año entero. Esto se llama **backtesting**.

**¿Por qué 13 y no uno?** Porque un momento puede ser fácil o difícil por casualidad. En uno de los 13, repetir la semana pasada se equivoca 6,7; en otro, 18,2. Quien mida solo uno puede sacar cualquier conclusión.

**¿Por qué borrar el futuro?** Para evitar la **fuga de información**: que el modelo use, aunque sea por error, datos que en la vida real no tendría. Con el futuro borrado, la trampa es imposible.

## 3. Quiénes compiten

- **Semana pasada:** copia el mismo día de la última semana.
- **Media de 4 semanas:** promedia los últimos 4 días iguales.
- **SARIMAX:** el modelo del notebook 04, ajustado a cada serie.
- **Producción:** el modelo anterior, de árboles, uno por serie.

Las dos primeras son **líneas base**: reglas que se calculan en una línea. Si un modelo no les gana, no justifica su complejidad.

## 4. Cómo leer la tabla

| Método | Error medio | % de las ventas | Sesgo | Error relativo | Series ganadas | Momentos ganados |
|---|---|---|---|---|---|---|
| **Producción** | **8,3** | 30,5 % | +1,1 | 0,84 | 17 de 20 | 11 de 13 |
| SARIMAX | 9,3 | 33,9 % | +0,3 | 0,92 | 17 de 20 | 9 de 13 |
| Media de 4 semanas | 10,5 | 38,4 % | 0,0 | 0,95 | 12 de 20 | 7 de 13 |
| Semana pasada | 10,6 | 38,7 % | −0,1 | 1,00 | (referencia) | (referencia) |

Cada columna responde una pregunta distinta:

- **Error medio (MAE):** ¿por cuántas unidades por día se equivoca? Es la que decide.
- **Sesgo:** ¿hacia qué lado? Positivo es predecir de más (sobra stock); negativo, de menos (falta).
- **Error relativo:** ¿es bueno en general, o solo en los productos grandes? Ver abajo.
- **Series y momentos ganados:** ¿gana seguido, o una vez por mucho?

### El error relativo, con un ejemplo

El error medio está en unidades, así que los productos que venden mucho pesan más. Bajar de 45 a 24 en un producto que vende 127 por día mueve la tabla; bajar de 1,4 a 0,7 en uno que vende 4, casi nada.

Para que todas las series pesen igual, se divide el error de cada una por el que comete la semana pasada:

| Serie | Producción | Semana pasada | Error relativo |
|---|---|---|---|
| `CA_3` / `FOODS_3_090` | 23,6 | 45,0 | 0,52 (mucho mejor) |
| `CA_4` / `FOODS_3_329` | 2,2 | 1,4 | 1,55 (peor) |

Después se promedian las 20. Se usa la **media geométrica**, que es la adecuada para divisiones: así, ser el doble de bueno en una serie y el doble de malo en otra da 1, o sea, empate.

## 5. Qué aprendimos

- **Producción gana, y no por suerte:** es mejor en 11 de los 13 momentos, y su error es parejo todo el año.
- **Ningún método es el mejor en todas las series.** En las de `FOODS_3_120` y en `CA_4` / `FOODS_3_329` ganan las reglas simples. Son productos que desaparecen durante meses y vuelven.
- **Una sola serie pesa mucho.** Sin `CA_3` / `FOODS_3_090`, la ventaja de producción baja de 21 % a 14 %.
- **La elección de los momentos cambia el resultado.** En la guía 1, con 8 momentos, producción ganaba por poco (8,4 contra 8,8). Con 13 momentos gana por bastante (8,3 contra 10,6). Producción casi no cambió: cambió la semana pasada, que es muy irregular. Por eso conviene cubrir el año entero, y no cambiar los momentos después de ver los resultados.

## 6. Cómo medir un modelo nuevo

Hay que escribir una función que reciba los datos y el corte, y devuelva una tabla con `store_id`, `item_id`, `date` y `pronostico`. Por ejemplo, un modelo que siempre predice el promedio histórico:

```python
import evaluacion as ev

def promedio_historico(datos, corte):
    conocidas = datos[datos["date"] <= corte]
    promedio = conocidas.groupby(ev.SERIE)["ventas"].mean().rename("pronostico")
    futuro = datos.loc[datos["date"] > corte, ev.CLAVE]
    return futuro.merge(promedio.reset_index(), on=ev.SERIE)

metodos = {"semana pasada": ev.semana_pasada, "promedio histórico": promedio_historico}
ev.tabla_comparativa(ev.evaluar(metodos, ev.cargar_datos()))
```

`evaluar` se encarga del resto: arma los cortes, borra el futuro y avisa si falta algún pronóstico.

## 7. Los tests

Si la forma de medir está mal, todas las comparaciones están mal. Por eso tiene sus propios tests, en `tests/test_evaluacion.py`:

| Test | Qué cuida |
|---|---|
| `test_los_cortes_cubren_un_año_dentro_de_train` | Que no se toquen `valid` ni `reserva` |
| `test_el_metodo_no_ve_las_ventas_del_futuro` | Que no haya fuga de información |
| `test_reglas_simples_calculadas_a_mano` | Que las líneas base den lo mismo que la cuenta a mano |
| `test_un_pronostico_perfecto_tiene_error_cero` | Que el error se calcule bien |
| `test_avisa_si_faltan_pronosticos` | Que un modelo no gane por saltearse series difíciles |

## 8. Límites

- Ningún momento incluye un 25 de diciembre. La tabla no dice nada sobre los días de tienda cerrada.
- Son 13 momentos de un solo año. Una o dos décimas de diferencia no alcanzan para elegir.
- El SARIMAX se pensó para una serie sin ceros. En las otras 19 se usa tal cual, sin ajustarlo.

## 9. Para practicar

1. Corré el ejemplo de la sección 6. ¿El promedio histórico le gana a la semana pasada? ¿Por qué te parece?
2. En el notebook 05, buscá la serie con el peor error relativo de producción y graficá sus ventas. ¿Qué ves?

**Preguntas de repaso**

1. Un modelo tiene error 5 en un producto y otro modelo tiene error 9 en otro producto. ¿Cuál es mejor?
2. ¿Por qué mirar los momentos ganados, si ya tenemos el error medio?
3. Un modelo baja el error medio de 8,3 a 7,9, pero el error relativo sube de 0,84 a 0,95. ¿Qué está pasando?
4. ¿Por qué no usamos `valid` para esta comparación?

<details>
<summary>Respuestas</summary>

1. No se puede saber: son productos distintos. Falta conocer cuánto vende cada uno y cuánto erraría una regla simple.
2. Porque un promedio puede venir de ganar una vez por mucho y perder el resto.
3. Mejora en los productos grandes y empeora en los chicos.
4. Porque ya se usó una vez (DEC-015). Si se la mira muchas veces para elegir, deja de ser una prueba honesta. La medición final se hace en `reserva`, una sola vez.

</details>
