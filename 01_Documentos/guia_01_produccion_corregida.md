# Guía 1: cómo se corrigió el código de producción

Esta guía explica qué se cambió en `Producción/`, por qué, y qué concepto enseña cada cambio. Se lee en orden y no hace falta abrir el código, aunque al final hay una propuesta para practicar con él.

**Resultado:** el error medio bajó de **9,6 a 8,4 unidades por día** en las 20 series. Ahora le gana, por poco, a la regla simple de repetir la semana pasada (8,8).

> Estos números son de la primera medición, con 8 momentos de 2015. Después se fijó una medición común con 13 momentos de un año, donde producción da 8,3 y la semana pasada 10,6. Ver la [guía 2](guia_02_una_sola_forma_de_medir.md).
>
> **Este modelo ya no es el que se usa.** Lo reemplazó el modelo único de la [guía 3](guia_03_un_solo_modelo.md). La guía sigue valiendo por los errores y los conceptos que explica. El código está en `Producción/anterior/funciones.py`; los tres scripts del paso a paso de abajo existen, pero hoy hacen lo mismo con el modelo nuevo.

---

## 1. Qué hace `Producción/`

Predice las ventas de los próximos 8 días para 10 productos en 2 tiendas (20 series). Son tres pasos, y cada uno deja un archivo para el siguiente:

| Paso | Script | Qué hace | Qué deja |
|---|---|---|---|
| 1 | `preparar_datos.py` (nuevo) | Separa la historia para entrenar y los días a predecir | `train.pkl` y `DatosParaProduccion.csv` |
| 2 | `reentrenamiento.py` | Entrena un modelo por serie | `lista_modelos_retail.pkl` y la carpeta `encoders/` |
| 3 | `ejecucion.py` | Predice los 8 días | `predicciones.csv` |

El paso 1 faltaba: el README pedía esos dos archivos, pero nada en el repo los creaba.

Las funciones que usan los pasos 2 y 3 están en `funciones.py`. Para cada serie, el recorrido es este:

1. **Limpiar** los datos (`calidad_datos`).
2. **Crear variables** a partir del pasado (`crear_variables`): las ventas de ayer, el promedio de la última semana, etc.
3. **Pasar texto a números** (`transformar_variables`), porque el modelo solo entiende números.
4. **Elegir las 75 variables más útiles** (`preseleccionar_variables`).
5. **Entrenar** el modelo (`modelizar`).

## 2. Los errores, uno por uno

Ninguno de los cuatro primeros hacía fallar el programa. El código terminaba bien y daba números creíbles, pero peores de lo que podían ser. Son los errores más peligrosos en machine learning, porque nadie avisa.

### 2.1 Todas las series usaban los números de la última

**El concepto: target encoding.** El modelo no entiende "sábado", así que se lo reemplaza por un número: cuánto vende en promedio *ese producto* los sábados. El objeto que guarda esos reemplazos se llama *encoder*.

**Qué pasaba.** Hay 20 series y cada una calcula sus números, pero todas los guardaban en el mismo archivo. Cada serie pisaba a la anterior y solo quedaban los de la última.

| Serie | Número que le corresponde al sábado | Número que recibía al predecir |
|---|---|---|
| `CA_3` / `FOODS_3_090` | 165,4 | 14,5 |
| `CA_4` / `FOODS_3_714` (la última) | 14,5 | 14,5 |

El modelo del primer producto había aprendido que un sábado "vale" 165. Al recibir 14,5 creía estar viendo un día flojísimo y predecía de menos.

**El arreglo.** Un archivo de encoders por serie, dentro de `encoders/`.

**Para recordar:** todo lo que se aprende al entrenar (encoders, promedios, escalas) es parte del modelo. Se guarda con él y se usa solo con él.

### 2.2 Se descartaban las dos mejores variables

**El concepto: selección de variables.** `preseleccionar_variables` mide cuánta información da cada variable sobre las ventas (*información mutua*) y las ordena de más a menos útil.

**Qué pasaba.** La función siguiente hacía esto para sacar el nombre del producto:

```python
var_modelizar = x_producto.columns.to_list()[2:]   # todas menos las dos primeras
```

Pero el nombre ya se había sacado antes. Las dos primeras columnas eran las dos variables **más útiles**. En 10 de las 20 series, una de ellas era la venta de ayer.

**El arreglo.** Usar todas las columnas, sin el `[2:]`.

**Para recordar:** elegir columnas por su nombre, no por su posición. Si alguien cambia el orden, el nombre sigue siendo correcto.

### 2.3 Siempre se redondeaba para abajo

**Qué pasaba.** `astype("int")` no redondea: corta los decimales. Un 4,9 pasaba a 4.

**El arreglo.** Primero `round()`, después pasar a entero. También se evita que salgan ventas negativas.

**Para recordar:** este arreglo es correcto, pero **no bajó el error medio** en la prueba (sección 3). Se dejó igual porque cortar decimales empuja todos los pronósticos hacia abajo sin ninguna razón. No todo arreglo correcto mejora la métrica, y hay que decirlo cuando pasa.

### 2.4 Si cambiaba el orden del archivo, se cruzaban los productos

**El concepto: pronóstico recursivo.** El modelo solo sabe predecir "mañana". Para llegar a 8 días, predice el día 1, lo anota como si fuera una venta real, y con eso predice el día 2. Así hasta el 8.

**Qué pasaba.** Al anotar las predicciones, el código las escribía por posición: la primera predicción en la primera fila, y así. Si el archivo traía los productos en otro orden, la predicción de uno caía en la fila de otro. En una prueba con 6 series, el mismo producto pasaba de 67 a 9,5 unidades por día solo por desordenar las filas.

**El arreglo.** Cada predicción se busca por su clave: fecha, tienda y producto.

**Para recordar:** en pandas, unir datos por clave y nunca por posición. No sabemos si este error llegó a afectar algún pronóstico, porque el archivo original no está en el repo.

### 2.5 No corría con las versiones que pide el repo

**Qué pasaba.** `requirements.txt` pide pandas 3, y con esa versión `reentrenamiento.py` fallaba con `KeyError: 'item_id'`. En pandas 3, `groupby().apply()` dejó de pasarle a la función la columna por la que se agrupa. Una vez resuelto eso, la predicción fallaba en otro punto, al mezclar tipos de datos. Además faltaban `scikit-learn` y `category_encoders` en la lista de librerías.

**El arreglo.** Se cambiaron esas dos partes y se completó `requirements.txt`.

**Para recordar:** un cambio de versión mayor (de pandas 2 a pandas 3) puede romper código que funcionaba.

## 3. Cómo sabemos que mejoró

**El concepto: backtesting.** Se simula estar en el pasado. Se entrena con lo que se conocía hasta una fecha, se predicen los 8 días siguientes y se compara con lo que pasó. Acá se repite en 8 momentos de 2015, uno cada seis semanas, para no depender de una semana con suerte.

**La métrica es el error medio (MAE):** en promedio, por cuántas unidades por día se equivoca el pronóstico.

Efecto de cada arreglo, sumándolos de a uno:

| Versión del código | Error medio | Sesgo |
|---|---|---|
| Original | 9,6 | −3,3 |
| + un encoder por serie | 8,5 | +1,4 |
| + todas las variables | 8,2 | +1,4 |
| + redondeo correcto | 8,3 | +2,0 |

El **sesgo** dice hacia qué lado se equivoca: negativo es predecir de menos, positivo es predecir de más.

Esta tabla se midió con pandas 2, porque el código original no corre con pandas 3. La versión final, con pandas 3, da **8,4 de error y +2,3 de sesgo**. Con la medición común de la guía 2, este modelo da 8,3.

**Cómo leerla:**

- Casi toda la mejora viene del primer arreglo.
- Las diferencias de 0,1 son ruido: no alcanzan para decir que una versión es mejor que otra.
- Contra repetir la semana pasada (8,8), la ventaja es chica: gana en 5 de los 8 momentos.

## 4. Los tests

**El concepto.** Un test es un pedacito de código que revisa que otro haga lo que debe. Se corren todos juntos después de cada cambio, y si algo se rompió, avisan.

Están en `tests/test_modelo_anterior.py`. Usan ventas inventadas, así que corren en segundos y sin la base de datos:

| Test | Qué cuida |
|---|---|
| `test_calidad_datos_conserva_el_producto` | Que no se pierda la columna del producto (2.5) |
| `test_cada_producto_usa_sus_propios_encoders` | Que las series no se pisen (2.1) |
| `test_el_modelo_usa_todas_las_variables` | Que no se descarten variables (2.2) |
| `test_redondea_al_entero_mas_cercano` | Que 4,9 dé 5, y que no haya negativos (2.3) |
| `test_el_orden_del_archivo_no_cambia_el_pronostico` | Que no se crucen los productos (2.4) |
| `test_no_usa_las_ventas_del_futuro` | Que no haya fuga de información |

Los tests de 2.1 a 2.4 se corrieron también contra el código viejo y fallan, como corresponde. Un test que nunca puede fallar no cuida nada.

## 5. Qué quedaba sin resolver

Los tres primeros puntos se trataron con el modelo único (guía 3).

- **El 25 de diciembre.** Las tiendas cierran y venden 0, pero el modelo predice unas 460 unidades en total para ese día. Solo vio dos Navidades, muy pocas para aprenderlo. Se resolvió con una regla.
- **Predice de más** (sesgo de +2,3).
- **Cada modelo aprende solo de su serie.** Un modelo único para las 20 dio 6,7 en una primera prueba, con estos mismos 8 momentos.
- **La búsqueda de parámetros está vacía:** `modelizar` prueba una única configuración.

## 6. Para practicar

1. Corré `python -m pytest` y mirá que pasen todos.
2. En `Producción/anterior/funciones.py`, volvé a poner el `[2:]` en `modelizar` y corré los tests de nuevo. ¿Cuál falla? Después deshacé el cambio.
3. En el notebook 05, mirá la tabla por momento. ¿En cuáles pierde este modelo (ahí se llama "producción") contra repetir la semana pasada?

**Preguntas de repaso**

1. ¿Por qué no se puede usar el encoder de un producto con otro?
2. ¿Por qué el error de los encoders no hacía fallar el programa?
3. Si un modelo tiene error 8,4 y una regla simple 8,8, ¿lo pondrías en producción? ¿Qué más mirarías?
4. ¿Por qué en el pronóstico recursivo el día 8 suele ser menos confiable que el día 1?

<details>
<summary>Respuestas</summary>

1. Porque guarda los promedios de venta de *ese* producto. Con otro, los números no significan lo mismo que cuando el modelo aprendió.
2. Porque un número equivocado sigue siendo un número. El modelo lo acepta y predice igual.
3. La ventaja es chica. Conviene mirar en cuántos momentos gana, en qué productos, y si justifica mantener 20 modelos en vez de una regla de una línea.
4. Porque el día 8 se apoya en predicciones de los días anteriores, que ya traen su propio error.

</details>

## Dónde está cada cosa

- El código: `Producción/anterior/funciones.py`. Los comentarios con "DEC-016" marcan cada arreglo.
- Las decisiones: DEC-016 y DEC-017 en [`decisions.md`](../decisions.md).
- Los pasos para correr la versión actual: [`explicacion.md`](../Producción/instrucciones/explicacion.md).
