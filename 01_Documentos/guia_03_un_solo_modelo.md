# Guía 3: un solo modelo para las 20 series

Esta guía explica el modelo que está hoy en `Producción/`: qué hace, por qué reemplazó al anterior y qué conceptos conviene llevarse. El código está en `Producción/modelo_unico.py` y los resultados en el notebook `06_Modelo_Unico.ipynb`.

**Resultado:** un solo modelo que aprende de los 20 productos juntos se equivoca menos que 20 modelos separados.

| Prueba | Modelo único | Modelo anterior | Semana pasada |
|---|---|---|---|
| 13 momentos de un año | **7,5** | 8,3 | 10,6 |
| Medición final (`reserva`, diciembre de 2015) | **5,6** | 9,1 | 8,8 |

Los números son el error medio, en unidades por día. Cómo se miden está en la [guía 2](guia_02_una_sola_forma_de_medir.md).

---

## 1. ¿Por qué un solo modelo?

El modelo anterior eran 20 modelos, uno por serie. Cada uno aprendía de unas 1.000 filas y no se enteraba de lo que pasaba en las demás.

Pero los productos se parecen: casi todos venden más el fin de semana, y a todos les pasa que una semana floja suele seguir floja. Un **modelo global** aprende esos patrones una vez, con los datos de todos: 161.112 filas en lugar de 1.000. (Muchas de esas filas se parecen entre sí, así que no es 161 veces más información, pero sí bastante más.)

Además es más fácil de mantener: un archivo en vez de 20 modelos y 40 encoders, y entrena en segundos.

## 2. Cómo está hecho

### 2.1 Cada fila es una pregunta

La tabla de entrenamiento tiene filas de este tipo: *"Parado en el jueves 1 de octubre, con lo que se sabía ese día, ¿cuánto se vendió 3 días después?"*

Las columnas resumen lo que se sabía: el promedio de los últimos 7, 14, 28 y 56 días, la última venta, qué pasó el mismo día de las semanas anteriores, qué día se quiere predecir y a qué precio.

### 2.2 Predecir en relación al nivel

Un producto vende 127 por día y otro, 4. Si se mezclan en unidades, el modelo solo le presta atención al grande.

La solución es predecir una proporción:

`objetivo = ventas / (promedio de los últimos 28 días + 1)`

| Producto | Promedio | Vendió | Objetivo |
|---|---|---|---|
| Grande | 100 | 141 | 1,4 |
| Chico | 4 | 7 | 1,4 |

Para el modelo, los dos casos son iguales: "un 40 % más de lo habitual". Al final se multiplica por el nivel de cada uno y se vuelve a unidades. El `+ 1` evita dividir por cero cuando un producto no vendió nada.

### 2.3 Pronóstico directo

Hay dos formas de predecir 8 días:

- **Recursivo** (el modelo anterior): predice mañana, usa esa predicción como si fuera real para predecir pasado, y así. Si se equivoca el primer día, arrastra el error.
- **Directo** (el modelo único): predice cada día por separado, siempre desde la última venta real.

### 2.4 Una regla para Navidad

El 25 de diciembre las tiendas cierran y venden 0. El modelo solo vio dos Navidades, muy pocas para aprenderlo. Pero nosotros **ya lo sabemos**, así que se escribe como regla: ese día se predice 0. Además, esos ceros se sacan de la historia para que no parezca que cayó la demanda.

**Para recordar:** lo que se sabe con certeza va como regla. El modelo es para lo que no se sabe.

## 3. Qué se probó y no funcionó

El plan decía que el modelo necesitaba variables especiales para las rachas de ceros: productos que pasan meses sin venderse. Se probaron pocas variantes, con una regla escrita **antes** de ver los resultados: quedarse con la más simple, salvo que otra baje el error 0,2 o más (o el error relativo 0,03 o más, sin empeorar el medio).

| Variante | Error | Error relativo |
|---|---|---|
| **Simple (elegida)** | **7,52** | **0,75** |
| Con variables sobre las rachas de ceros | 7,70 | 0,76 |
| Lo anterior, con más árboles | 7,70 | 0,76 |
| Con esas variables y sin rachas largas en el entrenamiento | 8,15 | 0,85 |
| Simple, sin conocer los precios futuros | 7,57 | 0,75 |

La idea sonaba bien y los datos dijeron que no. Lo más probable es que el modelo ya vea las rachas con las otras variables: si el promedio, la última semana y la última venta son cero, no hace falta otra columna que lo repita.

Sacar los datos "feos" fue lo peor. Las rachas existen en la vida real, y un modelo que nunca vio una no sabe qué hacer cuando aparece.

**Para recordar:** probar variantes de a una y anotar también las que fallan. Fijar la regla antes evita convencerse de que la versión más complicada es mejor.

## 4. La medición final

Los 13 momentos se usaron para elegir la variante. Por eso ese 7,5 puede ser un poco optimista: es como estudiar con el examen en la mano.

Para tener una medición limpia estaban guardados los últimos 23 días de 2015 (`reserva`), que nadie había usado. Se midió **una sola vez**, y con esta regla: si el modelo único también gana ahí, reemplaza al anterior.

| Método | Todos los días | Sin el 25 de diciembre |
|---|---|---|
| **Modelo único** | **5,6** | **5,9** |
| Semana pasada | 8,8 | 8,3 |
| Modelo anterior | 9,1 | 8,4 |
| SARIMAX | 9,8 | 9,2 |
| Media de 4 semanas | 11,2 | 10,8 |

La segunda columna está porque la regla de Navidad le da ventaja al modelo único. Sin ese día, gana igual.

**¿El modelo mejoró de 7,5 a 5,6?** No. En diciembre se vendió menos, y con ventas más chicas los errores también son más chicos. En proporción a las ventas es casi lo mismo: 28 % y 26 %. Por eso no se comparan errores de períodos distintos.

## 5. El punto débil: se queda corto

El modelo tiene **sesgo negativo**: predice 1,3 unidades menos por día en los 13 momentos y 2 menos en `reserva`.

La causa: se entrena para minimizar el error absoluto, y eso lleva a predecir el valor del medio (la **mediana**). Las ventas tienen picos, que suben el promedio pero no la mediana:

> Ventas de 5 días: 10, 10, 11, 12, 30. La mediana es 11; el promedio, 14,6.

¿Importa? Depende del uso. Para comprar mercadería, quedarse corto es quedarse sin stock, y suele costar más que tener algo de sobra. Quien use el pronóstico para eso tiene que sumarle un **stock de seguridad**. Hay otras dos opciones:

- **Entrenar con error cuadrático**, que apunta al promedio. Se probó en los 13 momentos: el sesgo pasa de −1,3 a −0,1 y el error medio sube de 7,5 a 7,7. Es barato si lo que importa es no quedarse corto.
- **Regresión por cuantiles:** entrenar el modelo para que prediga un valor más alto a propósito. Se hizo después: ver la [guía 4](guia_04_stock_por_nivel_de_servicio.md).

No se cambió el modelo porque la métrica acordada es el error medio. Esa decisión le toca a quien conoce el costo de cada error.

## 6. Los archivos

| Archivo | Qué hace |
|---|---|
| `modelo_unico.py` | Arma la tabla, entrena y predice |
| `preparar_datos.py` | Separa la historia y los 8 días a predecir |
| `reentrenamiento.py` | Entrena y guarda `modelo_unico.pkl` |
| `ejecucion.py` | Predice y guarda `predicciones.csv` |
| `anterior/funciones.py` | El modelo anterior. No se usa: queda para poder comparar |

Los tests están en `tests/test_modelo_unico.py`. El más importante revisa que ninguna variable mire ventas del futuro: cambia las ventas posteriores al corte y comprueba que el pronóstico no se mueve.

## 7. Límites

- La medición final son solo tres pronósticos, todos de un mismo mes.
- `reserva` ya se usó. Para medir limpio un próximo cambio hacen falta ventas nuevas.
- Para sumar un producto hay que volver a entrenar, y el producto necesita al menos 28 días de historia.
- La única regla de cierre es el 25 de diciembre.

## 8. Cómo contarlo en una entrevista

> "Tomé un pipeline que predecía ventas diarias de 20 series. Encontré errores que no hacían fallar el programa pero empeoraban el pronóstico, como que todos los productos usaran los encoders del último. Después armé una sola prueba para todos los modelos: 13 momentos de un año y dos reglas simples como referencia. Con esa vara, reemplacé los 20 modelos por uno global, que bajó el error 10 % en esa prueba y 38 % en el mes que tenía reservado."

Preguntas probables:

- **¿Cómo evitaste la fuga de información?** Las ventas futuras se borran antes de llamar a cada modelo, y hay un test que lo revisa.
- **¿Por qué MAE?** Se lee en unidades y no se dispara por un pico. La contra es el sesgo hacia abajo de la sección 5.
- **¿Qué harías distinto?** Medir el costo de quedarse corto contra el de pasarse, y elegir la métrica con eso.
- **¿Por qué la mejora es 10 % en una prueba y 38 % en la otra?** La segunda son solo tres pronósticos, e incluye Navidad y un producto que casi había dejado de venderse, dos casos donde el modelo anterior fallaba mucho. La cifra más confiable es la primera.

## 9. Para practicar

1. En el notebook 06, buscá la serie con el peor error relativo del modelo único. ¿Por qué será difícil?
2. En `Producción/modelo_unico.py`, sacá `serie` de `VARIABLES` y corré `python 04_scripts/medir_produccion.py`. ¿Cuánto empeora el error? Después volvé a dejarlo como estaba.
3. Cambiá `"loss": "absolute_error"` por `"loss": "quantile", "quantile": 0.6` y mirá el sesgo. ¿Qué esperás que pase?

**Preguntas de repaso**

1. ¿Por qué se divide por el nivel antes de entrenar?
2. ¿Qué ventaja tiene el pronóstico directo sobre el recursivo?
3. Si una variante nueva da 7,45 en los 13 momentos, ¿la pondrías en producción?
4. ¿Se puede volver a usar `reserva` para probar la próxima mejora?

<details>
<summary>Respuestas</summary>

1. Para que un producto que vende 4 y otro que vende 127 enseñen lo mismo, y el modelo no aprenda solo del grande.
2. No usa sus propias predicciones como si fueran ventas reales, así que los errores no se acumulan.
3. No. La diferencia (0,07) es menor que el 0,2 de la regla y puede ser casualidad. Si además es más compleja, menos.
4. No como prueba limpia. Ya conocemos el resultado y, sin querer, elegiríamos lo que funciona en ese mes.

Del ejercicio 2: el error sube apenas, de 7,52 a 7,65. Como todo está expresado en relación al nivel, el modelo necesita poco saber qué producto es.

Del ejercicio 3: el cuantil 0,5 es la mediana. Con 0,6 el modelo predice más alto, así que el sesgo debería subir. Lo que hay que mirar es cuánto empeora el error medio a cambio.

</details>
