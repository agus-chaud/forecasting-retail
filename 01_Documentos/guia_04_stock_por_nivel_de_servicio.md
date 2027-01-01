# Guía 4: cuánto stock tener

Esta guía explica cómo se pasa de "cuánto voy a vender" a "cuánto stock necesito", sin suponer costos ni márgenes. El código está en `Producción/stock.py` y los resultados en el notebook `07_Stock_Nivel_Servicio.ipynb`.

**Resultado:** una tabla para elegir. Son promedios por producto, tienda y día, en los 13 momentos de un año.

| Nivel de servicio | Alcanzó de verdad | Stock por día | Sobra por día | Falta por día |
|---|---|---|---|---|
| 50 | 61 % de los días | 26,5 | 3,4 | 4,2 |
| 80 | 82 % | 33,8 | 8,2 | 1,7 |
| **90** | **91 %** | **38,7** | **12,2** | **0,8** |
| 95 | 94 % | 43,2 | 16,3 | 0,5 |

En promedio se venden 27,3 unidades por día.

![Días en que alcanza el stock contra unidades que sobran](../06_resultados/stock_nivel_servicio.png)

---

## 1. El problema

El modelo único predice la **mediana**: un número que la mitad de los días se supera. Sirve para saber cuánto se va a vender, pero no para comprar. Si comprás justo eso, te quedás corto casi 4 de cada 10 días.

Hace falta un número más alto. ¿Cuánto más? Hay dos caminos:

- **Con costos:** si sabés cuánto perdés por cada faltante y por cada sobrante, se calcula el stock que minimiza el total.
- **Con un nivel de servicio:** elegís cada cuántos días aceptás quedarte corto. Es lo que se hizo, porque los costos no están en los datos e inventarlos habría puesto el resultado en manos de un supuesto.

**Nivel de servicio 90** quiere decir: el stock tiene que alcanzar 90 de cada 100 días.

## 2. Cómo aprende un modelo a predecir "alto"

Un modelo aprende achicando un castigo. Si el castigo es igual por pasarse que por quedarse corto, termina en el medio. Si quedarse corto duele más, sube.

Para el nivel 90, cada unidad que falta pesa 0,9 y cada una que sobra, 0,1. Un ejemplo con ventas de 100:

| Predicción | Error | Castigo |
|---|---|---|
| 90 | faltan 10 | 10 × 0,9 = 9 |
| 110 | sobran 10 | 10 × 0,1 = 1 |

Esto se llama **regresión por cuantiles**, y el castigo, **pérdida de cuantil** o *pinball*. El "cuantil 0,90" es el valor que deja por debajo al 90 % de los casos.

**Para recordar:** los pesos 0,9 y 0,1 no son plata. Salen del nivel que elegís.

Se entrena un modelo por nivel, con las mismas variables del modelo único ([guía 3](guia_03_un_solo_modelo.md)). Después hay tres detalles:

- **Se redondea para arriba.** Si hacen falta 24,3 unidades, con 24 no alcanza.
- **Más servicio nunca pide menos stock.** Como son modelos separados, en 1 de cada 100 casos un nivel daba menos que el anterior. Ahí se usa el más alto.
- **El 25 de diciembre el stock es 0**, porque las tiendas cierran.

## 3. ¿Cumple lo que promete?

Esta es la pregunta más importante. Un modelo puede decir "90 %" y alcanzar 70. Comprobarlo se llama medir la **calibración**: se compara lo prometido con lo que pasó en días que el modelo no vio.

Prometió 80, 90 y 95, y alcanzó 82, 91 y 94. Bien, con tres aclaraciones:

- **El nivel 50 alcanza 61 %** porque también cuentan los días en que el stock fue exactamente igual a las ventas. Eso es común en productos que venden 0, 1 o 2 unidades. Contando solo los días en que sobró algo, da 49,8 %.
- **Por producto varía:** el nivel 90 va de 85 % a 100 %. El promedio no garantiza cada serie.
- **Por momento del año también:** en el peor de los 13, el nivel 95 alcanzó 89 %.

## 4. Qué se comparó

Un modelo solo se justifica si le gana a algo simple. La regla se escribió antes de medir: cubrir lo prometido con 3 puntos de margen y, entre los que cumplen, la menor pérdida. Si la diferencia es menor al 2 %, gana el más simple.

| Método | Alcanza (nivel 90) | Pérdida media |
|---|---|---|
| Percentil de las últimas 8 semanas, sin modelo | 89,5 % | 3,45 |
| Modelo único + un margen igual para todos | 90,4 % | 2,93 |
| **Un modelo por nivel (elegido)** | **90,7 %** | **2,51** |
| Un modelo por nivel, corregido con errores recientes | 91,1 % | 2,50 |

Los cuatro cumplen. La diferencia es cuánto stock usan: en el nivel 90, al modelo le sobran 12,2 unidades por día y a la regla simple 16,9. Es un **27 % menos de sobrante**.

El último gana por 0,3 %: no justifica la complicación.

**Para recordar:** cubrir el 90 % es fácil, basta con comprar mucho. Lo difícil es cubrirlo con poco. Por eso se miran las dos cosas juntas.

## 5. Cómo elegir el nivel

La tabla no elige por vos. Muestra cuánto cuesta cada paso:

- **De 80 a 90:** 4,1 unidades más de sobrante por día, a cambio de 8,5 puntos más de días cubiertos.
- **De 90 a 95:** otras 4,1 unidades, por solo 3,6 puntos.

Como punto de partida para conversar con el negocio: un nivel alto para lo que dura y no puede faltar, y uno más bajo para lo que se vence rápido.

## 6. Cómo usarlo

Con los tres pasos de siempre ([instrucciones](../Producción/instrucciones/explicacion.md)) ahora sale también `stock_por_nivel.csv`:

| date | store_id | item_id | stock_50 | stock_80 | stock_90 | stock_95 |
|---|---|---|---|---|---|---|
| 2015-12-24 | CA_3 | FOODS_3_120 | 58 | 73 | 78 | 83 |

Se lee así: para que el 24 de diciembre alcance con 90 % de confianza, hacen falta 78 unidades.

**No sumes los 8 días.** Si comprás una vez por semana, la suma del nivel 80 alcanza el 92 % de las veces y la del 90, el 97 %: comprarías de más. Pasa porque los días de mucha venta no caen todos juntos, y lo que sobra uno compensa lo que falta otro. Para una compra semanal habría que entrenar el modelo sobre el total de los 8 días.

Para repetir la medición, desde la raíz: `python 04_scripts/evaluacion_stock.py`.

## 7. Límites

- **Vemos ventas, no demanda.** Si un producto se agotó, los datos muestran menos de lo que la gente quería. El stock real necesario puede ser mayor.
- **Cada día se mira solo:** lo que sobra hoy no se descuenta de mañana.
- **Falta la medición limpia.** Los 13 momentos se usaron para elegir el método. Las ventas de 2016 de M5 servirían para eso y no se tocaron.
- **Los picos nunca vistos no se anticipan**, ni con el nivel 95.

## 8. Cómo contarlo en una entrevista

> "El modelo predecía bien la venta media, pero comprar con eso te deja sin stock casi 4 de cada 10 días. Entrené modelos por cuantiles para distintos niveles de servicio y comprobé en 13 momentos de un año que cumplieran: el de 90 alcanzó 91 % de los días, con 27 % menos de sobrante que la regla simple. No inventé costos: le doy al negocio la tabla para que elija."

Preguntas probables:

- **¿Cómo sabés que el 90 % es real?** Lo medí en días que el modelo no vio, y también por serie y por momento, porque el promedio puede esconder problemas.
- **¿Por qué no sumar un margen fijo al pronóstico?** Lo probé. Cumple en promedio, pero con más sobrante: unos productos son más inciertos que otros.
- **¿Qué harías si tuvieras los costos?** El mejor nivel es `costo de faltante / (costo de faltante + costo de sobrante)`. Si faltar cuesta 9 y sobrar 1, es 90. No hay que rehacer el método, solo elegir el nivel.

## 9. Para practicar

1. En el notebook 07, buscá qué serie cumple peor el nivel 90. ¿Cuánto le falta?
2. En `Producción/stock.py`, agregá el nivel 99 y corré `python 04_scripts/evaluacion_stock.py` (tarda unos minutos). ¿Cuánto sobrante suma? ¿Le creerías?

**Preguntas de repaso**

1. Si un modelo de nivel 90 alcanza el 99 % de los días, ¿es una buena noticia?
2. ¿Por qué el nivel 50 y el modelo único dan casi lo mismo?
3. Faltar cuesta 4 por unidad y sobrar cuesta 1. ¿Qué nivel conviene?

<details>
<summary>Respuestas</summary>

1. No del todo: está comprando de más. Calibrado quiere decir cerca de 90, no lo más alto posible.
2. Porque castigar igual los dos errores es lo mismo que minimizar el error absoluto, y las dos cosas llevan a la mediana. La diferencia es el redondeo.
3. 4 / (4 + 1) = 0,80: el nivel 80.

Del ejercicio 2: el nivel 99 depende de 1 de cada 100 días, así que hay muy pocos ejemplos para aprenderlo y para comprobarlo.

</details>
