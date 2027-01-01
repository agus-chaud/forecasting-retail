# Cómo correr el código de producción

Predice las ventas de los próximos 8 días para las 20 series (10 productos en 2 tiendas) y calcula cuánto stock hace falta. Son tres scripts, que se corren en orden y desde esta carpeta.

Para entender **por qué** el modelo está hecho así, ver la [guía 3](../../01_Documentos/guia_03_un_solo_modelo.md) (pronóstico) y la [guía 4](../../01_Documentos/guia_04_stock_por_nivel_de_servicio.md) (stock).

## Antes de empezar

- Tener instaladas las librerías de `requirements.txt`.
- Haber corrido el notebook `01_Importacion_Datos.ipynb`, que crea `02_datos/03_Entrenamiento/tablon_analitico.parquet`.

## Los tres pasos

### 1. Preparar los datos

```bash
python preparar_datos.py
```

Crea dos archivos en esta carpeta:

- `train.pkl`: toda la historia conocida, hasta 8 días antes de la última fecha de los datos (2015-12-23).
- `DatosParaProduccion.csv`: los últimos 63 días conocidos y los 8 que se van a predecir. En esos 8 la columna `ventas` está vacía, porque todavía no se conocen, y `sell_price` tiene el precio previsto.

### 2. Entrenar

```bash
python reentrenamiento.py
```

Entrena el modelo del pronóstico y uno por cada nivel de stock, y guarda todo en `modelo_unico.pkl`. Tarda menos de un minuto.

### 3. Predecir

```bash
python ejecucion.py
```

Guarda dos archivos, con una fila por fecha, tienda y producto: 160 filas (20 series por 8 días).

- `predicciones.csv`: cuánto se espera vender.
- `stock_por_nivel.csv`: cuánto stock hace falta. La columna `stock_90` es el que debería alcanzar 90 de cada 100 días.

## Cómo usar el pronóstico

- **Tiende a quedarse corto**, entre 1 y 2 unidades por día en promedio. Para comprar mercadería usá `stock_por_nivel.csv`.
- **Elegí la columna según cada cuánto aceptás quedarte corto.** `stock_80` falla 2 de cada 10 días; `stock_95`, 1 de cada 20, pero sobra el doble.
- **No sumes los 8 días de stock** para hacer una sola compra: da más de lo necesario.
- **El 25 de diciembre siempre da 0**, porque las tiendas cierran. Si una tienda va a cerrar otro día, hay que poner ese 0 a mano.

## Con datos nuevos

Hay que agregar las ventas nuevas al tablón, junto con 8 días futuros con su precio, y correr los tres pasos. Las ventas de esos 8 días no se usan: `preparar_datos.py` las vacía.

## Si algo falla

| Mensaje | Qué hacer |
|---|---|
| No encuentra `tablon_analitico.parquet` | Correr el notebook 01 |
| No encuentra `train.pkl` | Correr el paso 1 |
| No encuentra `modelo_unico.pkl` | Correr el paso 2 |
| "modelo_unico.pkl es de una versión anterior" | Correr el paso 2 |
| "Las series de DatosParaProduccion.csv no son las del entrenamiento" | Se agregó o se quitó un producto. Correr los pasos 1 y 2 de nuevo |

## Para saber si está funcionando bien

Desde la raíz del repo:

- `python -m pytest` revisa que no haya errores conocidos.
- `python 04_scripts/medir_produccion.py` mide cuánto se equivoca. Tarda unos minutos. La referencia es 7,5 unidades por día.
- `python 04_scripts/evaluacion_stock.py` comprueba si cada nivel de stock alcanza lo que promete. También tarda unos minutos.

## La carpeta `anterior/`

Tiene el modelo que se usaba antes: uno por serie. No hace falta para predecir. Queda para poder repetir la comparación de los notebooks 05 y 06.
