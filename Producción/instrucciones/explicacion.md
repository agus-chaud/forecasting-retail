# Cómo correr el código de producción

Predice las ventas de los próximos 8 días para las 20 series (10 productos en 2 tiendas). Son tres scripts, que se corren en orden y desde esta carpeta.

Para entender **por qué** el código está hecho así, ver la [guía 1](../../01_Documentos/guia_01_produccion_corregida.md).

## Antes de empezar

- Tener instaladas las librerías de `requirements.txt`.
- Haber corrido el notebook `01_Importacion_Datos.ipynb`, que crea `02_datos/03_Entrenamiento/tablon_analitico.parquet`.

## Los tres pasos

### 1. Preparar los datos

```bash
python preparar_datos.py
```

Crea dos archivos en esta carpeta:

- `train.pkl`: la historia para entrenar, hasta el 2015-11-10.
- `DatosParaProduccion.csv`: los últimos 23 días. Los primeros 15 son historia conocida y los 8 finales son los que se van a predecir, con las ventas en 0 porque todavía no se conocen.

Si ya tenés estos archivos de otra fuente, pasá directo al paso 2.

### 2. Entrenar

```bash
python reentrenamiento.py
```

Entrena un modelo por serie y guarda:

- `lista_modelos_retail.pkl`: los 20 modelos.
- `encoders/`: dos archivos por serie, que pasan el texto (eventos, mes, día) a números. Cada modelo necesita los suyos.

### 3. Predecir

```bash
python ejecucion.py
```

Guarda `predicciones.csv`, con una fila por fecha, tienda y producto: 160 filas (20 series por 8 días).

## Si algo falla

| Mensaje | Qué hacer |
|---|---|
| No encuentra `tablon_analitico.parquet` | Correr el notebook 01 |
| No encuentra `train.pkl` | Correr el paso 1 |
| No encuentra un archivo de `encoders/` | Volver a correr el paso 2: los modelos guardados antes de la corrección no sirven |

## Para saber si está funcionando bien

Desde la raíz del repo:

- `python -m pytest` revisa en segundos que no hayan vuelto los errores corregidos.
- `python 04_scripts/medir_produccion.py` mide cuánto se equivoca. Tarda un par de minutos. La referencia es 8,4 unidades por día.
