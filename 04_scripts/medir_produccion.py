"""
Mide cuánto se equivoca el código de Producción/ contra las dos reglas simples.

Usa la medición común del proyecto (evaluacion.py, DEC-018): 13 momentos de un año, 8 días
de pronóstico y las 20 series. Sirve para revisar rápido un cambio en Producción/ sin
abrir los notebooks.

Cómo lanzarlo, desde la raíz del repo:  python 04_scripts/medir_produccion.py
"""

import evaluacion as ev


def main():
    metodos = {
        nombre: ev.METODOS[nombre]
        for nombre in ["semana pasada", "media 4 semanas", "modelo único"]
    }
    print("Midiendo 13 momentos; puede tardar varios minutos...", flush=True)
    resultados = ev.evaluar(metodos, ev.cargar_datos())

    print("\nError medio (unidades por día) según el último día conocido:")
    print(ev.error_medio(resultados, ["corte"]).round(1).to_string())
    print("\nTabla comparativa:")
    print(ev.tabla_comparativa(resultados).round(2).to_string())


if __name__ == "__main__":
    main()
