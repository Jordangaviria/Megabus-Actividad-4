"""
Actividad 4 - Aprendizaje no supervisado sobre el Megabús (Pereira - Dosquebradas).

Uso:
    python main.py                  # análisis completo con gráficos (carpeta resultados/)
    python main.py --k 3            # fuerza el número de grupos de estaciones
    python main.py --sin-graficos   # solo tablas y resumen (más rápido)
"""

import argparse
import sys

import matplotlib

matplotlib.use("Agg")  # guarda los gráficos sin abrir ventanas

from megabus_ns.analisis import ejecutar_todo


def leer_argumentos(argv=None):
    parser = argparse.ArgumentParser(description="Agrupamiento de estaciones y días del Megabús.")
    parser.add_argument("--datos", default=None, help="carpeta con los CSV (por defecto: ../1_Fuentes_de_datos)")
    parser.add_argument("--salida", default=None, help="carpeta de resultados (por defecto: resultados)")
    parser.add_argument("--k", type=int, default=None, help="número de grupos de estaciones (por defecto: por silueta)")
    parser.add_argument("--min-muestras", type=int, default=5, help="min_samples de DBSCAN (por defecto: 5)")
    parser.add_argument("--sin-graficos", action="store_true", help="no generar los gráficos")
    args = parser.parse_args(argv)
    if args.k is not None and not 2 <= args.k <= 8:
        parser.error("--k debe estar entre 2 y 8")
    if args.min_muestras < 2:
        parser.error("--min-muestras debe ser al menos 2")
    return args


def main(argv=None) -> int:
    args = leer_argumentos(argv)
    ejecutar_todo(args.datos, args.salida, k=args.k, graficos=not args.sin_graficos,
                  min_muestras=args.min_muestras)
    return 0


if __name__ == "__main__":
    sys.exit(main())
