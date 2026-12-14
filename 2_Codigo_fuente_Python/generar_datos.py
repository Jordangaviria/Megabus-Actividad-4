"""
Regenera la muestra de datos en la carpeta 1_Fuentes_de_datos/ y verifica su calibración.

    python generar_datos.py                 # misma semilla = exactamente los mismos datos
    python generar_datos.py --semilla 7     # otra muestra con la misma estructura
"""

import argparse

from megabus_ns import generador


def main():
    parser = argparse.ArgumentParser(description="Genera la muestra simulada de validaciones del Megabús.")
    parser.add_argument("--datos", default=None, help="carpeta de datos (por defecto: ../1_Fuentes_de_datos)")
    parser.add_argument("--semilla", type=int, default=generador.SEMILLA)
    args = parser.parse_args()
    datos = generador.generar(args.datos, args.semilla)
    for ruta in generador.guardar(datos, args.datos):
        print("Guardado:", ruta)
    print("\nCalibración contra los totales reales de Megabús S.A.:")
    print(generador.verificar_calibracion(datos["validaciones"], args.datos).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
