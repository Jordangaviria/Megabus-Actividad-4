"""Rutas del proyecto, para que el código funcione desde cualquier carpeta.

Estructura del repositorio:
    1_Fuentes_de_datos/        datos (CSV)
    2_Codigo_fuente_Python/    este código, las pruebas y los resultados
"""

from pathlib import Path

CARPETA_CODIGO = Path(__file__).resolve().parents[1]
CARPETA_DATOS = CARPETA_CODIGO.parent / "1_Fuentes_de_datos"
CARPETA_RESULTADOS = CARPETA_CODIGO / "resultados"
