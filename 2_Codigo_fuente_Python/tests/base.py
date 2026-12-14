"""Utilidades compartidas por las pruebas: rutas y un análisis calculado una sola vez."""

from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

RAIZ = Path(__file__).resolve().parents[1]          # 2_Codigo_fuente_Python
DATOS = RAIZ.parent / "1_Fuentes_de_datos"


@lru_cache(maxsize=1)
def datos_cargados():
    from megabus_ns import preparacion as prep
    return prep.cargar_datos(DATOS)


@lru_cache(maxsize=1)
def analisis_completo():
    """Días con DBSCAN y estaciones con K-Means/Ward, igual que main.py."""
    from megabus_ns import analisis
    datos = datos_cargados()
    dias = analisis.analizar_dias(datos["validaciones"], datos["calendario"])
    atipicos = list(dias["tabla"].index[dias["tabla"]["es_atipico"]])
    estaciones = analisis.analizar_estaciones(datos["validaciones"], datos["estaciones"], atipicos)
    return datos, dias, estaciones


def fechas_escenarios():
    import pandas as pd
    return set(pd.read_csv(DATOS / "escenarios_simulados.csv")["fecha"])
