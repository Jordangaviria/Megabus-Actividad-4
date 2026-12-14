"""
Preparación de los datos: carga, limpieza y construcción de características.

Convierte las 65.520 filas de validaciones (día x hora x estación) en dos tablas que
los modelos pueden agrupar:

* matriz_dias(): una fila por día, con el peso de cada hora en el total del día y el
  tamaño del día (logaritmo del total). Sirve para encontrar tipos de día y días raros.
* caracteristicas_estaciones(): una fila por estación con 6 rasgos que describen
  cómo se usa: cuánto se mueve en la mañana, en el valle y en la tarde, cuánto cae el
  fin de semana y qué tan grande es.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .rutas import CARPETA_DATOS

HORAS = list(range(5, 23))
COLUMNAS_VALIDACIONES = {"fecha", "hora", "estacion_id", "sistema", "validaciones"}
COLUMNAS_CALENDARIO = {"fecha", "dia_semana", "festivo", "tipo_dia"}

# Franjas del día usadas para describir cada estación (horas incluidas).
FRANJAS = {
    "pct_manana": range(5, 9),    # 5:00 a 8:59
    "pct_valle": range(9, 16),    # 9:00 a 15:59
    "pct_tarde": range(16, 20),   # 16:00 a 19:59
}
RASGOS_ESTACION = ["pct_manana", "pct_valle", "pct_tarde", "ratio_sabado", "ratio_domingo", "log_volumen"]


def _validar_columnas(df: pd.DataFrame, requeridas: set[str], nombre: str) -> None:
    if df is None or len(df) == 0:
        raise ValueError(f"La tabla '{nombre}' está vacía.")
    faltan = requeridas - set(df.columns)
    if faltan:
        raise ValueError(f"A la tabla '{nombre}' le faltan columnas: {sorted(faltan)}")


def cargar_datos(carpeta: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Lee los CSV (por defecto, de 1_Fuentes_de_datos) y une las validaciones con el tipo de día."""
    carpeta = Path(carpeta) if carpeta else CARPETA_DATOS
    validaciones = pd.read_csv(carpeta / "validaciones_hora.csv")
    calendario = pd.read_csv(carpeta / "calendario.csv")
    estaciones = pd.read_csv(carpeta / "estaciones.csv")
    _validar_columnas(validaciones, COLUMNAS_VALIDACIONES, "validaciones_hora")
    _validar_columnas(calendario, COLUMNAS_CALENDARIO, "calendario")

    if validaciones["validaciones"].isna().any() or (validaciones["validaciones"] < 0).any():
        raise ValueError("Hay validaciones vacías o negativas.")
    datos = validaciones.merge(calendario[["fecha", "dia_semana", "festivo", "tipo_dia"]],
                               on="fecha", how="left", validate="many_to_one")
    if datos["tipo_dia"].isna().any():
        raise ValueError("Hay fechas de validaciones que no están en el calendario.")
    return {"validaciones": datos, "calendario": calendario, "estaciones": estaciones}


def perfil_sistema(validaciones: pd.DataFrame, excluir_fechas=()) -> pd.DataFrame:
    """Participación (%) de cada hora en el día promedio, por tipo de día."""
    v = validaciones[~validaciones["fecha"].isin(set(excluir_fechas))]
    tabla = v.pivot_table(index="hora", columns="tipo_dia", values="validaciones", aggfunc="sum")
    return tabla / tabla.sum() * 100


def matriz_dias(validaciones: pd.DataFrame) -> pd.DataFrame:
    """Una fila por día: % de cada hora en el total del día + log10 del total."""
    _validar_columnas(validaciones, COLUMNAS_VALIDACIONES, "validaciones")
    por_hora = validaciones.pivot_table(index="fecha", columns="hora", values="validaciones",
                                        aggfunc="sum", fill_value=0)
    por_hora = por_hora.reindex(columns=HORAS, fill_value=0)
    total = por_hora.sum(axis=1)
    if (total <= 0).any():
        raise ValueError("Hay días sin validaciones; no se puede calcular su perfil.")
    matriz = por_hora.div(total, axis=0)
    matriz.columns = [f"h{h:02d}" for h in HORAS]
    matriz["log_total"] = np.log10(total)
    matriz.index.name = "fecha"
    return matriz


def caracteristicas_estaciones(validaciones: pd.DataFrame, excluir_fechas=()) -> pd.DataFrame:
    """Seis rasgos por estación, calculados sin los días que se indiquen (p. ej. anomalías).

    * pct_manana, pct_valle, pct_tarde: qué parte de un día hábil cae en cada franja.
    * ratio_sabado, ratio_domingo: volumen de un sábado / domingo-festivo frente a un día hábil.
    * log_volumen: log10 de las validaciones de un día hábil promedio (tamaño de la estación).
    """
    _validar_columnas(validaciones, COLUMNAS_VALIDACIONES | {"tipo_dia"}, "validaciones")
    v = validaciones[~validaciones["fecha"].isin(set(excluir_fechas))]
    habil = v[v["tipo_dia"] == "laboral"]
    if habil.empty:
        raise ValueError("No quedan días hábiles para calcular los rasgos.")

    por_hora = habil.pivot_table(index="estacion_id", columns="hora", values="validaciones",
                                 aggfunc="sum", fill_value=0).reindex(columns=HORAS, fill_value=0)
    total_habil = por_hora.sum(axis=1)
    rasgos = pd.DataFrame(index=por_hora.index)
    for nombre, horas in FRANJAS.items():
        rasgos[nombre] = por_hora[list(horas)].sum(axis=1) / total_habil

    diario = v.groupby(["estacion_id", "fecha", "tipo_dia"], as_index=False)["validaciones"].sum()
    promedio = diario.pivot_table(index="estacion_id", columns="tipo_dia", values="validaciones",
                                  aggfunc="mean")
    for tipo in ("laboral", "sabado", "domingo_festivo"):
        if tipo not in promedio.columns:
            raise ValueError(f"No hay días de tipo '{tipo}' para calcular los rasgos.")
    rasgos["ratio_sabado"] = promedio["sabado"] / promedio["laboral"]
    rasgos["ratio_domingo"] = promedio["domingo_festivo"] / promedio["laboral"]
    rasgos["log_volumen"] = np.log10(promedio["laboral"])
    rasgos["volumen_dia_habil"] = promedio["laboral"].round(0)
    rasgos.index.name = "estacion_id"
    return rasgos


def perfiles_horarios(validaciones: pd.DataFrame, excluir_fechas=(), tipo_dia: str = "laboral") -> pd.DataFrame:
    """Participación (%) de cada hora para cada estación en un tipo de día."""
    v = validaciones[(~validaciones["fecha"].isin(set(excluir_fechas))) & (validaciones["tipo_dia"] == tipo_dia)]
    tabla = v.pivot_table(index="estacion_id", columns="hora", values="validaciones",
                          aggfunc="sum", fill_value=0).reindex(columns=HORAS, fill_value=0)
    return tabla.div(tabla.sum(axis=1), axis=0) * 100


def estandarizar(tabla: pd.DataFrame, columnas=None):
    """Pone cada rasgo en media 0 y desviación 1, para que ninguno pese más por su escala."""
    columnas = list(columnas) if columnas is not None else list(tabla.columns)
    escalador = StandardScaler()
    X = escalador.fit_transform(tabla[columnas].to_numpy(dtype=float))
    return X, escalador
