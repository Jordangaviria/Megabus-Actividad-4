"""
Modelos de aprendizaje NO supervisado (capítulo 16, técnicas de agrupamiento).

* K-Means (k-medias): parte las estaciones en k grupos; cada estación va al grupo
  cuyo centro (promedio) le queda más cerca. El número k se elige con el método del
  codo y el coeficiente de silueta.
* Agrupamiento jerárquico aglomerativo (Ward): empieza con cada estación sola y va
  uniendo las dos más parecidas hasta formar un árbol (dendrograma). Sirve para
  confirmar los grupos de K-Means con un método distinto.
* DBSCAN: agrupa los días por densidad. Los días que no tienen suficientes vecinos
  parecidos quedan como ruido (-1): son los días atípicos o anomalías.

Ningún modelo recibe etiquetas: los grupos salen solo de los datos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

SEMILLA_MODELOS = 42

# Nombre corto (gráficos) y descripción (tablas) de cada tipo de estación.
TIPOS_ESTACION = {
    "Alta demanda": "Intercambiadores y estaciones muy grandes: mucho volumen en la mañana y en la tarde",
    "Origen": "Barrios: la gente se sube en la mañana para ir a trabajar o estudiar",
    "Destino": "Centro: la gente llega en la mañana y se sube en la tarde para volver a casa",
    "Mixto": "Corredores con comercio, oficinas y estudio: movimiento en la mañana, al mediodía y en la tarde",
}
ORDEN_TIPOS = list(TIPOS_ESTACION)
NOMBRE_ANOMALIA = "Atípico"


# ------------------------------------------------------------------ K-Means ----
def evaluar_k(X: np.ndarray, k_min: int = 2, k_max: int = 8, semilla: int = SEMILLA_MODELOS) -> pd.DataFrame:
    """Inercia (método del codo) y silueta de K-Means para cada k del rango."""
    if k_min < 2:
        raise ValueError("k debe ser al menos 2.")
    k_max = min(k_max, len(X) - 1)
    if k_max < k_min:
        raise ValueError("No hay suficientes datos para probar ese rango de k.")
    filas = []
    for k in range(k_min, k_max + 1):
        modelo = KMeans(n_clusters=k, n_init=20, random_state=semilla).fit(X)
        filas.append({"k": k, "inercia": modelo.inertia_, "silueta": silhouette_score(X, modelo.labels_)})
    return pd.DataFrame(filas)


def mejor_k(tabla_k: pd.DataFrame) -> int:
    """El k con la silueta más alta (grupos más compactos y mejor separados)."""
    return int(tabla_k.loc[tabla_k["silueta"].idxmax(), "k"])


def agrupar_kmeans(X: np.ndarray, k: int, semilla: int = SEMILLA_MODELOS):
    """Etiquetas de K-Means (0 ... k-1) y el modelo entrenado."""
    if not 2 <= k < len(X):
        raise ValueError(f"k debe estar entre 2 y {len(X) - 1}.")
    modelo = KMeans(n_clusters=k, n_init=20, random_state=semilla).fit(X)
    return modelo.labels_.copy(), modelo


def nombrar_grupos_estaciones(rasgos: pd.DataFrame, etiquetas) -> dict:
    """Pone nombre a cada grupo leyendo su promedio (regla simple y explicable).

    * Alta demanda: su volumen típico es más de 3 veces la mediana (log10 + 0,5).
    * Destino: en la tarde se sube al menos 15 puntos más que en la mañana.
    * Origen: en la mañana se sube al menos 10 puntos más que en la tarde.
    * Mixto: ninguno de los anteriores.
    """
    medias = rasgos.groupby(np.asarray(etiquetas))[["pct_manana", "pct_tarde", "log_volumen"]].mean()
    corte_volumen = rasgos["log_volumen"].median() + 0.5
    nombres = {}
    for grupo, fila in medias.iterrows():
        if fila["log_volumen"] >= corte_volumen:
            base = "Alta demanda"
        elif fila["pct_tarde"] - fila["pct_manana"] >= 0.15:
            base = "Destino"
        elif fila["pct_manana"] - fila["pct_tarde"] >= 0.10:
            base = "Origen"
        else:
            base = "Mixto"
        nombres[grupo] = base
    # Si dos grupos reciben el mismo nombre (k forzado), se numeran.
    repetidos = pd.Series(nombres).value_counts()
    contador = {}
    for grupo in sorted(nombres):
        base = nombres[grupo]
        if repetidos[base] > 1:
            contador[base] = contador.get(base, 0) + 1
            nombres[grupo] = f"{base} {contador[base]}"
    return nombres


def ordenar_grupos(nombres: dict) -> dict:
    """Numera los grupos 1..k en un orden fijo (Alta demanda, Origen, Destino, Mixto)."""
    def clave(grupo):
        nombre = nombres[grupo]
        base = nombre.rsplit(" ", 1)[0] if nombre.rsplit(" ", 1)[-1].isdigit() else nombre
        return (ORDEN_TIPOS.index(base) if base in ORDEN_TIPOS else len(ORDEN_TIPOS), nombre)
    return {grupo: i + 1 for i, grupo in enumerate(sorted(nombres, key=clave))}


# ------------------------------------------------------------- Jerárquico ----
def agrupar_jerarquico(X: np.ndarray, k: int):
    """Agrupamiento aglomerativo con el criterio de Ward; corta el árbol en k grupos."""
    if not 2 <= k < len(X):
        raise ValueError(f"k debe estar entre 2 y {len(X) - 1}.")
    arbol = linkage(X, method="ward")
    etiquetas = fcluster(arbol, t=k, criterion="maxclust") - 1
    return etiquetas, arbol


def alinear_etiquetas(referencia, otras) -> np.ndarray:
    """Renumera 'otras' para que coincidan al máximo con 'referencia' (solo cambia los números)."""
    ref, otr = np.asarray(referencia), np.asarray(otras)
    ids_ref, ids_otr = np.unique(ref), np.unique(otr)
    coincidencias = np.array([[np.sum((otr == a) & (ref == b)) for b in ids_ref] for a in ids_otr])
    filas, columnas = linear_sum_assignment(-coincidencias)
    mapa = {ids_otr[i]: ids_ref[j] for i, j in zip(filas, columnas)}
    siguiente = int(ids_ref.max()) + 1
    for a in ids_otr:
        if a not in mapa:
            mapa[a] = siguiente
            siguiente += 1
    return np.array([mapa[x] for x in otr])


def coincidencia(etiquetas_a, etiquetas_b) -> float:
    """Índice de Rand ajustado (ARI): 1 = mismas particiones, 0 = coincidencia al azar."""
    return float(adjusted_rand_score(etiquetas_a, etiquetas_b))


# ----------------------------------------------------------------- DBSCAN ----
def distancias_k(X: np.ndarray, k: int, ordenar: bool = True) -> np.ndarray:
    """Distancia de cada punto a su k-ésimo vecino más cercano (contando el propio punto,
    igual que min_samples de DBSCAN). Por defecto, ordenada de menor a mayor."""
    if not 2 <= k <= len(X):
        raise ValueError("k debe estar entre 2 y el número de datos.")
    distancias, _ = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)
    return np.sort(distancias[:, -1]) if ordenar else distancias[:, -1]


def elegir_eps(X: np.ndarray, min_muestras: int):
    """eps de DBSCAN en el 'codo' de la curva de k-distancias.

    El codo es el punto de la curva más alejado de la recta que une su inicio y su
    final: ahí la distancia deja de crecer suave y empieza a dispararse.
    """
    d = distancias_k(X, min_muestras)
    x = np.arange(len(d), dtype=float)
    x2, y1, y2 = x[-1], d[0], d[-1]
    distancia_a_recta = np.abs((y2 - y1) * x - x2 * d + x2 * y1) / np.hypot(y2 - y1, x2)
    return float(d[int(np.argmax(distancia_a_recta))]), d


def agrupar_dbscan(X: np.ndarray, eps: float, min_muestras: int) -> np.ndarray:
    """Etiquetas de DBSCAN; -1 significa ruido (dato atípico)."""
    if eps <= 0:
        raise ValueError("eps debe ser positivo.")
    return DBSCAN(eps=eps, min_samples=min_muestras).fit_predict(X)


def nombrar_grupos_dias(matriz_dias: pd.DataFrame, etiquetas) -> dict:
    """Nombra los grupos de días por su volumen: el más alto es día hábil, el más bajo domingo o festivo."""
    etiquetas = np.asarray(etiquetas)
    medias = (pd.Series(matriz_dias["log_total"].to_numpy(), index=etiquetas)
              .groupby(level=0).mean().drop(-1, errors="ignore").sort_values(ascending=False))
    nombres = {-1: NOMBRE_ANOMALIA} if (etiquetas == -1).any() else {}
    if len(medias) == 3:
        for grupo, nombre in zip(medias.index, ["Día hábil", "Sábado", "Domingo o festivo"]):
            nombres[grupo] = nombre
    else:
        for i, grupo in enumerate(medias.index, 1):
            nombres[grupo] = f"Tipo de día {i}"
    return nombres


def describir_anomalias(matriz_dias: pd.DataFrame, etiquetas, calendario: pd.DataFrame) -> pd.DataFrame:
    """Para cada día atípico: cuánto cambió frente a su tipo de día y en qué hora se nota más."""
    etiquetas = np.asarray(etiquetas)
    cal = calendario.set_index("fecha")
    horas = [c for c in matriz_dias.columns if c.startswith("h")]
    normales = matriz_dias[etiquetas != -1]
    filas = []
    for fecha in matriz_dias.index[etiquetas == -1]:
        tipo = cal.loc[fecha, "tipo_dia"]
        referencia = normales[cal.loc[normales.index, "tipo_dia"].to_numpy() == tipo]
        diferencia = (matriz_dias.loc[fecha, horas] - referencia[horas].mean()) * 100
        hora = diferencia.abs().idxmax()
        total = 10 ** matriz_dias.loc[fecha, "log_total"]
        tipico = (10 ** referencia["log_total"]).mean()
        filas.append({
            "fecha": fecha,
            "dia_semana": cal.loc[fecha, "dia_semana"],
            "tipo_dia": tipo,
            "validaciones": int(round(total)),
            "tipico_mismo_tipo": int(round(tipico)),
            "variacion_total_pct": round((total / tipico - 1) * 100, 1),
            "hora_mas_distinta": int(hora[1:]),
            "cambio_en_esa_hora_pp": round(float(diferencia[hora]), 1),
        })
    return pd.DataFrame(filas)
