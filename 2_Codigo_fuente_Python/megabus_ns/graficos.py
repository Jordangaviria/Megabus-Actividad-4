"""
Gráficos del análisis. Cada función devuelve la figura y, si se le da una ruta, la guarda en PNG.

Colores: paleta categórica validada para daltonismo (azul, naranja, aguamarina, amarillo).
El color sigue al grupo, no a su posición: "Origen" siempre es naranja.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram

AZUL, NARANJA, AGUA, AMARILLO = "#257de0", "#f47230", "#00b894", "#f2a600"
EXTRA = ["#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ROJO_ALERTA = "#dc3c3d"
TINTA, TINTA_2, REJILLA, EJE, GRIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#c9c9c9"

COLOR_TIPO_ESTACION = {"Alta demanda": AZUL, "Origen": NARANJA, "Destino": AGUA, "Mixto": AMARILLO}
COLOR_TIPO_DIA = {"Día hábil": AZUL, "Sábado": NARANJA, "Domingo o festivo": AGUA, "Atípico": ROJO_ALERTA}
MARCADOR_TIPO_DIA = {"Día hábil": "o", "Sábado": "s", "Domingo o festivo": "^", "Atípico": "X"}
ETIQUETA_TIPO_DIA = {"laboral": "Día hábil", "sabado": "Sábado", "domingo_festivo": "Domingo o festivo"}
CAJA = {"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.9}
NOTA = "Datos: muestra simulada calibrada con cifras reales de Megabús S.A. (sep.-nov. 2025)."
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


def color_de(nombre: str, mapa: dict) -> str:
    """Color fijo por nombre de grupo; los nombres numerados ('Origen 2') usan colores extra."""
    if nombre in mapa:
        return mapa[nombre]
    return EXTRA[abs(hash(nombre)) % len(EXTRA)]


def num(valor: float, decimales: int = 0) -> str:
    """Número con formato colombiano: punto de miles y coma decimal."""
    texto = f"{valor:,.{decimales}f}"
    return texto.replace(",", "§").replace(".", ",").replace("§", ".")


def fecha_corta(fecha: str) -> str:
    anio, mes, dia = fecha.split("-")
    return f"{int(dia)}-{MESES[int(mes) - 1]}"


def _estilo():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "text.color": TINTA,
        "axes.edgecolor": EJE, "axes.linewidth": 0.8, "axes.labelcolor": TINTA_2,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": TINTA,
        "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "xtick.color": TINTA_2, "ytick.color": TINTA_2, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 110,
        "savefig.dpi": 150, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def _cerrar(fig, titulo: str, subtitulo: str, ruta, nota: str = NOTA, espacio_paneles: float = 0.0):
    alto = fig.get_figheight()
    fig.subplots_adjust(top=1 - (0.95 + espacio_paneles) / alto)
    fig.text(0.015, 1 - 0.10 / alto, titulo, ha="left", va="top", fontsize=13, fontweight="bold", color=TINTA)
    fig.text(0.015, 1 - 0.42 / alto, subtitulo, ha="left", va="top", fontsize=9.5, color=TINTA_2)
    fig.text(0.015, 0.012, nota, ha="left", fontsize=7.5, color=TINTA_2)
    if ruta is not None:
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta, bbox_inches="tight", facecolor="white")
    return fig


# ------------------------------------------------------------------ 1 ---------
def perfil_sistema(perfil: pd.DataFrame, ruta=None):
    """Participación de cada hora en el día, por tipo de día (tabla de preparacion.perfil_sistema)."""
    _estilo()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(bottom=0.14)
    for tipo in ["laboral", "sabado", "domingo_festivo"]:
        serie = perfil[tipo]
        nombre = ETIQUETA_TIPO_DIA[tipo]
        ax.plot(serie.index, serie.values, color=COLOR_TIPO_DIA[nombre], lw=2, label=nombre,
                solid_capstyle="round", solid_joinstyle="round")
        hora_max = int(serie.idxmax())
        ax.plot(hora_max, serie.max(), "o", ms=8, color=COLOR_TIPO_DIA[nombre], mec="white", mew=2)
        ax.annotate(f"{nombre}: pico a las {hora_max} h ({num(serie.max(), 1)} %)",
                    (hora_max, serie.max()), xytext=(6, 6), textcoords="offset points",
                    fontsize=8.5, color=TINTA, bbox=CAJA)
    ax.set_xticks(list(perfil.index))
    ax.set_xlabel("Hora del día")
    ax.set_ylabel("% de las validaciones del día")
    ax.set_ylim(0, perfil.max().max() * 1.22)
    ax.legend(loc="upper left", ncols=3, fontsize=9)
    return _cerrar(fig, "Así se mueve el sistema en un día típico",
                   "Validaciones por hora como % del total del día, según el tipo de día", ruta)


# ------------------------------------------------------------------ 2 ---------
def k_distancia(distancias: np.ndarray, eps: float, min_muestras: int, etiquetas=None, ruta=None):
    """Curva de k-distancias de los días con el eps elegido; en rojo los días que DBSCAN dejó como ruido."""
    _estilo()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(bottom=0.15)
    orden = np.argsort(distancias)
    d = np.asarray(distancias)[orden]
    x = np.arange(1, len(d) + 1)
    ax.plot(x, d, color=AZUL, lw=2)
    ax.axhline(eps, color=TINTA_2, lw=1.5, ls=(0, (6, 4)))
    ax.text(2, eps, f"eps = {num(eps, 2)} (codo de la curva)", va="bottom", fontsize=8.5, color=TINTA, bbox=CAJA)
    if etiquetas is not None:
        ruido = np.asarray(etiquetas)[orden] == -1
        ax.plot(x[ruido], d[ruido], "o", ms=8, color=ROJO_ALERTA, mec="white", mew=2, zorder=3)
        primero = np.flatnonzero(ruido)[0]
        ax.annotate(f"{ruido.sum()} días atípicos: quedan lejos de todos los demás",
                    (x[primero], d[primero]), xytext=(-260, 25), textcoords="offset points",
                    fontsize=8.5, color=TINTA, bbox=CAJA,
                    arrowprops={"arrowstyle": "-", "color": TINTA_2, "lw": 0.8})
    ax.set_xlabel("Días ordenados de menor a mayor distancia")
    ax.set_ylabel(f"Distancia al vecino n.º {min_muestras}")
    return _cerrar(fig, "Cómo se eligió eps para DBSCAN",
                   f"Distancia de cada día a su vecino número {min_muestras} (datos estandarizados)", ruta)


# ------------------------------------------------------------------ 3 ---------
def dias_dbscan(coordenadas: np.ndarray, tabla_dias: pd.DataFrame, varianza: np.ndarray, ruta=None):
    """Días en el plano de los dos primeros componentes principales, con el grupo de DBSCAN."""
    _estilo()
    fig, ax = plt.subplots(figsize=(9, 5.6))
    fig.subplots_adjust(bottom=0.12)
    for nombre in ["Día hábil", "Sábado", "Domingo o festivo", "Atípico"]:
        filtro = (tabla_dias["nombre_grupo"] == nombre).to_numpy()
        if not filtro.any():
            continue
        ax.scatter(coordenadas[filtro, 0], coordenadas[filtro, 1], s=70 if nombre == "Atípico" else 42,
                   marker=MARCADOR_TIPO_DIA[nombre], color=COLOR_TIPO_DIA[nombre], edgecolor="white",
                   linewidth=1.5, label=f"{nombre} ({filtro.sum()} días)", zorder=3)
    es_atipico = (tabla_dias["nombre_grupo"] == "Atípico").to_numpy()
    normales = coordenadas[~es_atipico]
    for i in np.flatnonzero(es_atipico):
        fila = tabla_dias.iloc[i]
        cercano = normales[np.argmin(np.linalg.norm(normales - coordenadas[i], axis=1))]
        dx, dy = coordenadas[i] - cercano
        x_min, x_max = coordenadas[:, 0].min(), coordenadas[:, 0].max()
        if coordenadas[i, 0] < x_min + 0.3 * (x_max - x_min):
            dx = 1  # cerca del borde izquierdo: el nombre va a la derecha
        elif coordenadas[i, 0] > x_max - 0.3 * (x_max - x_min):
            dx = -1
        ax.annotate(f"{fecha_corta(fila.name)} ({fila['dia_semana']})", coordenadas[i],
                    xytext=(8 if dx >= 0 else -8, 8 if dy >= 0 else -12), textcoords="offset points",
                    ha="left" if dx >= 0 else "right", fontsize=8.5, color=TINTA, bbox=CAJA)
    ax.set_xlabel(f"Componente principal 1 ({num(varianza[0] * 100, 0)} % de la variación)")
    ax.set_ylabel(f"Componente principal 2 ({num(varianza[1] * 100, 0)} % de la variación)")
    ax.margins(x=0.08, y=0.10)
    ax.legend(loc="best", fontsize=9)
    return _cerrar(fig, "DBSCAN encontró 3 tipos de día y separó los días atípicos",
                   "Cada punto es un día (91 en total); los parecidos quedan cerca", ruta)


# ------------------------------------------------------------------ 4 ---------
def codo_silueta(tabla_k: pd.DataFrame, k_elegido: int, ruta=None):
    """Método del codo y coeficiente de silueta, en dos paneles (no comparten eje)."""
    _estilo()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.3))
    fig.subplots_adjust(bottom=0.15, wspace=0.28)
    elegido = tabla_k[tabla_k["k"] == k_elegido].iloc[0]
    for ax, col, titulo in [(a1, "inercia", "Inercia (método del codo)"),
                            (a2, "silueta", "Coeficiente de silueta")]:
        ax.plot(tabla_k["k"], tabla_k[col], color=AZUL, lw=2, marker="o", ms=6, mec="white", mew=1.5)
        ax.plot(k_elegido, elegido[col], "o", ms=11, color=AZUL, mec="white", mew=2, zorder=3)
        ax.annotate(f"k = {k_elegido}: {num(elegido[col], 2 if col == 'silueta' else 1)}",
                    (k_elegido, elegido[col]), xytext=(12, 10 if col == "inercia" else -16),
                    textcoords="offset points", fontsize=9, bbox=CAJA)
        ax.set_title(titulo, loc="left", fontsize=10)
        ax.set_xlabel("Número de grupos (k)")
        ax.set_xticks(tabla_k["k"])
    a1.set_ylabel("Suma de distancias² al centro")
    a2.set_ylabel("Silueta (más alto = mejor)")
    return _cerrar(fig, f"¿Cuántos grupos de estaciones? La silueta indica k = {k_elegido}",
                   "K-Means con k de 2 a 8 sobre los 6 rasgos estandarizados de las 39 estaciones", ruta,
                   espacio_paneles=0.3)


# ------------------------------------------------------------------ 5 ---------
def _orden_grupos(nombres_por_estacion: pd.Series) -> list:
    presentes = list(dict.fromkeys(nombres_por_estacion))
    base = [n for n in COLOR_TIPO_ESTACION if n in presentes]
    return base + sorted(n for n in presentes if n not in base)


def perfiles_grupos(perfiles: pd.DataFrame, nombres_por_estacion: pd.Series, ruta=None):
    """Perfil horario de cada estación (línea fina) y promedio del grupo (línea gruesa)."""
    _estilo()
    grupos = _orden_grupos(nombres_por_estacion)
    filas = int(np.ceil(len(grupos) / 2))
    fig, ejes = plt.subplots(filas, 2, figsize=(10, 3.1 * filas + 0.9), sharex=True, sharey=True)
    fig.subplots_adjust(bottom=0.10, hspace=0.35, wspace=0.08)
    ejes = np.atleast_1d(ejes).ravel()
    tope = perfiles.max().max() * 1.08
    for ax, grupo in zip(ejes, grupos):
        ids = nombres_por_estacion.index[nombres_por_estacion == grupo]
        color = color_de(grupo, COLOR_TIPO_ESTACION)
        for eid in ids:
            ax.plot(perfiles.columns, perfiles.loc[eid], color=color, lw=1, alpha=0.35)
        ax.plot(perfiles.columns, perfiles.loc[ids].mean(), color=color, lw=2.6)
        ax.set_title(f"{grupo} · {len(ids)} estaciones", loc="left", fontsize=10)
        ax.set_ylim(0, tope)
        ax.set_xticks([5, 7, 9, 11, 13, 15, 17, 19, 21])
    for ax in ejes[len(grupos):]:
        ax.set_visible(False)
    for ax in ejes[-2:]:
        ax.set_xlabel("Hora del día")
    for ax in ejes[::2]:
        ax.set_ylabel("% del día hábil")
    return _cerrar(fig, "Cada grupo de estaciones tiene su propia forma de moverse",
                   "Días hábiles: % de las validaciones por hora. Línea gruesa = promedio del grupo", ruta,
                   espacio_paneles=0.3)


# ------------------------------------------------------------------ 6 ---------
def mapa_grupos(estaciones: pd.DataFrame, nombres_por_estacion: pd.Series, prioridad=None, ruta=None):
    """Ubicación aproximada de las estaciones; cada panel resalta un grupo.

    Los nombres se escriben de la estación más grande a la más pequeña y se omiten
    los que se montarían sobre otro (la lista completa está en estaciones_grupos.csv).
    """
    _estilo()
    est = estaciones.set_index("estacion_id").loc[nombres_por_estacion.index]
    grupos = _orden_grupos(nombres_por_estacion)
    filas = int(np.ceil(len(grupos) / 2))
    fig, ejes = plt.subplots(filas, 2, figsize=(10, 3.4 * filas + 1.0), sharex=True, sharey=True)
    fig.subplots_adjust(bottom=0.05, hspace=0.12, wspace=0.04)
    ejes = np.atleast_1d(ejes).ravel()
    prioridad = (pd.Series(0, index=est.index) if prioridad is None
                 else pd.Series(prioridad).reindex(est.index).fillna(0))
    textos_por_eje = []
    for ax, grupo in zip(ejes, grupos):
        dentro = (nombres_por_estacion == grupo).to_numpy()
        ax.scatter(est["longitud"][~dentro], est["latitud"][~dentro], s=16, color=GRIS, zorder=2)
        ax.scatter(est["longitud"][dentro], est["latitud"][dentro], s=62,
                   color=color_de(grupo, COLOR_TIPO_ESTACION), edgecolor="white", linewidth=2, zorder=3)
        textos = []
        for eid in prioridad[dentro].sort_values(ascending=False).index:
            fila = est.loc[eid]
            nombre = fila["nombre"].replace("Intercambiador ", "")
            textos.append(ax.annotate(nombre, (fila["longitud"], fila["latitud"]), xytext=(5, 3),
                                      textcoords="offset points", fontsize=7.5, color=TINTA, zorder=4))
        textos_por_eje.append(textos)
        ax.set_title(f"{grupo} · {dentro.sum()} estaciones", loc="left", fontsize=10)
        ax.set_aspect("equal")
        ax.margins(x=0.14, y=0.06)
        ax.tick_params(labelbottom=False, labelleft=False, length=0)
        ax.grid(False)
        for lado in ax.spines.values():
            lado.set_visible(False)
    for ax in ejes[len(grupos):]:
        ax.set_visible(False)
    # Cada nombre prueba a la derecha, a la izquierda, arriba y abajo de su punto;
    # si en ninguna cabe sin montarse sobre otro, se omite.
    fig.canvas.draw()
    render = fig.canvas.get_renderer()
    posiciones = [((5, 3), "left"), ((-5, 3), "right"), ((0, 7), "center"), ((0, -11), "center")]
    for ax, textos in zip(ejes, textos_por_eje):
        borde = ax.get_window_extent(render)
        ocupadas = []
        for texto in textos:
            for desplazamiento, alineacion in posiciones:
                texto.set_position(desplazamiento)
                texto.set_horizontalalignment(alineacion)
                caja = texto.get_window_extent(render).expanded(1.04, 1.2)
                dentro_del_panel = borde.x0 <= caja.x0 and caja.x1 <= borde.x1
                if dentro_del_panel and not any(caja.overlaps(otra) for otra in ocupadas):
                    ocupadas.append(caja)
                    break
            else:
                texto.set_visible(False)
    return _cerrar(fig, "Dónde quedan los grupos de estaciones",
                   "Posición aproximada (coordenadas de la Actividad 2): Cuba al suroccidente, Dosquebradas al nororiente",
                   ruta, espacio_paneles=0.3)


# ------------------------------------------------------------------ 7 ---------
def dendrograma(arbol: np.ndarray, nombres_estaciones: list, etiquetas: np.ndarray, nombres_grupo: dict,
                k: int, ruta=None):
    """Dendrograma de Ward; las ramas de cada grupo llevan su color."""
    _estilo()
    n = len(nombres_estaciones)
    hojas = {i: {i} for i in range(n)}
    for i, fila in enumerate(arbol):
        hojas[n + i] = hojas[int(fila[0])] | hojas[int(fila[1])]

    def color_rama(nodo):
        grupos = {etiquetas[h] for h in hojas[nodo]}
        if len(grupos) == 1:
            return color_de(nombres_grupo[grupos.pop()], COLOR_TIPO_ESTACION)
        return TINTA_2

    fig, ax = plt.subplots(figsize=(9, 9.5))
    fig.subplots_adjust(bottom=0.07, left=0.24)
    dendrogram(arbol, labels=nombres_estaciones, orientation="right", link_color_func=color_rama,
               leaf_font_size=8, ax=ax)
    corte = (arbol[-k, 2] + arbol[-k + 1, 2]) / 2
    ax.axvline(corte, color=TINTA_2, lw=1.5, ls=(0, (6, 4)))
    ax.text(corte, ax.get_ylim()[1], f" corte: {k} grupos", va="top", fontsize=8.5, color=TINTA)
    ax.set_xlabel("Distancia de Ward (qué tan distintos son los grupos que se unen)")
    ax.grid(axis="y", visible=False)
    for etiqueta in ax.get_yticklabels():
        etiqueta.set_color(TINTA)
    presentes = sorted(set(etiquetas), key=lambda g: (list(COLOR_TIPO_ESTACION).index(nombres_grupo[g])
                                                      if nombres_grupo[g] in COLOR_TIPO_ESTACION else 99,
                                                      nombres_grupo[g]))
    manijas = [plt.Line2D([], [], color=color_de(nombres_grupo[g], COLOR_TIPO_ESTACION), lw=3) for g in presentes]
    ax.legend(manijas, [nombres_grupo[g] for g in presentes], loc="lower right", fontsize=9)
    return _cerrar(fig, "Agrupamiento jerárquico (Ward): el árbol de las estaciones",
                   "Cada unión junta los dos grupos más parecidos; el corte deja los grupos finales", ruta)
