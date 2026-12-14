"""
Flujo completo del análisis no supervisado del Megabús.

1. Días: matriz día x hora -> estandarizar -> DBSCAN -> tipos de día y días atípicos.
2. Estaciones (sin los días atípicos): 6 rasgos -> estandarizar -> codo y silueta ->
   K-Means -> nombres de grupos -> jerárquico (Ward) para comparar.
3. Resultados: tablas CSV, resumen en texto y gráficos en la carpeta resultados/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from . import modelos, preparacion as prep
from .rutas import CARPETA_RESULTADOS

MIN_MUESTRAS_DBSCAN = 5
NOMBRES_FIGURAS = ["01_perfil_sistema.png", "02_k_distancia.png", "03_dias_dbscan.png",
                   "04_codo_silueta.png", "05_perfiles_grupos.png", "06_mapa_grupos.png",
                   "07_dendrograma.png"]


def analizar_dias(validaciones: pd.DataFrame, calendario: pd.DataFrame,
                  min_muestras: int = MIN_MUESTRAS_DBSCAN, factor_eps: float = 1.0) -> dict:
    """Tipos de día y días atípicos con DBSCAN."""
    matriz = prep.matriz_dias(validaciones)
    X, _ = prep.estandarizar(matriz)
    eps, _ = modelos.elegir_eps(X, min_muestras)
    eps *= factor_eps
    distancias = modelos.distancias_k(X, min_muestras, ordenar=False)
    etiquetas = modelos.agrupar_dbscan(X, eps, min_muestras)
    nombres = modelos.nombrar_grupos_dias(matriz, etiquetas)

    cal = calendario.set_index("fecha")
    tabla = pd.DataFrame(index=matriz.index)
    tabla["dia_semana"] = cal.loc[matriz.index, "dia_semana"].to_numpy()
    tabla["tipo_dia_calendario"] = cal.loc[matriz.index, "tipo_dia"].to_numpy()
    tabla["festivo"] = cal.loc[matriz.index, "nombre_festivo"].fillna("").to_numpy()
    tabla["validaciones"] = np.round(10 ** matriz["log_total"]).astype(int).to_numpy()
    tabla["grupo_dbscan"] = etiquetas
    tabla["nombre_grupo"] = [nombres[e] for e in etiquetas]
    tabla["es_atipico"] = etiquetas == -1

    pca = PCA(n_components=2, random_state=0)
    coordenadas = pca.fit_transform(X)
    return {
        "matriz": matriz, "X": X, "eps": eps, "min_muestras": min_muestras, "distancias_k": distancias,
        "etiquetas": etiquetas, "nombres": nombres, "tabla": tabla,
        "atipicos": modelos.describir_anomalias(matriz, etiquetas, calendario),
        "cruce_calendario": pd.crosstab(tabla["nombre_grupo"], tabla["tipo_dia_calendario"]),
        "coordenadas": coordenadas, "varianza_pca": pca.explained_variance_ratio_,
    }


def analizar_estaciones(validaciones: pd.DataFrame, estaciones: pd.DataFrame, excluir_fechas=(),
                        k: int | None = None, k_max: int = 8) -> dict:
    """Grupos de estaciones con K-Means, confirmados con agrupamiento jerárquico."""
    rasgos = prep.caracteristicas_estaciones(validaciones, excluir_fechas)
    X, _ = prep.estandarizar(rasgos, prep.RASGOS_ESTACION)
    tabla_k = modelos.evaluar_k(X, 2, k_max)
    k_elegido = int(k) if k is not None else modelos.mejor_k(tabla_k)

    etiquetas_km, modelo = modelos.agrupar_kmeans(X, k_elegido)
    nombres = modelos.nombrar_grupos_estaciones(rasgos, etiquetas_km)
    numero = modelos.ordenar_grupos(nombres)
    etiquetas_ward, arbol = modelos.agrupar_jerarquico(X, k_elegido)
    etiquetas_ward = modelos.alinear_etiquetas(etiquetas_km, etiquetas_ward)

    info = estaciones.set_index("estacion_id").loc[rasgos.index]
    tabla = pd.DataFrame(index=rasgos.index)
    tabla["nombre"] = info["nombre"]
    tabla["municipio"] = info["municipio"]
    tabla["grupo"] = [numero[e] for e in etiquetas_km]
    tabla["tipo_estacion_encontrado"] = [nombres[e] for e in etiquetas_km]
    tabla["grupo_jerarquico"] = [numero.get(e, e + 1) for e in etiquetas_ward]
    tabla = tabla.join(rasgos)
    tabla = tabla.sort_values(["grupo", "volumen_dia_habil"], ascending=[True, False])

    resumen_grupos = (tabla.groupby(["grupo", "tipo_estacion_encontrado"])
                      .agg(estaciones=("nombre", "count"), pct_manana=("pct_manana", "mean"),
                           pct_valle=("pct_valle", "mean"), pct_tarde=("pct_tarde", "mean"),
                           ratio_sabado=("ratio_sabado", "mean"), ratio_domingo=("ratio_domingo", "mean"),
                           volumen_dia_habil=("volumen_dia_habil", "mean"),
                           integrantes=("nombre", lambda s: ", ".join(s)))
                      .reset_index())
    cambian = tabla[tabla["grupo"] != tabla["grupo_jerarquico"]]
    return {
        "rasgos": rasgos, "X": X, "tabla_k": tabla_k, "k": k_elegido, "modelo": modelo,
        "etiquetas_kmeans": etiquetas_km, "etiquetas_jerarquico": etiquetas_ward, "arbol": arbol,
        "nombres": nombres, "tabla": tabla, "resumen_grupos": resumen_grupos,
        "silueta": float(silhouette_score(X, etiquetas_km)),
        "ari_kmeans_jerarquico": modelos.coincidencia(etiquetas_km, etiquetas_ward),
        "cambian_de_grupo": cambian[["nombre", "grupo", "grupo_jerarquico"]],
        "perfiles": prep.perfiles_horarios(validaciones, excluir_fechas),
    }


def texto_resumen(datos: dict, dias: dict, est: dict) -> str:
    """Resumen legible de todo el análisis (se imprime y se guarda en resultados/resumen.txt)."""
    v = datos["validaciones"]
    n = lambda x, d=0: f"{x:,.{d}f}".replace(",", "§").replace(".", ",").replace("§", ".")
    lineas = [
        "=" * 72,
        "ANÁLISIS NO SUPERVISADO DEL MEGABÚS (Pereira - Dosquebradas)",
        "=" * 72,
        "",
        "1. DATOS",
        f"   {n(len(v))} registros | {v['fecha'].nunique()} días ({v['fecha'].min()} a {v['fecha'].max()}) | "
        f"{v['estacion_id'].nunique()} estaciones | {n(v['validaciones'].sum())} validaciones",
        "",
        "2. TIPOS DE DÍA CON DBSCAN",
        f"   eps = {n(dias['eps'], 2)} (codo de la curva de k-distancias), min_samples = {dias['min_muestras']}",
    ]
    cruce = dias["cruce_calendario"].reindex(columns=["laboral", "sabado", "domingo_festivo"], fill_value=0)
    lineas.append(f"   {'Grupo encontrado':<20}{'Días':>6}{'Hábiles':>9}{'Sábados':>9}{'Dom/fest':>10}")
    for nombre in ["Día hábil", "Sábado", "Domingo o festivo", "Atípico"]:
        if nombre in cruce.index:
            fila = cruce.loc[nombre]
            lineas.append(f"   {nombre:<20}{int(fila.sum()):>6}{int(fila['laboral']):>9}"
                          f"{int(fila['sabado']):>9}{int(fila['domingo_festivo']):>10}")
    lineas.append("   Días atípicos (anomalías):")
    for _, a in dias["atipicos"].iterrows():
        signo = "+" if a["variacion_total_pct"] >= 0 else ""
        lineas.append(f"     {a['fecha']} {a['dia_semana']:<10} {n(a['validaciones']):>8} validaciones "
                      f"({signo}{n(a['variacion_total_pct'], 1)} % vs. su tipo de día); "
                      f"hora más distinta: {a['hora_mas_distinta']} h "
                      f"({'+' if a['cambio_en_esa_hora_pp'] >= 0 else ''}{n(a['cambio_en_esa_hora_pp'], 1)} puntos)")
    lineas += ["", "3. GRUPOS DE ESTACIONES CON K-MEANS",
               f"   Rasgos: {', '.join(prep.RASGOS_ESTACION)} (estandarizados; sin días atípicos)",
               f"   {'k':>3}{'Inercia':>10}{'Silueta':>10}"]
    for _, fila in est["tabla_k"].iterrows():
        marca = "  <- k elegido" if int(fila["k"]) == est["k"] else ""
        lineas.append(f"   {int(fila['k']):>3}{n(fila['inercia'], 1):>10}{n(fila['silueta'], 3):>10}{marca}")
    lineas.append(f"   Silueta del modelo final: {n(est['silueta'], 3)}")
    for _, g in est["resumen_grupos"].iterrows():
        lineas.append(f"   Grupo {g['grupo']} · {g['tipo_estacion_encontrado']} ({g['estaciones']} estaciones): "
                      f"mañana {n(g['pct_manana'] * 100)} %, tarde {n(g['pct_tarde'] * 100)} %, "
                      f"día hábil promedio {n(g['volumen_dia_habil'])} validaciones")
        lineas.append(f"      {g['integrantes']}")
    lineas += ["", "4. COMPARACIÓN CON AGRUPAMIENTO JERÁRQUICO (WARD)",
               f"   Coincidencia K-Means vs. Ward (ARI): {n(est['ari_kmeans_jerarquico'], 3)} (1 = idénticos)"]
    if len(est["cambian_de_grupo"]):
        cambios = "; ".join(f"{f['nombre']} (K-Means {f['grupo']} -> Ward {f['grupo_jerarquico']})"
                            for _, f in est["cambian_de_grupo"].iterrows())
        lineas.append(f"   Estaciones que cambian de grupo: {cambios}")
    else:
        lineas.append("   Los dos métodos forman exactamente los mismos grupos.")
    return "\n".join(lineas)


def ejecutar_todo(carpeta_datos=None, carpeta_salida=None, k=None, graficos=True,
                  min_muestras=MIN_MUESTRAS_DBSCAN, mostrar=True) -> dict:
    """Corre el análisis completo y guarda tablas, resumen y gráficos."""
    datos = prep.cargar_datos(carpeta_datos)
    dias = analizar_dias(datos["validaciones"], datos["calendario"], min_muestras)
    atipicos = list(dias["tabla"].index[dias["tabla"]["es_atipico"]])
    est = analizar_estaciones(datos["validaciones"], datos["estaciones"], atipicos, k=k)

    salida = Path(carpeta_salida) if carpeta_salida else CARPETA_RESULTADOS
    salida.mkdir(parents=True, exist_ok=True)
    est["tabla"].round(4).to_csv(salida / "estaciones_grupos.csv", encoding="utf-8")
    dias["tabla"].to_csv(salida / "dias_grupos.csv", encoding="utf-8")
    dias["atipicos"].to_csv(salida / "dias_atipicos.csv", index=False, encoding="utf-8")
    est["tabla_k"].round(4).to_csv(salida / "seleccion_k.csv", index=False, encoding="utf-8")
    resumen = texto_resumen(datos, dias, est)
    (salida / "resumen.txt").write_text(resumen + "\n", encoding="utf-8")

    figuras = {}
    if graficos:
        figuras = crear_graficos(datos, dias, est, salida)
    if mostrar:
        print(resumen)
        print(f"\nResultados guardados en la carpeta: {salida.name}/")
    return {"datos": datos, "dias": dias, "estaciones": est, "resumen": resumen, "figuras": figuras}


def crear_graficos(datos: dict, dias: dict, est: dict, salida: Path, cerrar: bool = True) -> dict:
    """Genera los 7 gráficos en la carpeta de salida."""
    import matplotlib.pyplot as plt
    from . import graficos as g

    atipicos = list(dias["tabla"].index[dias["tabla"]["es_atipico"]])
    nombres_estacion = est["tabla"]["tipo_estacion_encontrado"]
    rutas = [salida / nombre for nombre in NOMBRES_FIGURAS]
    etiquetas_orden = pd.Series(est["etiquetas_jerarquico"], index=est["rasgos"].index)
    nombres_grupo_ward = {e: est["nombres"].get(e, f"Grupo {e + 1}") for e in set(est["etiquetas_jerarquico"])}
    figs = [
        g.perfil_sistema(prep.perfil_sistema(datos["validaciones"], atipicos), rutas[0]),
        g.k_distancia(dias["distancias_k"], dias["eps"], dias["min_muestras"], dias["etiquetas"], rutas[1]),
        g.dias_dbscan(dias["coordenadas"], dias["tabla"], dias["varianza_pca"], rutas[2]),
        g.codo_silueta(est["tabla_k"], est["k"], rutas[3]),
        g.perfiles_grupos(est["perfiles"].loc[nombres_estacion.index], nombres_estacion, rutas[4]),
        g.mapa_grupos(datos["estaciones"], nombres_estacion, est["tabla"]["volumen_dia_habil"], rutas[5]),
        g.dendrograma(est["arbol"], list(est["tabla"].loc[est["rasgos"].index, "nombre"]),
                      etiquetas_orden.to_numpy(), nombres_grupo_ward, est["k"], rutas[6]),
    ]
    if cerrar:
        for fig in figs:
            plt.close(fig)
    return dict(zip(NOMBRES_FIGURAS, rutas))
