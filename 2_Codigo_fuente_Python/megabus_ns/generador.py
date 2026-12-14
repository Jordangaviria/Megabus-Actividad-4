"""
Generador de la muestra de datos del Megabús (Pereira - Dosquebradas).

Las validaciones de la tarjeta por estación y por hora NO se publican como datos
abiertos. Por eso este módulo construye una MUESTRA SIMULADA, reproducible con una
semilla y calibrada con cifras reales:

* Totales mensuales reales de septiembre a noviembre de 2025 (Megabús S.A., informe
  de rendición de cuentas 2025): la suma simulada de cada mes coincide con la
  cifra publicada, para Megabús y para Megacable por separado.
* Estructura de la semana y peso de las estaciones grandes (Jiménez y Soto, 2016,
  estudio con tarjetas inteligentes del Megabús): un sábado mueve cerca del 82 %
  de un día hábil y un domingo cerca del 60 %; el Intercambiador Cuba concentra
  el 26,5 % de las validaciones, Dosquebradas el 14,5 % y El Viajero el 7,8 %.
* Horas pico descritas en ese mismo estudio: en días hábiles, pico de 6 a 8 h y
  el pico más alto entre 17:30 y 19:30 h; los sábados la tarde (13 a 19 h) pesa
  tanto como la mañana; los domingos el pico va de 13:30 a 15:30 h.
* Festivos reales de Colombia en el periodo (Ley 51 de 1983).

Los perfiles horarios de cada tipo de estación y los cuatro escenarios atípicos
son SUPUESTOS del modelo. Están documentados en 3_Descripcion_de_los_datos.pdf.
El algoritmo de agrupamiento nunca ve el perfil asignado a cada estación: ese dato
solo se usa para simular y, al final, para validar los resultados.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from .rutas import CARPETA_DATOS

SEMILLA = 2025
FECHA_INICIO = dt.date(2025, 9, 1)
FECHA_FIN = dt.date(2025, 11, 30)
HORAS = list(range(5, 23))  # cada fila agrupa las validaciones de esa hora (5:00 ... 22:59)

DIAS_SEMANA = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]

# Festivos de Colombia dentro del periodo (Ley 51 de 1983, "Ley Emiliani").
FESTIVOS = {
    dt.date(2025, 10, 13): "Día de la Raza",
    dt.date(2025, 11, 3): "Día de Todos los Santos",
    dt.date(2025, 11, 17): "Independencia de Cartagena",
}

# --- Cifras reales usadas para calibrar (ver 1_Fuentes_de_datos/fuentes_reales/) --
# Jiménez Narváez y Soto Mejía (2016): participación en las validaciones de un día hábil.
PARTICIPACION_REAL = {"cuba": 0.2653, "dosquebradas": 0.1454, "el_viajero": 0.0783}
# Mismo estudio: sábado = 77.344 / 94.731 de un día hábil; domingo = 56.566 / 94.731.
RAZON_SABADO_REAL = 77_344 / 94_731
RAZON_DOMINGO_REAL = (0.0931 * 607_582) / 94_731

# --- Supuestos del modelo -------------------------------------------------------
# Perfil de uso de cada estación. NO es una columna de los datos: el algoritmo no lo ve.
PERFIL_SIMULADO = {
    # Intercambiadores: reciben las rutas alimentadoras de los barrios
    "cuba": "intercambio", "dosquebradas": "intercambio",
    # Barrios residenciales: la gente sale por la mañana
    "el_viajero": "residencial", "aeropuerto": "residencial", "batallon": "residencial",
    "maraya": "residencial", "el_jardin": "residencial", "ucumari": "residencial",
    "la_popa": "residencial", "santa_monica": "residencial", "milan": "residencial",
    "fundadores": "residencial", "turin": "residencial",
    "tokio": "residencial", "villa_santana": "residencial",
    # Centro: la gente llega por la mañana y se sube a volver por la tarde
    "villavicencio": "centro", "ormaza": "centro", "mercados": "centro", "el_lago": "centro",
    "otun": "centro", "victoria": "centro", "del_cafe": "centro", "la_libertad": "centro",
    "viaducto": "centro", "central": "centro", "claret": "centro", "canarte": "centro",
    "parque_olaya": "centro",
    # Corredores con comercio, oficinas y estudio: mañana, mediodía y tarde
    "consota": "mixto", "el_cafetero": "mixto", "centenario": "mixto", "ferrocarril": "mixto",
    "egoya": "mixto", "coliseo": "mixto", "las_flores": "mixto", "banderas": "mixto",
    "palacio_justicia": "mixto", "la_ruana": "mixto", "cam": "mixto",
}

# Curva horaria = base + pico de la mañana + mediodía + pico de la tarde (campanas de Gauss).
# Valores: (base, mañana, mediodía, tarde). Centros y anchos en horas.
PARAMETROS_CURVA = {
    "laboral": {
        "residencial": (0.55, 5.0, 1.2, 1.7),
        "intercambio": (0.70, 4.2, 1.5, 3.0),
        "centro":      (0.45, 0.5, 2.2, 6.9),
        "mixto":       (0.75, 2.6, 2.7, 3.4),
    },
    "sabado": {
        "residencial": (0.60, 3.2, 2.2, 1.5),
        "intercambio": (0.70, 3.2, 2.4, 2.0),
        "centro":      (0.45, 0.5, 3.4, 3.8),
        "mixto":       (0.60, 1.4, 2.2, 1.8),
    },
    "domingo_festivo": {
        "residencial": (0.50, 0.9, 2.4, 1.1),
        "intercambio": (0.60, 1.0, 2.6, 1.3),
        "centro":      (0.40, 0.2, 2.6, 1.8),
        "mixto":       (0.50, 0.6, 1.8, 1.0),
    },
}
CENTROS_CURVA = {"laboral": (6.6, 12.5, 17.9), "sabado": (7.2, 13.5, 17.0),
                 "domingo_festivo": (8.0, 14.4, 17.5)}
ANCHOS_CURVA = {"laboral": (1.0, 1.6, 1.2), "sabado": (1.3, 2.0, 1.6),
                "domingo_festivo": (1.4, 1.8, 1.6)}
HORARIO = {"laboral": (5, 22), "sabado": (5, 22), "domingo_festivo": (6, 21)}

# Cuánto se mueve un sábado o un domingo frente a un día hábil, según el perfil.
FACTOR_TIPO_DIA = {
    "residencial": {"laboral": 1.0, "sabado": 0.80, "domingo_festivo": 0.62},
    "intercambio": {"laboral": 1.0, "sabado": 0.84, "domingo_festivo": 0.66},
    "centro":      {"laboral": 1.0, "sabado": 0.92, "domingo_festivo": 0.60},
    "mixto":       {"laboral": 1.0, "sabado": 0.66, "domingo_festivo": 0.44},
    "cable":       {"laboral": 1.0, "sabado": 0.88, "domingo_festivo": 0.75},
}
FACTOR_DIA_SEMANA = [0.97, 1.00, 1.01, 1.01, 1.03, 1.0, 1.0]  # lunes ... domingo
PESO_POR_PERFIL = {"residencial": 1.0, "centro": 1.25, "mixto": 0.85}
# Estaciones de transición: mezclan su perfil principal con otro (perfil secundario, peso).
MEZCLA_PERFIL = {"turin": ("mixto", 0.40), "villavicencio": ("mixto", 0.35),
                 "consota": ("residencial", 0.40), "la_popa": ("mixto", 0.30)}
# Reparto del Megacable entre sus tres puntos de validación.
PARTICIPACION_CABLE = {"villa_santana": 0.42, "tokio": 0.23, "parque_olaya": 0.35}

ESTACIONES_DOSQUEBRADAS = ["la_popa", "santa_monica", "milan", "fundadores", "cam", "dosquebradas"]

# Escenarios atípicos inyectados a propósito para probar la detección de anomalías.
# Son simulados: no describen hechos reales ocurridos en esas fechas.
ESCENARIOS = [
    {"fecha": dt.date(2025, 9, 24), "escenario": "dia_sin_carro",
     "titulo": "Día sin carro y sin moto",
     "descripcion": "Todo el sistema sube cerca de 30 % y crecen los viajes en horas valle."},
    {"fecha": dt.date(2025, 10, 22), "escenario": "bloqueo_viaducto",
     "titulo": "Bloqueo del viaducto",
     "descripcion": "De 9:00 a 15:59 las estaciones de Dosquebradas casi no validan "
                    "y el resto del sistema baja 30 %."},
    {"fecha": dt.date(2025, 11, 8), "escenario": "evento_nocturno",
     "titulo": "Evento masivo nocturno",
     "descripcion": "Sábado con salida masiva de un evento: muchas validaciones a las 21 "
                    "y 22 h en Turín, Egoyá y Coliseo."},
    {"fecha": dt.date(2025, 11, 26), "escenario": "falla_validadores",
     "titulo": "Falla en los validadores",
     "descripcion": "De 5:00 a 10:59 los validadores registran solo 30 % de los viajes "
                    "(se pierden datos, no pasajeros)."},
]


# ------------------------------------------------------------------------------
def tipo_de_dia(fecha: dt.date) -> str:
    """laboral, sabado o domingo_festivo, según el calendario real."""
    if fecha in FESTIVOS or fecha.weekday() == 6:
        return "domingo_festivo"
    return "sabado" if fecha.weekday() == 5 else "laboral"


def construir_calendario() -> pd.DataFrame:
    """Un registro por día del periodo con su tipo de día y festivo (datos reales)."""
    filas = []
    fecha = FECHA_INICIO
    while fecha <= FECHA_FIN:
        filas.append({
            "fecha": fecha.isoformat(),
            "anio": fecha.year,
            "mes": fecha.month,
            "dia_semana": DIAS_SEMANA[fecha.weekday()],
            "num_dia_semana": fecha.weekday(),
            "festivo": int(fecha in FESTIVOS),
            "nombre_festivo": FESTIVOS.get(fecha, ""),
            "tipo_dia": tipo_de_dia(fecha),
        })
        fecha += dt.timedelta(days=1)
    return pd.DataFrame(filas)


def _campana(h: np.ndarray, centro: float, ancho: float) -> np.ndarray:
    return np.exp(-((h - centro) ** 2) / (2 * ancho ** 2))


def curva_horaria(parametros, tipo_dia: str) -> np.ndarray:
    """Participación de cada hora (5 a 22) en las validaciones del día; suma 1."""
    h = np.array(HORAS, dtype=float)
    base, manana, mediodia, tarde = parametros
    c_m, c_md, c_t = CENTROS_CURVA[tipo_dia]
    a_m, a_md, a_t = ANCHOS_CURVA[tipo_dia]
    # La oferta de buses baja al amanecer y en la noche.
    servicio = np.interp(h, [5, 6, 19, 20, 21, 22], [0.7, 1.0, 1.0, 0.6, 0.4, 0.2])
    y = (base * servicio + manana * _campana(h, c_m, a_m)
         + mediodia * _campana(h, c_md, a_md) + tarde * _campana(h, c_t, a_t))
    abre, cierra = HORARIO[tipo_dia]
    y = np.where((h >= abre) & (h <= cierra), y, 0.0)
    return y / y.sum()


def _puntos_de_validacion(estaciones: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """40 puntos: 37 estaciones de bus + 3 de Megacable (Parque Olaya tiene los dos sistemas)."""
    filas = []
    for _, est in estaciones.iterrows():
        sistemas = est["sistemas"].split("|")
        for sistema in sistemas:
            if sistema == "Megacable":
                perfil = "centro" if est["estacion_id"] == "parque_olaya" else "residencial"
                filas.append({"estacion_id": est["estacion_id"], "sistema": sistema,
                              "perfil": perfil, "grupo_dia": "cable",
                              "peso": PARTICIPACION_CABLE[est["estacion_id"]]})
            else:
                perfil = PERFIL_SIMULADO[est["estacion_id"]]
                filas.append({"estacion_id": est["estacion_id"], "sistema": sistema,
                              "perfil": perfil, "grupo_dia": perfil, "peso": np.nan})
    puntos = pd.DataFrame(filas)

    # Peso de cada estación de bus en un día hábil: las tres grandes con su cifra real;
    # el resto se reparte el 51,1 % según su perfil, con variación propia de cada estación.
    bus = puntos["sistema"] == "Megabús"
    grandes = puntos["estacion_id"].isin(list(PARTICIPACION_REAL))
    for eid, part in PARTICIPACION_REAL.items():
        puntos.loc[bus & (puntos["estacion_id"] == eid), "peso"] = part
    resto = bus & ~grandes
    crudo = (puntos.loc[resto, "perfil"].map(PESO_POR_PERFIL).to_numpy()
             * rng.lognormal(0.0, 0.22, resto.sum()))
    puntos.loc[resto, "peso"] = crudo / crudo.sum() * (1 - sum(PARTICIPACION_REAL.values()))
    return puntos.reset_index(drop=True)


def _aplicar_escenario(nombre: str, esperado_dia: np.ndarray, puntos: pd.DataFrame) -> np.ndarray:
    """Modifica la matriz hora x punto de un día según el escenario."""
    e = esperado_dia.copy()
    h = np.array(HORAS)
    if nombre == "dia_sin_carro":
        e *= 1.30
        e[(h >= 9) & (h <= 15), :] *= 1.25
    elif nombre == "bloqueo_viaducto":
        horas = (h >= 9) & (h <= 15)
        dosq = puntos["estacion_id"].isin(ESTACIONES_DOSQUEBRADAS).to_numpy()
        e[np.ix_(horas, dosq)] *= 0.10
        e[np.ix_(horas, ~dosq)] *= 0.70
        e[np.ix_((h >= 16) & (h <= 17), dosq)] *= 0.60
    elif nombre == "evento_nocturno":
        sitio = puntos["estacion_id"].isin(["turin", "egoya", "coliseo"]).to_numpy()
        total_sitio = e[:, sitio].sum(axis=0)
        e[h == 21, sitio] += 0.35 * total_sitio
        e[h == 22, sitio] += 0.70 * total_sitio
    elif nombre == "falla_validadores":
        e[(h >= 5) & (h <= 10), :] *= 0.30
    return e


def _factor_dia(punto: pd.Series, tipo_dia: str) -> float:
    """Volumen del tipo de día frente a un día hábil, con la mezcla de perfiles si aplica."""
    factor = FACTOR_TIPO_DIA[punto["grupo_dia"]][tipo_dia]
    mezcla = MEZCLA_PERFIL.get(punto["estacion_id"]) if punto["sistema"] == "Megabús" else None
    if mezcla:
        factor = (1 - mezcla[1]) * factor + mezcla[1] * FACTOR_TIPO_DIA[mezcla[0]][tipo_dia]
    return factor


def cargar_totales_reales(carpeta_datos: Path) -> pd.DataFrame:
    """Totales mensuales reales publicados por Megabús S.A. (2025)."""
    reales = pd.read_csv(carpeta_datos / "fuentes_reales" / "demanda_mensual_2025.csv")
    return reales[["anio", "mes", "sistema", "pasajeros"]]


def generar(carpeta_datos: str | Path | None = None, semilla: int = SEMILLA) -> dict[str, pd.DataFrame]:
    """Construye la muestra completa. Con la misma semilla siempre da los mismos datos."""
    carpeta_datos = Path(carpeta_datos) if carpeta_datos else CARPETA_DATOS
    rng = np.random.default_rng(semilla)
    estaciones = pd.read_csv(carpeta_datos / "estaciones.csv")
    reales = cargar_totales_reales(carpeta_datos)
    calendario = construir_calendario()
    puntos = _puntos_de_validacion(estaciones, rng)

    n_dias, n_horas, n_puntos = len(calendario), len(HORAS), len(puntos)

    # Curva propia de cada punto: la del perfil con una variación pequeña y fija.
    curvas = {}
    for tipo_dia in PARAMETROS_CURVA:
        matriz = np.zeros((n_horas, n_puntos))
        for j, punto in puntos.iterrows():
            semilla_punto = np.random.default_rng([semilla, j])  # igual para los tres tipos de día
            variacion = semilla_punto.lognormal(0.0, 0.18, 4)
            curva = curva_horaria(np.array(PARAMETROS_CURVA[tipo_dia][punto["perfil"]]) * variacion, tipo_dia)
            mezcla = MEZCLA_PERFIL.get(punto["estacion_id"]) if punto["sistema"] == "Megabús" else None
            if mezcla:
                otra = curva_horaria(np.array(PARAMETROS_CURVA[tipo_dia][mezcla[0]]) * variacion, tipo_dia)
                curva = (1 - mezcla[1]) * curva + mezcla[1] * otra
            matriz[:, j] = curva
        curvas[tipo_dia] = matriz

    esperado = np.zeros((n_dias, n_horas, n_puntos))
    ruido_sistema = rng.normal(1.0, 0.02, n_dias)
    ruido_estacion = rng.lognormal(0.0, 0.05, (n_dias, n_puntos))
    ruido_hora = rng.lognormal(0.0, 0.08, (n_dias, n_horas, n_puntos))
    escenarios = {e["fecha"].isoformat(): e["escenario"] for e in ESCENARIOS}

    for d, dia in calendario.iterrows():
        tipo = dia["tipo_dia"]
        factor = np.array([_factor_dia(p, tipo) for _, p in puntos.iterrows()])
        nivel = (puntos["peso"].to_numpy() * factor
                 * FACTOR_DIA_SEMANA[dia["num_dia_semana"]] * ruido_sistema[d] * ruido_estacion[d])
        esperado[d] = curvas[tipo] * nivel * ruido_hora[d]
        if dia["fecha"] in escenarios:
            esperado[d] = _aplicar_escenario(escenarios[dia["fecha"]], esperado[d], puntos)

    # Calibración: cada mes y cada sistema suman exactamente la cifra real publicada.
    meses = calendario["mes"].to_numpy()
    for (anio, mes, sistema), real in reales.set_index(["anio", "mes", "sistema"])["pasajeros"].items():
        dias_mes = (calendario["anio"].to_numpy() == anio) & (meses == mes)
        if not dias_mes.any():
            continue
        cols = (puntos["sistema"] == sistema).to_numpy()
        bloque = esperado[np.ix_(dias_mes, np.arange(n_horas), cols)]
        esperado[np.ix_(dias_mes, np.arange(n_horas), cols)] = bloque * (real / bloque.sum())

    conteos = rng.poisson(esperado)

    validaciones = pd.DataFrame({
        "fecha": np.repeat(calendario["fecha"].to_numpy(), n_horas * n_puntos),
        "hora": np.tile(np.repeat(HORAS, n_puntos), n_dias),
        "estacion_id": np.tile(puntos["estacion_id"].to_numpy(), n_dias * n_horas),
        "sistema": np.tile(puntos["sistema"].to_numpy(), n_dias * n_horas),
        "validaciones": conteos.reshape(-1).astype(int),
    })
    tabla_escenarios = pd.DataFrame([
        {"fecha": e["fecha"].isoformat(), "escenario": e["escenario"], "titulo": e["titulo"],
         "descripcion": e["descripcion"], "nota": "Escenario simulado para probar la detección de anomalías"}
        for e in ESCENARIOS
    ])
    return {"calendario": calendario, "validaciones": validaciones, "escenarios": tabla_escenarios}


def guardar(datos: dict[str, pd.DataFrame], carpeta_datos: str | Path | None = None) -> list[Path]:
    """Escribe los CSV de la muestra en la carpeta de datos."""
    carpeta_datos = Path(carpeta_datos) if carpeta_datos else CARPETA_DATOS
    carpeta_datos.mkdir(parents=True, exist_ok=True)
    rutas = []
    for nombre, archivo in [("calendario", "calendario.csv"),
                            ("validaciones", "validaciones_hora.csv"),
                            ("escenarios", "escenarios_simulados.csv")]:
        ruta = carpeta_datos / archivo
        datos[nombre].to_csv(ruta, index=False, encoding="utf-8")
        rutas.append(ruta)
    return rutas


def verificar_calibracion(validaciones: pd.DataFrame, carpeta_datos: str | Path | None = None) -> pd.DataFrame:
    """Compara los totales mensuales simulados con los reales publicados."""
    reales = cargar_totales_reales(Path(carpeta_datos) if carpeta_datos else CARPETA_DATOS)
    fechas = pd.to_datetime(validaciones["fecha"])
    simulado = (validaciones.assign(anio=fechas.dt.year, mes=fechas.dt.month)
                .groupby(["anio", "mes", "sistema"], as_index=False)["validaciones"].sum())
    tabla = simulado.merge(reales, on=["anio", "mes", "sistema"], how="left")
    tabla = tabla.rename(columns={"validaciones": "simulado", "pasajeros": "real"})
    tabla["diferencia_pct"] = (tabla["simulado"] / tabla["real"] - 1) * 100
    return tabla
