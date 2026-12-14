# 1. Fuentes de datos

| Archivo | Origen | Filas | Contenido |
|---|---|---|---|
| `estaciones.csv` | Actividad 2 (base de conocimiento) | 39 | Estación, municipio, tipo, sistemas, líneas y coordenadas aproximadas |
| `validaciones_hora.csv` | **Muestra simulada** calibrada | 65.520 | Validaciones por fecha, hora (5 a 22), estación y sistema |
| `calendario.csv` | Calendario real | 91 | Día de la semana, festivo y tipo de día (1 sep. a 30 nov. 2025) |
| `escenarios_simulados.csv` | **Simulado** | 4 | Días atípicos inyectados para probar la detección de anomalías |
| `fuentes_reales/demanda_mensual_2025.csv` | Megabús S.A. | 22 | Pasajeros por mes 2025 (ene.-nov.), Megabús y Megacable |
| `fuentes_reales/dane_etup_megabus.csv` | DANE, ETUP | 4 | Pasajeros (miles) y vehículos en servicio por trimestre |
| `fuentes_reales/estudio_validaciones_2015.csv` | Jiménez y Soto (2016) | 12 | Indicadores de un estudio con tarjetas inteligentes |

La muestra se regenera con `python generar_datos.py` desde `2_Codigo_fuente_Python` (misma semilla = mismos
datos). La descripción completa, el diccionario de datos y la calibración están en
`3_Descripcion_de_los_datos.pdf`.
