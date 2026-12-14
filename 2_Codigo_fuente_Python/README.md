# 2. Código fuente en Python

| Archivo | Qué hace |
|---|---|
| `Actividad4_paso_a_paso_Colab.ipynb` | Notebook con cada comando y su resultado (se abre en Colab) |
| `main.py` | Programa principal: corre todo el análisis y guarda los resultados |
| `generar_datos.py` | Vuelve a generar la muestra de datos en `1_Fuentes_de_datos` |
| `megabus_ns/generador.py` | Construye la muestra calibrada con cifras reales |
| `megabus_ns/preparacion.py` | Carga los datos y calcula los rasgos de días y estaciones |
| `megabus_ns/modelos.py` | K-Means, jerárquico (Ward), DBSCAN, elección de k y de eps |
| `megabus_ns/analisis.py` | Flujo completo y resumen de resultados |
| `megabus_ns/graficos.py` | Los 7 gráficos |
| `tests/` | 34 pruebas automáticas (`python -m unittest -v`) |
| `resultados/` | Gráficos, tablas CSV y `resumen.txt` de la última ejecución |

```bash
pip install -r requirements.txt
python main.py
python -m unittest -v
```
