# Megabús IA · Aprendizaje no supervisado (Actividad 4)

**Curso:** Inteligencia Artificial · Corporación Universitaria Iberoamericana
**Autor:** Jordan Rafael Mosquera Gaviria (trabajo individual)

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jordangaviria/Megabus-Actividad-4/blob/main/2_Codigo_fuente_Python/Actividad4_paso_a_paso_Colab.ipynb)

Continuación del proyecto del Megabús de Pereira–Dosquebradas de las actividades anteriores. Con aprendizaje
**no supervisado** (sin etiquetas) se responden dos preguntas sobre las validaciones de pasajeros:

1. **¿Qué tipos de estación hay?** K-Means y agrupamiento jerárquico (Ward) sobre 6 rasgos de cada estación.
2. **¿Qué tipos de día hay y qué días son atípicos?** DBSCAN sobre el perfil horario de cada día.

## Entregables

| # | Elemento | Dónde está |
|---|---|---|
| 1 | Archivos de fuentes de datos | [`1_Fuentes_de_datos/`](1_Fuentes_de_datos) |
| 2 | Código fuente en Python | [`2_Codigo_fuente_Python/`](2_Codigo_fuente_Python) |
| 3 | Documento con la descripción de los datos | [`3_Descripcion_de_los_datos.pdf`](3_Descripcion_de_los_datos.pdf) |
| 4 | Documento con las pruebas del componente | [`4_Documento_de_pruebas.pdf`](4_Documento_de_pruebas.pdf) |
| 5 | Video explicativo (máximo 5 minutos) | [Carpeta de Google Drive](https://drive.google.com/drive/folders/1D4b1WeaS92A3B7tyEwzUkueo4qx3Y_Qv?usp=sharing): `5_Video_explicativo.mp4` |

El video está en Drive porque GitHub no recibe archivos de más de 25 MB desde la web.

## Cómo ejecutarlo

**Sin instalar nada:** botón **Abrir en Colab** de arriba → **Entorno de ejecución → Ejecutar todo**. El notebook
descarga este repositorio y muestra cada comando con su resultado.

**En un computador con Python 3.9 o superior:**

```bash
cd 2_Codigo_fuente_Python
pip install -r requirements.txt
python main.py                 # análisis completo: resumen en pantalla y archivos en resultados/
python main.py --k 3           # fuerza otro número de grupos de estaciones
python -m unittest -v          # 34 pruebas automáticas
python generar_datos.py        # vuelve a generar la muestra (misma semilla = mismos datos)
```

## Resultados principales

* **Días (DBSCAN, eps = 1,32, min_samples = 5):** 59 días hábiles, 12 sábados y 16 domingos o festivos, que
  coinciden con el calendario aunque el modelo no lo vio. Los 3 festivos quedaron con los domingos. Los 4 días
  atípicos de la muestra quedaron como ruido, sin falsos positivos.
* **Estaciones (K-Means, k = 4, silueta = 0,62):** *Alta demanda* (Cuba, Dosquebradas y El Viajero),
  *Origen* (10 estaciones de barrio, 45 % de sus validaciones en la mañana), *Destino* (13 del centro, 53 % en la
  tarde) y *Mixto* (13 de corredores comerciales e institucionales).
* **Jerárquico (Ward):** coincide con K-Means (ARI = 0,80); solo discrepa en Turín, La Popa y Consota, estaciones
  de transición.

![Perfil horario de cada grupo de estaciones](2_Codigo_fuente_Python/resultados/05_perfiles_grupos.png)

## Fuentes de datos

Las validaciones por estación y por hora no se publican como datos abiertos. Por eso se usa una **muestra
simulada** (1 sep.–30 nov. 2025, 65.520 registros) calibrada con fuentes reales:

* Megabús S.A., *Informe previo de rendición de cuentas 2025*: pasajeros por mes de Megabús y Megacable.
* DANE, *Encuesta de Transporte Urbano de Pasajeros (ETUP)*: pasajeros y vehículos por trimestre.
* Jiménez Narváez y Soto Mejía (2016): estudio con tarjetas inteligentes del Megabús (estructura de la semana,
  peso de los intercambiadores y horas pico).
* Base de conocimiento de la Actividad 2: estaciones, líneas y coordenadas aproximadas.
* Calendario de festivos de Colombia (Ley 51 de 1983).

El detalle está en `3_Descripcion_de_los_datos.pdf`.

## Referencias

* Palma Méndez, J. T. (2008). *Inteligencia artificial: métodos, técnicas y aplicaciones*. McGraw-Hill España.
  Capítulo 16, Técnicas de agrupamiento.
* Ester, M., Kriegel, H.-P., Sander, J. y Xu, X. (1996). A density-based algorithm for discovering clusters in large
  spatial databases with noise. *Proceedings of KDD-96*, 226-231.
* Jiménez Narváez, M. L. y Soto Mejía, J. A. (2016). Utilización de tarjetas inteligentes para estimar matrices
  origen-destino. Aplicación al sistema Megabús, Pereira. *Ciencia e Ingeniería Neogranadina, 26*(2), 73-93.
* Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR, 12*, 2825-2830.
