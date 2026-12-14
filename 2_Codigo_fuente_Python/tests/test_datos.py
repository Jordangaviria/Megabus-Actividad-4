"""Pruebas de las fuentes de datos: estructura, calidad y calibración con cifras reales."""

import unittest

import pandas as pd

from megabus_ns import generador
from tests.base import DATOS, datos_cargados, fechas_escenarios


class PruebasDatos(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.v = datos_cargados()["validaciones"]
        cls.cal = datos_cargados()["calendario"]
        cls.normales = cls.v[~cls.v["fecha"].isin(fechas_escenarios())]

    def test_01_archivos_y_columnas(self):
        esperadas = {
            "estaciones.csv": {"estacion_id", "nombre", "municipio", "latitud", "longitud", "sistemas"},
            "validaciones_hora.csv": {"fecha", "hora", "estacion_id", "sistema", "validaciones"},
            "calendario.csv": {"fecha", "dia_semana", "festivo", "tipo_dia"},
            "escenarios_simulados.csv": {"fecha", "escenario", "descripcion"},
            "fuentes_reales/demanda_mensual_2025.csv": {"anio", "mes", "sistema", "pasajeros", "fuente"},
            "fuentes_reales/dane_etup_megabus.csv": {"periodo", "pasajeros_miles", "fuente"},
            "fuentes_reales/estudio_validaciones_2015.csv": {"indicador", "valor", "unidad", "fuente"},
        }
        for archivo, columnas in esperadas.items():
            with self.subTest(archivo=archivo):
                tabla = pd.read_csv(DATOS / archivo)
                self.assertTrue(columnas <= set(tabla.columns), f"faltan columnas en {archivo}")
                self.assertGreater(len(tabla), 0)

    def test_02_sin_vacios_ni_negativos(self):
        self.assertFalse(self.v.isna().any().any())
        self.assertTrue((self.v["validaciones"] >= 0).all())
        self.assertFalse(self.v.duplicated(["fecha", "hora", "estacion_id", "sistema"]).any())

    def test_03_periodo_horas_y_puntos(self):
        self.assertEqual(self.v["fecha"].nunique(), 91)
        self.assertEqual((self.v["fecha"].min(), self.v["fecha"].max()), ("2025-09-01", "2025-11-30"))
        self.assertEqual(sorted(self.v["hora"].unique()), list(range(5, 23)))
        self.assertEqual(self.v["estacion_id"].nunique(), 39)
        self.assertEqual(len(self.v), 91 * 18 * 40)  # 39 estaciones + el Megacable en Parque Olaya

    def test_04_festivos_reales(self):
        festivos = self.cal[self.cal["festivo"] == 1]
        self.assertEqual(set(festivos["fecha"]), {"2025-10-13", "2025-11-03", "2025-11-17"})
        self.assertTrue((festivos["dia_semana"] == "lunes").all())
        self.assertTrue((festivos["tipo_dia"] == "domingo_festivo").all())

    def test_05_calibracion_con_totales_reales(self):
        tabla = generador.verificar_calibracion(self.v, DATOS)
        self.assertEqual(len(tabla), 6)  # 3 meses x 2 sistemas
        self.assertTrue((tabla["diferencia_pct"].abs() < 1.0).all(), tabla.to_string())

    def test_06_participacion_estaciones_grandes(self):
        habil = self.normales[(self.normales["tipo_dia"] == "laboral") & (self.normales["sistema"] == "Megabús")]
        parte = habil.groupby("estacion_id")["validaciones"].sum() / habil["validaciones"].sum() * 100
        self.assertAlmostEqual(parte["cuba"], 26.53, delta=1.5)
        self.assertAlmostEqual(parte["dosquebradas"], 14.54, delta=1.5)
        self.assertAlmostEqual(parte["el_viajero"], 7.83, delta=1.0)

    def test_07_razones_fin_de_semana(self):
        diario = self.normales.groupby(["fecha", "tipo_dia"])["validaciones"].sum().groupby("tipo_dia").mean()
        self.assertAlmostEqual(diario["sabado"] / diario["laboral"], generador.RAZON_SABADO_REAL, delta=0.04)
        self.assertAlmostEqual(diario["domingo_festivo"] / diario["laboral"], generador.RAZON_DOMINGO_REAL, delta=0.04)

    def test_08_horas_pico_dia_habil(self):
        por_hora = self.normales[self.normales["tipo_dia"] == "laboral"].groupby("hora")["validaciones"].sum()
        self.assertIn(int(por_hora.idxmax()), (17, 18, 19))
        self.assertIn(int(por_hora.loc[5:9].idxmax()), (6, 7))

    def test_09_horario_domingo_y_festivo(self):
        domingo = self.v[self.v["tipo_dia"] == "domingo_festivo"]
        self.assertEqual(int(domingo[domingo["hora"].isin([5, 22])]["validaciones"].sum()), 0)

    def test_10_muestra_reproducible(self):
        a = generador.generar(DATOS)["validaciones"]
        b = generador.generar(DATOS)["validaciones"]
        pd.testing.assert_frame_equal(a, b)
        en_disco = pd.read_csv(DATOS / "validaciones_hora.csv")
        self.assertEqual(len(en_disco), len(a))
        if not (en_disco["validaciones"].to_numpy() == a["validaciones"].to_numpy()).all():
            # Otra versión de NumPy puede cambiar la secuencia aleatoria: se exige la misma calibración.
            for tabla in (a, en_disco):
                self.assertTrue((generador.verificar_calibracion(tabla, DATOS)["diferencia_pct"].abs() < 1.0).all())


if __name__ == "__main__":
    unittest.main()
