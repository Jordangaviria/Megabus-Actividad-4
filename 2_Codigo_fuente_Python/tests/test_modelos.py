"""Pruebas de los modelos no supervisados y de la calidad de sus resultados."""

import unittest

import numpy as np

from megabus_ns import analisis, generador, modelos
from tests.base import analisis_completo, datos_cargados, fechas_escenarios


class PruebasEstaciones(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        _, _, cls.est = analisis_completo()
        cls.tabla = cls.est["tabla"]

    def test_01_k_elegido_por_silueta(self):
        self.assertEqual(self.est["k"], 4)
        self.assertEqual(self.est["k"], modelos.mejor_k(self.est["tabla_k"]))
        self.assertGreater(self.est["silueta"], 0.5)

    def test_02_kmeans_reproducible(self):
        a, _ = modelos.agrupar_kmeans(self.est["X"], 4)
        b, _ = modelos.agrupar_kmeans(self.est["X"], 4)
        np.testing.assert_array_equal(a, b)

    def test_03_nombres_de_grupos(self):
        self.assertEqual(set(self.tabla["tipo_estacion_encontrado"]), {"Alta demanda", "Origen", "Destino", "Mixto"})

    def test_04_intercambiadores_juntos_y_mas_grandes(self):
        grupo = self.tabla.loc[["cuba", "dosquebradas"], "tipo_estacion_encontrado"]
        self.assertEqual(set(grupo), {"Alta demanda"})
        volumen = self.tabla.groupby("tipo_estacion_encontrado")["volumen_dia_habil"].mean()
        self.assertEqual(volumen.idxmax(), "Alta demanda")

    def test_05_validacion_externa_con_perfil_simulado(self):
        verdad = self.tabla.index.map(generador.PERFIL_SIMULADO)
        self.assertGreaterEqual(modelos.coincidencia(verdad, self.tabla["grupo"]), 0.7)
        centro = self.tabla[verdad == "centro"]["tipo_estacion_encontrado"]
        self.assertGreaterEqual((centro == "Destino").mean(), 0.9)
        barrios = self.tabla[verdad == "residencial"]["tipo_estacion_encontrado"]
        self.assertGreaterEqual((barrios == "Origen").mean(), 0.7)

    def test_06_kmeans_y_jerarquico_coinciden(self):
        self.assertGreaterEqual(self.est["ari_kmeans_jerarquico"], 0.7)
        # Los desacuerdos solo pueden estar en estaciones de transición (perfil mezclado).
        self.assertTrue(set(self.est["cambian_de_grupo"].index) <= set(generador.MEZCLA_PERFIL))

    def test_07_alinear_etiquetas(self):
        np.testing.assert_array_equal(modelos.alinear_etiquetas([0, 0, 1, 1, 2], [2, 2, 0, 0, 1]), [0, 0, 1, 1, 2])

    def test_08_errores_claros(self):
        with self.assertRaises(ValueError):
            modelos.agrupar_kmeans(self.est["X"], 1)
        with self.assertRaises(ValueError):
            modelos.evaluar_k(self.est["X"], k_min=1)


class PruebasDias(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.datos, cls.dias, _ = analisis_completo()
        cls.tabla = cls.dias["tabla"]
        cls.escenarios = fechas_escenarios()

    def test_01_tres_tipos_de_dia(self):
        grupos = set(self.tabla["nombre_grupo"]) - {"Atípico"}
        self.assertEqual(grupos, {"Día hábil", "Sábado", "Domingo o festivo"})

    def test_02_grupos_coinciden_con_el_calendario(self):
        normales = self.tabla[~self.tabla.index.isin(self.escenarios)]
        for tipo, nombre in [("laboral", "Día hábil"), ("sabado", "Sábado"), ("domingo_festivo", "Domingo o festivo")]:
            with self.subTest(tipo=tipo):
                parte = (normales[normales["tipo_dia_calendario"] == tipo]["nombre_grupo"] == nombre).mean()
                self.assertGreaterEqual(parte, 0.95)

    def test_03_festivos_se_agrupan_con_domingos(self):
        festivos = self.tabla[self.tabla["festivo"] != ""]
        self.assertEqual(len(festivos), 3)
        self.assertTrue((festivos["nombre_grupo"] == "Domingo o festivo").all())

    def test_04_detecta_los_escenarios_atipicos(self):
        atipicos = set(self.tabla.index[self.tabla["es_atipico"]])
        self.assertEqual(atipicos, self.escenarios)  # 4 de 4 y ningún falso positivo

    def test_05_robusto_a_eps(self):
        for factor in (0.9, 1.1, 1.2):
            with self.subTest(factor=factor):
                dias = analisis.analizar_dias(self.datos["validaciones"], self.datos["calendario"], factor_eps=factor)
                self.assertEqual(set(dias["tabla"].index[dias["tabla"]["es_atipico"]]), self.escenarios)

    def test_06_eps_y_distancias(self):
        eps, distancias = modelos.elegir_eps(self.dias["X"], 5)
        self.assertGreater(eps, 0)
        self.assertTrue(np.all(np.diff(distancias) >= 0))
        with self.assertRaises(ValueError):
            modelos.agrupar_dbscan(self.dias["X"], 0, 5)

    def test_07_explica_cada_anomalia(self):
        atipicos = self.dias["atipicos"].set_index("fecha")
        self.assertGreater(atipicos.loc["2025-09-24", "variacion_total_pct"], 20)   # día sin carro
        self.assertLess(atipicos.loc["2025-11-26", "variacion_total_pct"], -15)     # falla de validadores
        self.assertIn(atipicos.loc["2025-11-26", "hora_mas_distinta"], range(5, 11))
        self.assertIn(atipicos.loc["2025-11-08", "hora_mas_distinta"], (21, 22))    # evento nocturno


if __name__ == "__main__":
    unittest.main()
