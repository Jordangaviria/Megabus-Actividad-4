"""Pruebas de la preparación de datos y construcción de rasgos."""

import unittest

import numpy as np
import pandas as pd

from megabus_ns import preparacion as prep
from tests.base import datos_cargados


class PruebasPreparacion(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.v = datos_cargados()["validaciones"]

    def test_01_matriz_dias(self):
        matriz = prep.matriz_dias(self.v)
        self.assertEqual(matriz.shape, (91, 19))  # 18 horas + log_total
        horas = [c for c in matriz.columns if c.startswith("h")]
        np.testing.assert_allclose(matriz[horas].sum(axis=1), 1.0, atol=1e-9)

    def test_02_rasgos_estaciones(self):
        rasgos = prep.caracteristicas_estaciones(self.v)
        self.assertEqual(len(rasgos), 39)
        self.assertTrue(set(prep.RASGOS_ESTACION) <= set(rasgos.columns))
        for col in ["pct_manana", "pct_valle", "pct_tarde"]:
            self.assertTrue(rasgos[col].between(0, 1).all(), col)
        self.assertTrue((rasgos[["ratio_sabado", "ratio_domingo"]] > 0).all().all())
        self.assertFalse(rasgos.isna().any().any())

    def test_03_estandarizar(self):
        X, _ = prep.estandarizar(prep.caracteristicas_estaciones(self.v), prep.RASGOS_ESTACION)
        np.testing.assert_allclose(X.mean(axis=0), 0, atol=1e-9)
        np.testing.assert_allclose(X.std(axis=0), 1, atol=1e-9)

    def test_04_excluir_fechas(self):
        habiles = self.v.loc[self.v["tipo_dia"] == "laboral", "fecha"].unique()
        with self.assertRaises(ValueError):
            prep.caracteristicas_estaciones(self.v, excluir_fechas=habiles)
        sin_una = prep.caracteristicas_estaciones(self.v, excluir_fechas=[habiles[0]])
        self.assertEqual(len(sin_una), 39)

    def test_05_errores_claros(self):
        with self.assertRaises(ValueError):
            prep.matriz_dias(pd.DataFrame(columns=["fecha", "hora", "estacion_id", "sistema", "validaciones"]))
        with self.assertRaises(ValueError):
            prep.matriz_dias(self.v.drop(columns=["hora"]))


if __name__ == "__main__":
    unittest.main()
