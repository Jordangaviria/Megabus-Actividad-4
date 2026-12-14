"""Pruebas de punta a punta: el programa completo y la línea de comandos."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from megabus_ns.analisis import NOMBRES_FIGURAS, ejecutar_todo
from tests.base import DATOS, RAIZ


def correr(*argumentos):
    entorno = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    return subprocess.run([sys.executable, "main.py", *argumentos], cwd=RAIZ, capture_output=True,
                          text=True, encoding="utf-8", env=entorno, timeout=300)


class PruebasIntegracion(unittest.TestCase):

    def test_01_ejecutar_todo_crea_resultados(self):
        with tempfile.TemporaryDirectory() as carpeta:
            ejecutar_todo(DATOS, carpeta, graficos=True, mostrar=False)
            creados = {p.name for p in Path(carpeta).iterdir()}
            esperados = set(NOMBRES_FIGURAS) | {"estaciones_grupos.csv", "dias_grupos.csv",
                                                "dias_atipicos.csv", "seleccion_k.csv", "resumen.txt"}
            self.assertEqual(creados, esperados)
            for figura in NOMBRES_FIGURAS:
                self.assertGreater((Path(carpeta) / figura).stat().st_size, 20_000, figura)

    def test_02_linea_de_comandos(self):
        with tempfile.TemporaryDirectory() as carpeta:
            r = correr("--sin-graficos", "--salida", carpeta)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("ANÁLISIS NO SUPERVISADO DEL MEGABÚS", r.stdout)
            self.assertIn("<- k elegido", r.stdout)

    def test_03_k_forzado(self):
        with tempfile.TemporaryDirectory() as carpeta:
            r = correr("--sin-graficos", "--k", "3", "--salida", carpeta)
            self.assertEqual(r.returncode, 0, r.stderr)
            linea = next(l for l in r.stdout.splitlines() if "<- k elegido" in l)
            self.assertEqual(linea.split()[0], "3")

    def test_04_k_invalido(self):
        r = correr("--sin-graficos", "--k", "1")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--k debe estar entre 2 y 8", r.stderr)


if __name__ == "__main__":
    unittest.main()
