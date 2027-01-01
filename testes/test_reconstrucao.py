import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from pointcloud import pontos
from pointcloud.reconstrucao import ErroDeReconstrucao, Reconstrucao

from .cena_sintetica import PLANOS, gravar


def reconstruir(caminho):
    sessao = Reconstrucao()
    cv2.setRNGSeed(0)
    with contextlib.redirect_stdout(io.StringIO()):
        sessao.executar(str(caminho))
    return sessao


class TestReconstrucao(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pasta = tempfile.TemporaryDirectory()
        cls.andar = Path(cls.pasta.name) / "andar.mp4"
        gravar(cls.andar, lambda s: (1.2 * s, 0, 2 * s))

    @classmethod
    def tearDownClass(cls):
        cls.pasta.cleanup()

    def test_pontos_ficam_nas_paredes(self):
        sessao = reconstruir(self.andar)
        X, _, _, _ = pontos.limpar(sessao.nuvem, sessao.cores, 0.007)
        self.assertGreater(len(X), 20_000)
        X = X[::20] * [1, -1, -1]
        # a escala é desconhecida: procura a que melhor encaixa nas paredes
        def erro(k):
            return np.median(np.min([np.abs(X[:, e] * k - v) for e, v, _ in PLANOS], axis=0))
        self.assertLess(min(erro(k) for k in np.linspace(0.3, 6, 600)), 0.15)

    def test_camara_parada_e_recusada(self):
        parado = Path(self.pasta.name) / "parado.mp4"
        gravar(parado, lambda s: (0, 0, 0), frames=20)
        with self.assertRaises(ErroDeReconstrucao):
            reconstruir(parado)

    def test_duas_reconstrucoes_nao_partilham_estado(self):
        a, b = Reconstrucao(), Reconstrucao()
        a.quadros.append(None)
        a.ceu.celulas[(0, 0, 0)] = None
        self.assertEqual((b.quadros, b.ceu.celulas), ([], {}))


if __name__ == "__main__":
    unittest.main()
