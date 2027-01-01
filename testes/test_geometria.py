import unittest

import numpy as np

from pointcloud import geometria


def projetar(K, R, t, X):
    p = (X @ R.T + t.ravel()) @ K.T
    return p[:, :2] / p[:, 2:]


class TestGeometria(unittest.TestCase):
    def setUp(self):
        self.K = geometria.matriz_camara(640, 360, 65)
        g = np.random.default_rng(0)
        self.X = g.uniform([-2, -1, 4], [2, 1, 8], (200, 3))
        self.I, self.zero = np.eye(3), np.zeros((3, 1))

    def test_triangulacao_recupera_os_pontos(self):
        t = np.array([[-0.5], [0], [0]])
        a = projetar(self.K, self.I, self.zero, self.X)
        b = projetar(self.K, self.I, t, self.X)
        X, ok = geometria.triangular(self.K, (self.I, self.zero), (self.I, t), a, b)
        self.assertTrue(ok.all())
        np.testing.assert_allclose(X, self.X, atol=1e-5)

    def test_so_rotacao_nao_tem_paralaxe(self):
        a = np.radians(5)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        p1 = projetar(self.K, self.I, self.zero, self.X)
        p2 = projetar(self.K, R, self.zero, self.X)
        self.assertLess(geometria.paralaxe_sem_rotacao(p1, p2, self.K), 0.01)
        np.testing.assert_allclose(geometria.rotacao_entre(p1, p2, self.K), R, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
