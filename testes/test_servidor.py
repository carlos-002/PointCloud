import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from pointcloud.aplicacao import Controlos
from pointcloud.publicacao import Publicador
from pointcloud.servidor import criar_servidor


class TestServidor(unittest.TestCase):
    def setUp(self):
        self.pasta = tempfile.TemporaryDirectory()
        self.publicador = Publicador(Path(self.pasta.name))
        self.controlos = Controlos()
        self.servidor = criar_servidor(Path(self.pasta.name), self.publicador, self.controlos)
        threading.Thread(target=self.servidor.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.servidor.server_port}"
        self.abrir = urllib.request.build_opener(urllib.request.ProxyHandler({})).open

    def tearDown(self):
        self.servidor.shutdown()
        self.servidor.server_close()
        self.pasta.cleanup()

    def test_avisa_quando_ha_versao_nova(self):
        with self.abrir(self.base + "/eventos", timeout=5) as ligacao:
            primeira = ligacao.readline()
            ligacao.readline()
            self.publicador.publicar("novo")
            segunda = ligacao.readline()
        self.assertTrue(primeira.startswith(b"data:"))
        self.assertEqual(segunda.strip(), f"data: {self.publicador.versao}".encode())

    def test_comandos_da_pagina(self):
        self.abrir(self.base + "/pausa?v=1", timeout=5).close()
        self.assertTrue(self.controlos.pausa.is_set())
        self.abrir(self.base + "/lente?fov=85", timeout=5).close()
        self.assertEqual(self.controlos.fov, 85)
        self.abrir(self.base + "/lente?fov=999", timeout=5).close()
        self.assertEqual(self.controlos.fov, 85)


if __name__ == "__main__":
    unittest.main()
