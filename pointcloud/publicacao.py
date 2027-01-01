"""Entrega os resultados à página e avisa quando há uma versão nova."""
import json
import threading
import time

import cv2
import numpy as np


class Publicador:
    def __init__(self, pasta):
        self.pasta = pasta
        self.versao = int(time.time())
        self.video = 0               # muda a cada vídeo: a página volta ao início
        self.novidade = threading.Condition()

    def publicar(self, estado, modo="", X=None, C=None, trajeto=None, ceu=None):
        versao = self.versao + 1
        info = {"versao": versao, "estado": estado, "modo": modo, "total": 0,
                "video": self.video, "trajeto": trajeto or []}
        if ceu is not None and ceu.celulas:
            direcoes, cores = zip(*list(ceu.celulas.values()))
            (np.array(direcoes) * 60).astype("<f4").tofile(self.pasta / f"s{versao}.bin")
            np.array(cores, np.uint8).tofile(self.pasta / f"k{versao}.bin")
            info["ceu"] = len(direcoes)
        if X is not None and len(X):
            X.astype("<f4").tofile(self.pasta / f"p{versao}.bin")
            C.astype(np.uint8).tofile(self.pasta / f"c{versao}.bin")
            info["total"] = int(len(X))
        tmp = self.pasta / "cena.tmp"
        tmp.write_text(json.dumps(info), encoding="utf-8")
        for _ in range(20):   # no Windows o ficheiro pode estar a ser lido
            try:
                tmp.replace(self.pasta / "cena.json")
                break
            except PermissionError:
                time.sleep(0.05)
        with self.novidade:
            self.versao = versao
            self.novidade.notify_all()   # acorda as ligações à página
        self._apagar_antigos()

    def esperar(self, conhecida, limite=15):
        """Bloqueia até haver uma versão diferente (ou passar o limite)."""
        with self.novidade:
            self.novidade.wait_for(lambda: self.versao != conhecida, timeout=limite)
            return self.versao

    def miniatura(self, img, nome):
        """Guarda a imagem do vídeo que acompanha um ponto do percurso."""
        escala = 480 / img.shape[1] if img.shape[1] > img.shape[0] else 360 / img.shape[0]
        cv2.imwrite(str(self.pasta / nome), cv2.resize(img, None, fx=escala, fy=escala))
        return nome

    def _apagar_antigos(self):
        for f in self.pasta.glob("*.bin"):
            if int(f.stem[1:]) < self.versao - 5:
                try:
                    f.unlink()
                except OSError:
                    pass
