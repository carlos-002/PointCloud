"""Coordena tudo: vigia a pasta Videos, reconstrói e publica."""
import shutil
import threading
import time
import traceback
import webbrowser
from pathlib import Path

import cv2
import numpy as np

from . import pontos
from .aproximado import aproximar
from .ceu import Ceu
from .publicacao import Publicador
from .reconstrucao import ErroDeReconstrucao, Reconstrucao
from .servidor import criar_servidor
from .video import ErroDeVideo, salto_frames, segundos_por_frame

RAIZ = Path(__file__).resolve().parent.parent
EXTENSOES = {".mov", ".mp4", ".m4v", ".avi"}
VOXEL = 0.007       # distância mínima entre pontos (menor = mais pontos)


class Controlos:
    """O que o utilizador pede a partir da página."""

    def __init__(self):
        self.fov = 0                      # 0 = automático
        self.refazer = threading.Event()
        self.pausa = threading.Event()


def percurso(poses, tempos, imagens, passo_dos_pontos, escala):
    """Posição e orientação da câmara em cada passo, com os pontos já criados até aí."""
    contagem = np.cumsum(np.bincount(passo_dos_pontos, minlength=len(poses) - 1))
    eixos = np.array([1, -1, -1])
    nos = []
    for i, (R, t) in enumerate(poses):
        nos.append({
            "t": tempos[i],
            "img": imagens[i],
            "n": int(contagem[i - 1]) if i else 0,
            "p": ((-R.T @ t).ravel() * escala * eixos).tolist(),
            "f": (R[2] * eixos).tolist(),    # para onde olha
            "u": (-R[1] * eixos).tolist(),   # onde é o "cima"
        })
    return nos


class Aplicacao:
    def __init__(self, raiz=RAIZ):
        self.videos = raiz / "Videos"
        self.saida = raiz / "saida"
        self.pagina = raiz / "cenario.html"
        self.controlos = Controlos()
        self.publicador = Publicador(self.saida)

    def video_mais_recente(self):
        lista = [f for f in self.videos.iterdir()
                 if f.suffix.lower() in EXTENSOES and not f.stem.endswith(("_depth", "_sbs"))]
        return max(lista, key=lambda f: f.stat().st_mtime, default=None)

    def campo_de_visao(self, video):
        """Valor típico por aparelho: os drones DJI têm lente mais aberta que o telefone."""
        if self.controlos.fov:
            return self.controlos.fov
        return 75 if video.name.upper().startswith("DJI") else 65

    def processar(self, video):
        pub = self.publicador
        pub.video += 1
        pub.publicar(f"A analisar {video.name}…")
        segundos = segundos_por_frame(video)
        captura = cv2.VideoCapture(str(video))
        total = captura.get(cv2.CAP_PROP_FRAME_COUNT) / salto_frames(str(video))
        captura.release()

        sessao = Reconstrucao(fov=self.campo_de_visao(video))
        escala, proximo = None, 0.0
        poses = [(np.eye(3), np.zeros((3, 1)))]
        tempos, imagens = [0.0], [""]

        def enviar(texto):
            nonlocal escala
            X, C, passo, escala = pontos.limpar(sessao.nuvem, sessao.cores, VOXEL, escala)
            if len(X) > 3000:
                eixos = np.array([1, -1, -1])
                centros = np.array([(-R.T @ t).ravel() * escala * eixos for R, t in poses])
                ok = pontos.fora_do_percurso(X, centros, 0.3)
                X, C, passo = X[ok], C[ok], passo[ok]
                pub.publicar(texto, "medido", X, C,
                             percurso(poses, tempos, imagens, passo, escala), sessao.ceu)
            return len(X)

        def ao_avancar(_):
            nonlocal proximo
            poses.append(sessao.passos[-1][1])
            tempos.append(sessao.lidos * segundos)
            imagens.append(pub.miniatura(sessao.frame, f"m{pub.video}_{len(poses)}.jpg"))
            if time.time() >= proximo:
                inicio = time.time()
                enviar("A construir…")
                proximo = time.time() + max(1.0, 3 * (time.time() - inicio))

        try:
            cv2.setRNGSeed(0)
            sessao.executar(str(video), ao_avancar)
        except (ErroDeReconstrucao, ErroDeVideo) as erro:
            print(erro)
        except Exception:
            traceback.print_exc()

        # só fica a medição se cobrir a maior parte do vídeo
        if (sessao.nuvem and sessao.frame_do_ultimo_passo >= 0.6 * total
                and enviar("Primeira passagem pronta") > 3000):
            self.aperfeicoar(video, sessao, enviar)
            return
        pub.video += 1
        ceu = Ceu()
        X, C, trajeto = aproximar(video, self.campo_de_visao(video), pub, ceu)
        if len(X):
            pub.publicar("Pronto", "aproximado", X, C, trajeto, ceu)
        else:
            pub.publicar(f"Não consegui ler {video.name}.")

    def aperfeicoar(self, video, sessao, enviar):
        """Volta ao início várias vezes para preencher o que ficou em falta."""
        def continuar():
            while self.controlos.pausa.is_set() and not self.controlos.refazer.is_set():
                time.sleep(0.3)
            return not self.controlos.refazer.is_set() and self.video_mais_recente() == video

        dados = (sessao.K, sessao.quadros, sessao.nuvem, sessao.cores)
        voltas = len(pontos.PASSAGENS) + 2
        for n in range(len(pontos.PASSAGENS) + 1):
            if not continuar():
                return
            if n < len(pontos.PASSAGENS):
                enviar(f"A preencher buracos: passagem {n + 2} de {voltas}…")
                novos = pontos.preencher(*dados, n, 2, continuar)
            else:
                enviar(f"A estimar os buracos pequenos: passagem {voltas} de {voltas}…")
                novos = pontos.estimar_buracos(*dados, 2, continuar)
            if not continuar():
                return
            print(f"passagem {n + 2}: {novos} pontos novos")
        enviar("Concluído")

    def vigiar(self):
        feito = tamanho = None
        while True:
            try:
                video = self.video_mais_recente()
                if video is None:
                    self.publicador.publicar("Coloca um vídeo na pasta Videos.")
                    time.sleep(2)
                else:
                    s = video.stat()
                    chave = (video, s.st_mtime, s.st_size)
                    # espera que a cópia do ficheiro termine
                    if (chave != feito or self.controlos.refazer.is_set()) and chave == tamanho:
                        self.controlos.refazer.clear()
                        self.controlos.pausa.clear()
                        feito = chave
                        self.processar(video)
                    tamanho = chave
            except Exception:
                traceback.print_exc()
                self.publicador.publicar("Erro ao processar o vídeo (ver a janela da aplicação).")
            time.sleep(2)

    def preparar(self):
        self.videos.mkdir(exist_ok=True)
        shutil.rmtree(self.saida, ignore_errors=True)
        self.saida.mkdir(exist_ok=True)
        shutil.copy(self.pagina, self.saida / "index.html")
        self.publicador.publicar("A iniciar…")
        return criar_servidor(self.saida, self.publicador, self.controlos)


def main():
    aplicacao = Aplicacao()
    servidor = aplicacao.preparar()
    url = f"http://127.0.0.1:{servidor.server_port}/"
    threading.Thread(target=aplicacao.vigiar, daemon=True).start()
    print(f"Aplicação aberta em {url}\nFecha esta janela para terminar.")
    threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("Terminado.")
