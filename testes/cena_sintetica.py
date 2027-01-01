"""Cria vídeos de um corredor com geometria conhecida, para os testes."""
import cv2
import numpy as np

W, H = 640, 360
FOCAL = (W / 2) / np.tan(np.radians(65) / 2)
# paredes: (eixo, posição, limites nos outros dois eixos)
PLANOS = [(1, 1.5, ((-2.5, 2.5), (-2, 20))), (0, -2.5, ((-2, 1.5), (-2, 20))),
          (0, 2.5, ((-2, 1.5), (-2, 20))), (2, 12.0, ((-2.5, 2.5), (-2, 1.5)))]


def _textura(gerador):
    t = np.zeros((512, 512, 3), np.float32)
    for lado, peso in ((8, 60), (32, 60), (128, 70), (512, 50)):
        ruido = gerador.random((lado, lado, 3)).astype(np.float32)
        t += cv2.resize(ruido, (512, 512), interpolation=cv2.INTER_NEAREST) * peso
    return t.astype(np.uint8)


def gravar(caminho, posicao, frames=90):
    """posicao(s), com s de 0 a 1, devolve o centro da câmara (x, y, z)."""
    gerador = np.random.default_rng(1)
    texturas = [_textura(gerador) for _ in PLANOS]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    raios = np.stack([(u - W / 2) / FOCAL, (v - H / 2) / FOCAL, np.ones_like(u, float)], -1)
    video = cv2.VideoWriter(str(caminho), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for n in range(frames):
        centro = np.asarray(posicao(n / (frames - 1)), float)
        img = np.zeros((H, W, 3), np.uint8)
        perto = np.full((H, W), np.inf)
        for (eixo, valor, limites), textura in zip(PLANOS, texturas):
            with np.errstate(all="ignore"):
                k = (valor - centro[eixo]) / raios[..., eixo]
                X = centro + raios * k[..., None]
            outros = [i for i in range(3) if i != eixo]
            m = (k > 0) & (k < perto)
            for i, (a, b) in zip(outros, limites):
                m &= (X[..., i] >= a) & (X[..., i] <= b)
            tx = ((X[..., outros[0]][m] + 50) * 110).astype(int) % 512
            ty = ((X[..., outros[1]][m] + 50) * 110).astype(int) % 512
            img[m] = textura[ty, tx]
            perto[m] = k[m]
        video.write(cv2.GaussianBlur(img, (3, 3), 0.6))
    video.release()
