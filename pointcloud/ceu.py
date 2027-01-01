"""O céu não tem profundidade mensurável: é guardado apenas por direção."""
import cv2
import numpy as np

from .geometria import raios

def mascara_ceu(img):
    """Céu: azul (ou nublado claro), liso, e contínuo a partir do topo da imagem.
    Neve, estradas e paredes claras não contam."""
    peq = cv2.resize(img, (320, max(2, round(320 * img.shape[0] / img.shape[1]))), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(peq, cv2.COLOR_BGR2HSV)
    h, s, v = [hsv[..., i].astype(np.int16) for i in range(3)]
    cinza = cv2.GaussianBlur(cv2.cvtColor(peq, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    grad = cv2.magnitude(cv2.Sobel(cinza, cv2.CV_32F, 1, 0), cv2.Sobel(cinza, cv2.CV_32F, 0, 1))
    azul = (h >= 85) & (h <= 135) & (s >= 25) & (v > 90)
    claro = (s < 45) & (v > 150)          # nuvens e horizonte esbranquiçado
    liso = grad < 26
    # o topo decide: se não houver céu no topo de uma coluna, não há céu nela
    ceu = np.zeros(h.shape, bool)
    semente = liso & (azul | claro)
    ceu[:3] = semente[:3]
    brilho_topo = np.median(v[:3][ceu[:3]]) if ceu[:3].any() else 255
    for y in range(3, h.shape[0]):
        acima = ceu[y - 1]
        vizinho = acima | np.r_[False, acima[:-1]] | np.r_[acima[1:], False]
        # branco só continua o céu se o brilho for parecido com o de cima (a neve salta)
        suave = np.abs(v[y] - v[y - 3]) < 14
        ceu[y] = vizinho & liso[y] & (azul[y] | (claro[y] & suave & (np.abs(v[y] - brilho_topo) < 60)))
        if not ceu[y].any():
            break
    return cv2.resize(ceu.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0


class Ceu:
    """Direções do céu já vistas."""

    def __init__(self):
        self.celulas = {}   # célula angular -> (direção no mundo, cor RGB)

    def guardar(self, img, K, R):
        m = mascara_ceu(img)
        ys, xs = np.mgrid[2:img.shape[0]:5, 2:img.shape[1]:5]
        ys, xs = ys[m[ys, xs]], xs[m[ys, xs]]
        if not len(xs):
            return
        d = raios(np.c_[xs, ys], K) @ R          # para coordenadas do mundo
        d = d * np.array([1, -1, -1])            # eixos do Three.js
        chaves = np.floor(d / 0.008).astype(int)
        for chave, direcao, cor in zip(map(tuple, chaves), d, img[ys, xs][:, ::-1]):
            self.celulas.setdefault(chave, (direcao, cor))
