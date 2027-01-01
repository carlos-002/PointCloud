"""Criação, preenchimento e limpeza dos pontos 3D."""
import cv2
import numpy as np

from .ceu import mascara_ceu
from .geometria import chaves, longe_do_epipolo, triangular

# ---------- pontos densos entre dois keyframes ----------
def densificar(K, a, b, passo, desvio=None, textura=7, livre=None, erro_max=0.8, angulo_min=1.0):
    (cinza_a, cor_a, pose_a), (cinza_b, _, pose_b) = a, b
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)   # movimento com mais detalhe
    ida = dis.calc(cinza_a, cinza_b, None)
    volta = dis.calc(cinza_b, cinza_a, None)
    h, w = cinza_a.shape
    d = passo // 2 if desvio is None else desvio
    ys, xs = np.mgrid[d:h:passo, d:w:passo]
    xs, ys = xs.ravel(), ys.ravel()
    if livre is not None:      # só procura onde ainda há buracos
        xs, ys = xs[livre[ys, xs]], ys[livre[ys, xs]]
    p1 = np.c_[xs, ys].astype(np.float32)
    p2 = p1 + ida[ys, xs]
    dentro = (p2[:, 0] >= 0) & (p2[:, 0] < w - 1) & (p2[:, 1] >= 0) & (p2[:, 1] < h - 1)
    p1, p2, xs, ys = p1[dentro], p2[dentro], xs[dentro], ys[dentro]
    q = np.rint(p2).astype(int)
    coerente = np.linalg.norm(p2 + volta[q[:, 1], q[:, 0]] - p1, axis=1) < 1.2
    # zonas lisas não têm informação suficiente
    grad = cv2.magnitude(cv2.Sobel(cinza_a, cv2.CV_32F, 1, 0), cv2.Sobel(cinza_a, cv2.CV_32F, 0, 1))
    coerente &= cv2.blur(grad, (7, 7))[ys, xs] > textura   # apanha também textura fraca
    coerente &= ~mascara_ceu(cor_a)[ys, xs]
    p1, p2, xs, ys = p1[coerente], p2[coerente], xs[coerente], ys[coerente]
    if len(p1) == 0:
        return np.empty((0, 3)), np.empty((0, 3), np.uint8)
    m = longe_do_epipolo(K, pose_a, pose_b, p1, w)
    p1, p2, xs, ys = p1[m], p2[m], xs[m], ys[m]
    if len(p1) == 0:
        return np.empty((0, 3)), np.empty((0, 3), np.uint8)
    X, ok = triangular(K, pose_a, pose_b, p1, p2, erro_max=erro_max, angulo_min=angulo_min)
    if ok.any():   # pontos absurdamente longe são quase sempre ruído
        z = (X @ pose_a[0].T + pose_a[1].ravel())[:, 2]
        ok &= z < 15 * np.median(z[ok])
    return X[ok], cor_a[ys[ok], xs[ok]][:, ::-1]   # BGR -> RGB


# cada passagem é um pouco menos exigente: (distância entre imagens, textura, erro, ângulo)
PASSAGENS = [(3, 6, 1.0, 0.8), (1, 4, 1.2, 0.6), (5, 3, 1.4, 0.5), (8, 2, 1.6, 0.4)]


def abrir(quadro):
    """Descomprime um keyframe guardado."""
    jpg, pose = quadro
    img = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
    realce = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return realce.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)), img, pose


def buracos(K, pose, forma, pontos):
    """Máscara dos píxeis deste keyframe onde ainda não há nenhum ponto."""
    h, w = forma
    livre = np.ones((h, w), np.uint8)
    Xc = pontos @ pose[0].T + pose[1].ravel()
    Xc = Xc[Xc[:, 2] > 1e-6]
    if len(Xc):
        p = Xc @ K.T
        p = p[:, :2] / p[:, 2:]
        p = p[(p[:, 0] >= 0) & (p[:, 0] < w - 1) & (p[:, 1] >= 0) & (p[:, 1] < h - 1)].astype(int)
        cheio = np.zeros((h, w), np.uint8)
        cheio[p[:, 1], p[:, 0]] = 1
        livre[cv2.dilate(cheio, np.ones((5, 5), np.uint8)) > 0] = 0
    return livre > 0


def preencher(K, quadros, nuvem, cores, numero, passo, continuar):
    """Uma passagem pelo vídeo: acrescenta pontos só nas zonas vazias.
    'continuar()' espera enquanto houver pausa e devolve False para desistir."""
    distancia, textura, erro_max, angulo = PASSAGENS[numero]
    desvio = numero % passo          # a grelha muda de posição a cada passagem
    novos = 0
    for i in range(len(quadros) - distancia):
        if not continuar():
            break
        j = i + distancia
        k = j - 1                    # passo do percurso onde estes pontos aparecem
        if k >= len(nuvem):
            break
        a, b = abrir(quadros[i]), abrir(quadros[j])
        perto = np.vstack(nuvem[max(0, i - 2):j + 3])
        for origem, destino in ((a, b), (b, a)):
            livre = buracos(K, origem[2], origem[0].shape, perto)
            X, c = densificar(K, origem, destino, passo, desvio, textura, livre, erro_max, angulo)
            nuvem[k] = np.vstack([nuvem[k], X])
            cores[k] = np.vstack([cores[k], c])
            novos += len(X)
    return novos


def estimar_buracos(K, quadros, nuvem, cores, passo, continuar, raio=9):
    """Última passagem: tapa buracos PEQUENOS com a profundidade dos pontos à volta.
    São pontos estimados, não medidos."""
    novos = 0
    medidos = [n.copy() for n in nuvem]   # nunca estima a partir de outras estimativas
    for i in range(len(quadros) - 1):
        if not continuar() or i >= len(nuvem):
            break
        cinza, img, pose = abrir(quadros[i])
        h, w = cinza.shape
        perto = np.vstack(medidos[max(0, i - 2):i + 4])
        Xc = perto @ pose[0].T + pose[1].ravel()
        Xc = Xc[Xc[:, 2] > 1e-6]
        if not len(Xc):
            continue
        p = Xc @ K.T
        p = p[:, :2] / p[:, 2:]
        m = (p[:, 0] >= 0) & (p[:, 0] < w - 1) & (p[:, 1] >= 0) & (p[:, 1] < h - 1)
        p, z = p[m].astype(int), Xc[m, 2]
        ordem = np.argsort(-z)            # o ponto mais próximo fica por cima
        inv = np.zeros((h, w), np.float32)
        inv[p[ordem, 1], p[ordem, 0]] = 1 / z[ordem]
        tem = (inv > 0).astype(np.float32)
        peso = cv2.GaussianBlur(tem, (0, 0), raio)
        media = cv2.GaussianBlur(inv, (0, 0), raio) / np.maximum(peso, 1e-6)
        desvio2 = cv2.GaussianBlur(inv * inv, (0, 0), raio) / np.maximum(peso, 1e-6) - media ** 2
        # só onde há vizinhos suficientes e a superfície à volta é contínua
        bom = (peso > 0.08) & (np.sqrt(np.maximum(desvio2, 0)) < 0.08 * media)
        bom &= buracos(K, pose, (h, w), perto) & ~mascara_ceu(img)
        seguinte = quadros[i + 1][1]
        gy, gx = np.mgrid[0:h, 0:w]
        bom &= longe_do_epipolo(K, pose, seguinte, np.c_[gx.ravel(), gy.ravel()], w).reshape(h, w)
        ys, xs = np.mgrid[1:h:passo, 1:w:passo]
        sel = bom[ys, xs]
        ys, xs = ys[sel], xs[sel]
        if not len(xs):
            continue
        d = np.c_[xs, ys, np.ones(len(xs))] @ np.linalg.inv(K).T / media[ys, xs][:, None]
        X = (d - pose[1].ravel()) @ pose[0]
        nuvem[i] = np.vstack([nuvem[i], X])
        cores[i] = np.vstack([cores[i], img[ys, xs][:, ::-1]])
        novos += len(X)
    return novos


def fora_do_percurso(X, centros, raio):
    """A câmara passou por ali: não pode haver nada sólido colado ao percurso."""
    if len(centros) < 2 or not len(X):
        return np.ones(len(X), bool)
    amostras = []
    for a, b in zip(centros[:-1], centros[1:]):
        n = int(np.linalg.norm(b - a) / (raio / 2)) + 1
        amostras.append(a + (b - a) * np.linspace(0, 1, min(n, 200))[:, None])
    amostras = np.vstack(amostras)
    viz = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    celulas = np.unique((np.floor(amostras / raio)[:, None, :] + viz).reshape(-1, 3), axis=0)
    candidatos = np.flatnonzero(np.isin(chaves(X, raio), chaves((celulas + 0.5) * raio, raio)))
    ok = np.ones(len(X), bool)
    for parte in np.array_split(candidatos, len(candidatos) // 2000 + 1):
        if len(parte):
            d = np.linalg.norm(X[parte][:, None] - amostras[None], axis=2).min(1)
            ok[parte] = d > raio
    return ok


MAX_PONTOS = 3_000_000  # acima disto o browser fica lento


def limpar(nuvem, cores, voxel, escala=None, bloco=0.07, min_vizinhos=12):
    """Devolve (pontos, cores, passo de cada ponto, escala), já nos eixos do Three.js."""
    X = np.vstack(nuvem)
    C = np.vstack(cores)
    passo = np.repeat(np.arange(len(nuvem)), [len(n) for n in nuvem])
    if len(X) == 0:
        return X, C, passo, escala
    if escala is None:
        escala = 3 / np.median(np.linalg.norm(X, axis=1))
    X = X * escala
    _, primeiro = np.unique(chaves(X, voxel), return_index=True)
    primeiro.sort()   # mantém a ordem de construção
    X, C, passo = X[primeiro], C[primeiro], passo[primeiro]
    # remove pontos isolados; ao longe os pontos são naturalmente mais espaçados
    nivel = np.floor(np.log2(np.maximum(np.linalg.norm(X, axis=1) / 3, 1))).astype(np.int64)
    ok = np.zeros(len(X), bool)
    for k in np.unique(nivel):
        m = nivel == k
        _, inv, n = np.unique(chaves(X[m], bloco * 2.0 ** k), return_inverse=True, return_counts=True)
        ok[m] = n[inv.ravel()] >= (min_vizinhos if k == 0 else 5)   # ao longe é-se menos exigente
    X, C, passo = X[ok], C[ok], passo[ok]
    if len(X) > MAX_PONTOS:
        i = np.linspace(0, len(X) - 1, MAX_PONTOS).astype(int)
        X, C, passo = X[i], C[i], passo[i]
    return X * np.array([1, -1, -1]), C, passo, escala
