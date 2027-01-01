"""Seguimento de pontos entre frames e ajuste de escala."""
import cv2
import numpy as np

LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


# ---------- seguimento de pontos ----------
class Pistas:
    """Pontos 2D seguidos de frame em frame."""

    def __init__(self):
        self.pts = np.empty((0, 2), np.float32)    # posição atual
        self.ini = np.empty((0, 2), np.float32)    # onde foi visto pela 1.ª vez
        self.xyz = np.empty((0, 3))                # ponto 3D (NaN se desconhecido)
        self.kf = np.empty(0, int)                 # keyframe da 1.ª observação

    def filtrar(self, m):
        self.pts, self.ini = self.pts[m], self.ini[m]
        self.xyz, self.kf = self.xyz[m], self.kf[m]

    def seguir(self, antes, agora):
        if not len(self.pts):
            return
        p1, s1, _ = cv2.calcOpticalFlowPyrLK(antes, agora, self.pts, None, **LK)
        p0, s0, _ = cv2.calcOpticalFlowPyrLK(agora, antes, p1, None, **LK)
        h, w = agora.shape
        ok = (s1.ravel() == 1) & (s0.ravel() == 1)
        ok &= np.linalg.norm(p0 - self.pts, axis=1) < 1.0   # verificação ida e volta
        ok &= (p1[:, 0] >= 0) & (p1[:, 0] < w) & (p1[:, 1] >= 0) & (p1[:, 1] < h)
        self.pts = p1
        self.filtrar(ok)

    def repor(self, cinzento, kf, alvo=2500):
        falta = alvo - len(self.pts)
        if falta <= 0:
            return
        mascara = np.full(cinzento.shape, 255, np.uint8)
        for x, y in self.pts:
            cv2.circle(mascara, (int(x), int(y)), 7, 0, -1)
        novos = cv2.goodFeaturesToTrack(cinzento, falta, 0.005, 7, mask=mascara)
        if novos is None:
            return
        novos = novos.reshape(-1, 2).astype(np.float32)
        n = len(novos)
        self.pts = np.vstack([self.pts, novos])
        self.ini = np.vstack([self.ini, novos])
        self.xyz = np.vstack([self.xyz, np.full((n, 3), np.nan)])
        self.kf = np.r_[self.kf, np.full(n, kf)]


def razao_escala(anteriores, pose, K, pixeis, profundidade, forma):
    """Compara profundidades no mesmo píxel: já medidas contra as do novo troço."""
    Xc = anteriores @ pose[0].T + pose[1].ravel()
    Xc = Xc[Xc[:, 2] > 1e-6]
    p = Xc @ K.T
    p = np.rint(p[:, :2] / p[:, 2:]).astype(int)
    h, w = forma
    m = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    mapa = np.full((h, w), 0, np.float32)
    mapa[p[m, 1], p[m, 0]] = Xc[m, 2]
    mapa = cv2.dilate(mapa, np.ones((7, 7), np.uint8))
    q = np.clip(np.rint(pixeis).astype(int), 0, [w - 1, h - 1])
    antes = mapa[q[:, 1], q[:, 0]]
    ok = antes > 0
    return np.median(antes[ok] / profundidade[ok]) if ok.sum() >= 30 else None
