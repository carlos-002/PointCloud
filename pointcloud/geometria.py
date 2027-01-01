"""Geometria de câmaras: sem estado, fácil de testar."""
import cv2
import numpy as np

# ---------- utilitários de geometria ----------
def matriz_camara(w, h, fov):
    """fov = campo de visão em graus ao longo do lado MAIOR da imagem."""
    f = (max(w, h) / 2) / np.tan(np.radians(fov) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)


def raios(pts, K):
    r = np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(K).T
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def paralaxe_sem_rotacao(p1, p2, K):
    """Ângulo (graus) que sobra depois de explicar o movimento só com rotação.
    Perto de zero = a câmara rodou no mesmo sítio: não há profundidade."""
    a, b = raios(p1, K), raios(p2, K)
    U, _, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    cos = np.clip(np.sum((a @ R) * b, axis=1), -1, 1)
    return np.degrees(np.median(np.arccos(cos)))


def triangular(K, pose1, pose2, p1, p2, erro_max=1.5, angulo_min=1.0):
    """Pose = (R, t) mundo->câmara. Devolve pontos 3D e máscara dos fiáveis."""
    P1 = K @ np.c_[pose1[0], pose1[1]]
    P2 = K @ np.c_[pose2[0], pose2[1]]
    X = cv2.triangulatePoints(P1, P2, p1.T.astype(np.float64), p2.T.astype(np.float64))
    w = np.where(np.abs(X[3]) < 1e-12, 1e-12, X[3])
    X = (X[:3] / w).T
    ok = np.ones(len(X), bool)
    for (R, t), p in ((pose1, p1), (pose2, p2)):
        Xc = X @ R.T + t.ravel()
        z = Xc[:, 2]
        proj = Xc @ K.T
        proj = proj[:, :2] / np.where(np.abs(proj[:, 2:]) < 1e-12, 1e-12, proj[:, 2:])
        ok &= (z > 0) & (np.linalg.norm(proj - p, axis=1) < erro_max)
    # ângulo entre os dois raios: se for pequeno, a distância não é fiável
    v1 = X - (-pose1[0].T @ pose1[1]).ravel()
    v2 = X - (-pose2[0].T @ pose2[1]).ravel()
    cos = np.sum(v1 * v2, 1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-12)
    ok &= np.degrees(np.arccos(np.clip(cos, -1, 1))) > angulo_min
    return X, ok


def rotacao_entre(p1, p2, K):
    """Rotação da câmara que melhor explica o movimento (quando não há deslocação)."""
    U, _, Vt = np.linalg.svd(raios(p1, K).T @ raios(p2, K))
    d = np.sign(np.linalg.det(U @ Vt))
    return (U @ np.diag([1, 1, d]) @ Vt).T


def longe_do_epipolo(K, pose_a, pose_b, pixeis, largura):
    """Quando se avança em frente, o ponto para onde se vai quase não se mexe:
    a profundidade aí é ruído (cria "paredes" no meio da estrada)."""
    centro_b = -pose_b[0].T @ pose_b[1]
    e = K @ (pose_a[0] @ centro_b + pose_a[1]).ravel()
    if abs(e[2]) < 1e-9:
        return np.ones(len(pixeis), bool)
    return np.linalg.norm(pixeis - e[:2] / e[2], axis=1) > 0.07 * largura


def chaves(X, lado):
    """Um número por voxel (muito mais rápido do que comparar linhas)."""
    v = np.clip(np.floor(X / lado).astype(np.int64) + (1 << 20), 0, (1 << 21) - 1)
    return (v[:, 0] << 42) | (v[:, 1] << 21) | v[:, 2]
