"""Leitura de vídeos, incluindo 360 (equiretangular)."""
import cv2
import numpy as np

# vídeo 360 (equiretangular): vistas extraídas, como matrizes câmara -> vista
VISTAS_360 = [np.array(m, float) for m in (
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],      # frente (usada para seguir a câmara)
    [[0, 0, -1], [0, 1, 0], [1, 0, 0]],     # direita
    [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],     # esquerda
    [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])]   # trás


LADO_360 = 720


def e_360(img):
    return abs(img.shape[1] / img.shape[0] - 2) < 0.02


def vista_360(img, Q):
    """Recorta de um frame 360 uma imagem normal (90 graus) na direção Q."""
    h, w = img.shape[:2]
    f = LADO_360 / 2
    u, v = np.meshgrid(np.arange(LADO_360), np.arange(LADO_360))
    d = np.stack([(u - f) / f, (v - f) / f, np.ones_like(u, float)], -1) @ Q
    x = (np.arctan2(d[..., 0], d[..., 2]) / (2 * np.pi) + 0.5) * w - 0.5
    y = (np.arcsin(d[..., 1] / np.linalg.norm(d, axis=-1)) / np.pi + 0.5) * h - 0.5
    return cv2.remap(img, x.astype(np.float32), y.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


MAX_FRAMES = 1800      # vídeos longos (drone) são amostrados até este número


def salto_frames(caminho):
    video = cv2.VideoCapture(caminho)
    total = video.get(cv2.CAP_PROP_FRAME_COUNT)
    video.release()
    return max(1, int(np.ceil(total / MAX_FRAMES)))


def segundos_por_frame(video):
    """Tempo real entre dois frames lidos."""
    captura = cv2.VideoCapture(str(video))
    fps = captura.get(cv2.CAP_PROP_FPS) or 30
    captura.release()
    return salto_frames(str(video)) / fps


class ErroDeVideo(Exception):
    pass


def ler_frames(caminho, largura_max):
    salto, n = salto_frames(caminho), -1
    video = cv2.VideoCapture(caminho)
    if not video.isOpened():
        raise ErroDeVideo(f"Não consegui abrir o vídeo: {caminho}")
    while True:
        ok, img = video.read()
        if not ok:
            break
        n += 1
        if n % salto:
            continue
        panorama = e_360(img)
        limite = 2880 if panorama else largura_max
        escala = min(1.0, limite / max(img.shape[:2]))
        if escala < 1:
            img = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
        # (imagem para seguir a câmara, frame completo)
        yield (vista_360(img, VISTAS_360[0]) if panorama else img), img
    video.release()
