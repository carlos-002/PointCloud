"""Versão de recurso, para quando não se consegue medir a profundidade."""
import time

import cv2
import numpy as np

from .ceu import mascara_ceu
from .geometria import matriz_camara
from .video import e_360, ler_frames, segundos_por_frame


def aproximar(video, fov_normal, publicador, ceu):
    """Funciona sempre: segue a rotação e estima o relevo pela imagem (não é medido)."""
    yaw, anterior, focal = 0.0, None, 0.0
    vistos = set()
    pontos, cores = [], []
    ultimo_envio = 0.0
    trajeto, n_pontos, lidos = [], 0, 0
    segundos = segundos_por_frame(video)
    X = np.empty((0, 3))
    C = np.empty((0, 3), np.uint8)
    for img, completo in ler_frames(str(video), 640):
        h, w = img.shape[:2]
        cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if anterior is None:
            fov = 90 if e_360(completo) else fov_normal
            focal = matriz_camara(w, h, fov)[0, 0]
        else:
            (dx, _), confianca = cv2.phaseCorrelate(anterior, cinza)
            if confianca > 0.05 and abs(dx) > 0.2:
                yaw += np.arctan(-dx / focal)
        anterior = cinza
        lidos += 1
        if lidos % 15 == 1:
            nome_img = publicador.miniatura(completo, f"m{publicador.video}_{lidos}.jpg")
        no = {"t": lidos * segundos, "p": [0, 0, 0],
              "f": [float(np.sin(yaw)), 0, float(-np.cos(yaw))], "u": [0, 1, 0], "img": nome_img}

        xs, ys = np.arange(1, w, 2), np.arange(1, h, 2)
        angulos = yaw + np.arctan((xs - w / 2) / focal)
        bins = np.floor(np.degrees(angulos) / 0.4).astype(int) % 900
        novas = np.array([b not in vistos for b in bins])   # só a parte ainda não coberta
        if not novas.any():
            if lidos % 5 == 0:
                trajeto.append({**no, "n": n_pontos})
            continue
        vistos.update(bins[novas].tolist())
        xs, angulos = xs[novas], angulos[novas]
        c_, s_ = np.cos(yaw), np.sin(yaw)
        ceu.guardar(img, matriz_camara(w, h, fov),
                        np.array([[c_, 0, -s_], [0, 1, 0], [s_, 0, c_]]))

        gx, gy = np.meshgrid(xs, ys)
        solido = ~mascara_ceu(img)[gy, gx]
        suave = cv2.GaussianBlur(cinza, (0, 0), 6) / 255
        z = 3 - (suave[gy, gx] - 0.5) * 0.9 - np.clip(gy / h - 0.5, 0, None) * 1.6
        a = np.broadcast_to(angulos, gx.shape)
        altura = -(gy - h / 2) / np.hypot(focal, gx - w / 2) * z
        pontos.append(np.stack([np.sin(a) * z, altura, -np.cos(a) * z], -1)[solido])
        cores.append(img[gy, gx][..., ::-1][solido])
        n_pontos += len(pontos[-1])
        trajeto.append({**no, "n": n_pontos})

        if time.time() - ultimo_envio > 0.7:
            X, C = np.vstack(pontos), np.vstack(cores)
            publicador.publicar("A construir…", "aproximado", X, C, trajeto, ceu)
            ultimo_envio = time.time()
    if pontos:
        X, C = np.vstack(pontos), np.vstack(cores)
    return X, C, trajeto
