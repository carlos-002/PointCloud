"""Percorre o vídeo, calcula a posição da câmara e cria os pontos."""
import cv2
import numpy as np

from .ceu import Ceu
from .geometria import matriz_camara, paralaxe_sem_rotacao, rotacao_entre, triangular
from .pontos import densificar
from .seguimento import Pistas, razao_escala
from .video import VISTAS_360, e_360, ler_frames, vista_360


class ErroDeReconstrucao(Exception):
    pass


class Reconstrucao:
    """Todo o estado de uma reconstrução (não há variáveis globais)."""

    def __init__(self, fov=65, largura=1280, passo=2):
        self.fov, self.largura, self.passo = fov, largura, passo
        self.ceu = Ceu()
        self.quadros = []                  # keyframes: (imagem comprimida, posição)
        self.nuvem, self.cores, self.passos = [], [], []
        self.K = None
        self.frame = None                  # último frame completo lido
        self.lidos = 0
        self.frame_do_ultimo_passo = 0

    def panorama(self):
        return self.frame if e_360(self.frame) else None

    def executar(self, caminho, ao_avancar=None):
        """ao_avancar(self) é chamado sempre que há um novo passo."""
        pistas = Pistas()
        poses_kf = []
        nuvem, cores, passos = self.nuvem, self.cores, self.passos
        K = anterior = ultimo_kf = None
        iniciado = False
        melhor_paralaxe = 0.0
        n_frames = 0
        antigos = []   # últimos keyframes, para medir o que está longe
        avancos = []   # distâncias recentes entre keyframes, para detetar saltos
        realce = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))   # puxa detalhe das sombras

        def guardar_kf(cinza, img, pose):
            nonlocal ultimo_kf
            atual = (cinza, img, pose, self.panorama())
            if ultimo_kf is not None:
                X, c = densificar(K, ultimo_kf[:3], atual[:3], self.passo)
                if len(atual) > 3 and atual[3] is not None and ultimo_kf[3] is not None:
                    # 360: as mesmas posições servem para os lados e para trás
                    partes, tons = [X], [c]
                    for Q in VISTAS_360[1:]:
                        a, b = vista_360(ultimo_kf[3], Q), vista_360(atual[3], Q)
                        pa, pb = ultimo_kf[2], pose
                        Xq, cq = densificar(
                            K, (cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), a, (Q @ pa[0], Q @ pa[1])),
                            (cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), b, (Q @ pb[0], Q @ pb[1])), self.passo)
                        partes.append(Xq)
                        tons.append(cq)
                    X, c = np.vstack(partes), np.vstack(tons)
                if len(antigos) == 3:
                    Xl, cl = densificar(K, antigos[0], atual[:3], self.passo * 2)
                    X, c = np.vstack([X, Xl]), np.vstack([c, cl])
                if antigos:
                    # no sentido inverso apanha o que só se vê na imagem mais recente
                    Xi, ci = densificar(K, atual[:3], ultimo_kf[:3], self.passo)
                    X, c = np.vstack([X, Xi]), np.vstack([c, ci])
                if len(antigos) >= 2:
                    Xm, cm = densificar(K, antigos[-2], atual[:3], self.passo * 2)
                    X, c = np.vstack([X, Xm]), np.vstack([c, cm])
                nuvem.append(X)
                cores.append(c)
                passos.append((len(X), pose))
                self.frame_do_ultimo_passo = self.lidos
                if ao_avancar:
                    ao_avancar(self)
            self.ceu.guardar(img, K, pose[0])
            self.quadros.append((cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], pose))
            poses_kf.append(pose)
            ultimo_kf = atual
            antigos.append(atual[:3])
            del antigos[:-3]

        def recomecar(cinza, img):
            nonlocal pistas, iniciado, ultimo_kf
            pistas = Pistas()
            iniciado = False
            antigos.clear()
            avancos.clear()
            ultimo_kf = (cinza, img, poses_kf[-1], self.panorama())
            pistas.repor(cinza, len(poses_kf) - 1)

        for img, self.frame in ler_frames(caminho, self.largura):
            self.lidos += 1
            cinza = realce.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            n_frames += 1
            if anterior is None:
                K = matriz_camara(img.shape[1], img.shape[0], 90 if e_360(self.frame) else self.fov)
                self.K = K
                pose0 = (np.eye(3), np.zeros((3, 1)))
                guardar_kf(cinza, img, pose0)
                pistas.repor(cinza, 0)
                anterior = cinza
                continue

            pistas.seguir(anterior, cinza)
            anterior = cinza
            if len(pistas.pts) < 12:
                recomecar(cinza, img)
                continue

            if not iniciado:
                # espera até haver deslocação suficiente para medir profundidade
                paralaxe = paralaxe_sem_rotacao(pistas.ini, pistas.pts, K)
                melhor_paralaxe = max(melhor_paralaxe, paralaxe)
                desvio = np.median(np.linalg.norm(pistas.pts - pistas.ini, axis=1))
                if paralaxe < 0.4 and desvio > 0.1 * img.shape[1]:
                    # só rodou: atualiza a orientação, sem inventar deslocação
                    M = rotacao_entre(pistas.ini, pistas.pts, K)
                    R0, t0 = poses_kf[-1]
                    poses_kf[-1] = (M @ R0, M @ t0)
                    self.ceu.guardar(img, K, poses_kf[-1][0])
                    recomecar(cinza, img)
                    continue
                if paralaxe < 0.5 or np.median(np.linalg.norm(pistas.pts - pistas.ini, axis=1)) < 15:
                    continue
                E, m = cv2.findEssentialMat(pistas.ini, pistas.pts, K, cv2.RANSAC, 0.999, 1.0)
                if E is None or E.shape != (3, 3):
                    continue
                _, R, t, m = cv2.recoverPose(E, pistas.ini, pistas.pts, K, mask=m)
                origem = (np.eye(3), np.zeros((3, 1)))
                X, ok = triangular(K, origem, (R, t), pistas.ini, pistas.pts)
                ok &= m.ravel() > 0
                if ok.sum() < 60:
                    continue
                # encaixa o troço na última posição, com a mesma escala do anterior
                R0, t0 = poses_kf[-1]
                # usa o último passo com pontos suficientes para a escala ser fiável
                bom = next((k for k in range(len(nuvem) - 1, -1, -1) if len(nuvem[k]) > 500), None)
                if bom is not None:
                    Rb, tb = passos[bom][1]
                    antes = np.median(np.linalg.norm(nuvem[bom] - (-Rb.T @ tb).ravel(), axis=1))
                    razao = razao_escala(np.vstack([n for n in nuvem if len(n) > 500][-4:]), (R0, t0), K, pistas.ini[ok], X[ok, 2], cinza.shape)
                    t = t * (razao or antes / np.median(np.linalg.norm(X[ok], axis=1)))
                R, t = R @ R0, R @ t0 + t
                X, ok2 = triangular(K, (R0, t0), (R, t), pistas.ini, pistas.pts)
                ok &= ok2
                pistas.xyz[ok] = X[ok]
                iniciado = True
                guardar_kf(cinza, img, (R, t))
                pistas.repor(cinza, len(poses_kf) - 1)
                print(f"Reconstrução iniciada no frame {n_frames}")
                continue

            # posição da câmara a partir dos pontos 3D já conhecidos (PnP)
            com3d = np.flatnonzero(~np.isnan(pistas.xyz[:, 0]))
            ok = False
            if len(com3d) >= 12:
                ok, rvec, tvec, dentro = cv2.solvePnPRansac(
                    pistas.xyz[com3d], pistas.pts[com3d].astype(np.float64), K, None,
                    reprojectionError=2.0, iterationsCount=200, flags=cv2.SOLVEPNP_EPNP)
                ok = (ok and dentro is not None and len(dentro) >= 20
                      and len(dentro) >= 0.35 * len(com3d))
            if ok:
                # rejeita posições impossíveis (salto ou volta repentina)
                R1 = cv2.Rodrigues(rvec)[0]
                R0, t0 = poses_kf[-1]
                salto = np.linalg.norm(-R1.T @ tvec + R0.T @ t0)
                volta = np.degrees(np.arccos(np.clip((np.trace(R1 @ R0.T) - 1) / 2, -1, 1)))
                ok = volta < 30 and not (len(avancos) >= 3 and salto > 5 * np.median(avancos))
            if not ok:
                print(f"Perdi a posição da câmara no frame {n_frames}; recomeço a partir daqui.")
                recomecar(cinza, img)
                continue
            i = com3d[dentro.ravel()]
            rvec, tvec = cv2.solvePnPRefineLM(
                pistas.xyz[i], pistas.pts[i].astype(np.float64), K, None, rvec, tvec)
            pose = (cv2.Rodrigues(rvec)[0], tvec)

            andou = np.median(np.linalg.norm(
                cv2.projectPoints(pistas.xyz[i], *[cv2.Rodrigues(poses_kf[-1][0])[0], poses_kf[-1][1]], K, None)[0]
                .reshape(-1, 2) - pistas.pts[i], axis=1))
            # parado não cria passos; em movimento pequeno espera por mais deslocação
            if andou < 0.006 * img.shape[1] or (andou < 0.04 * img.shape[1] and len(i) > 200):
                continue

            # novo keyframe: remove falhas, triangula pontos novos
            avancos.append(float(np.linalg.norm(-pose[0].T @ pose[1] + poses_kf[-1][0].T @ poses_kf[-1][1])))
            del avancos[:-8]
            falhas = np.setdiff1d(com3d, i)
            novos = np.flatnonzero(np.isnan(pistas.xyz[:, 0]))
            for k in np.unique(pistas.kf[novos]):
                j = novos[pistas.kf[novos] == k]
                X, bom = triangular(K, poses_kf[k], pose, pistas.ini[j], pistas.pts[j])
                pistas.xyz[j[bom]] = X[bom]
            manter = np.ones(len(pistas.pts), bool)
            manter[falhas] = False
            pistas.filtrar(manter)
            guardar_kf(cinza, img, pose)
            pistas.repor(cinza, len(poses_kf) - 1)
            print(f"frame {n_frames}: keyframe {len(poses_kf)}, {passos[-1][0]} pontos novos")

        if n_frames == 0:
            raise ErroDeReconstrucao("O vídeo não tem frames legíveis.")
        if not iniciado:
            raise ErroDeReconstrucao(
                "Não foi possível medir profundidade "
                f"(paralaxe máxima: {melhor_paralaxe:.2f} graus).\n"
                "A câmara tem de se DESLOCAR (andar para o lado), não apenas rodar no mesmo sítio.")
