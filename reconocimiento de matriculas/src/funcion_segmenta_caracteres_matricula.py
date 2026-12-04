import numpy as np
import cv2
import matplotlib.pyplot as plt
from .utilidades import ajustar_kernel, binarizar_correccion_iluminacion

def funcion_segmenta_caracteres_matricula(Ic_placa, flagFiguras=False):
    if Ic_placa.ndim == 3:
        canal_rojo = Ic_placa[:, :, 0].copy()
    else:
        canal_rojo = Ic_placa.copy()

    h, w = canal_rojo.shape
    kh_g, kw_g = ajustar_kernel(9, 9, h, w)
    kh_d, kw_d = ajustar_kernel(5, 5, h, w)

    img_gauss = cv2.GaussianBlur(canal_rojo, (kw_g, kh_g), 0)
    se_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (kw_d, kh_d))
    img_dil = cv2.dilate(img_gauss, se_dil)

    img_bin, img_corr = binarizar_correccion_iluminacion(img_dil)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(img_bin, connectivity=8)

    y_centro = h // 2
    y_ini = max(0, y_centro - 1)
    y_fin = min(h, y_centro + 2)

    candidatos = []
    for lbl in range(1, num_labels):
        bx = stats[lbl, cv2.CC_STAT_LEFT]
        by = stats[lbl, cv2.CC_STAT_TOP]
        bw = stats[lbl, cv2.CC_STAT_WIDTH]
        bh = stats[lbl, cv2.CC_STAT_HEIGHT]
        area = stats[lbl, cv2.CC_STAT_AREA]

        toca_centro = np.any(labels[y_ini:y_fin, :] == lbl)
        if not toca_centro:
            continue
        if bh < 0.30 * h or area < 0.004 * h * w:
            continue
        candidatos.append((bx, by, bw, bh, area, lbl))

    candidatos.sort(key=lambda item: item[0])

    if len(candidatos) > 0:
        areas = np.array([c[4] for c in candidatos], dtype=np.float64)
        area_mediana = np.median(areas)
        candidatos = [c for c in candidatos if c[4] >= 0.22 * area_mediana]

    if len(candidatos) > 1:
        bx0, by0, bw0, bh0, area0, _ = candidatos[0]
        solidez0 = area0 / float(max(1, bw0 * bh0))
        es_azul = False
        if Ic_placa.ndim == 3:
            recorte_rgb = Ic_placa[by0:by0+bh0, bx0:bx0+bw0].astype(np.float32)
            diff_br = float(np.mean(recorte_rgb[:, :, 2] - recorte_rgb[:, :, 0]))
            es_azul = diff_br > 20.0
        es_logo_ue = es_azul or (solidez0 > 0.72) or (bh0 > 0.85 * h) or (len(candidatos) >= 8)
        if es_logo_ue:
            candidatos = candidatos[1:]

    mascaras_objetos = []
    if len(candidatos) > 0:
        anchos = np.array([c[2] for c in candidatos], dtype=np.float64)
        ancho_mediano = np.median(anchos)

        for bx, by, bw, bh, area, lbl in candidatos:
            sub_mask = (labels[by:by+bh, bx:bx+bw] == lbl).astype(np.uint8)
            if bw > 1.45 * ancho_mediano and bw > 0.90 * bh:
                proy_v = np.sum(sub_mask, axis=0)
                c_ini = bw // 3
                c_fin = max(c_ini + 1, (2 * bw) // 3)
                corte = c_ini + int(np.argmin(proy_v[c_ini:c_fin]))

                m1 = np.zeros((h, w), dtype=np.uint8)
                m2 = np.zeros((h, w), dtype=np.uint8)
                m1[by:by+bh, bx:bx+corte] = sub_mask[:, :corte]
                m2[by:by+bh, bx+corte:bx+bw] = sub_mask[:, corte:]
                mascaras_objetos.append(m1)
                mascaras_objetos.append(m2)
            else:
                m = np.zeros((h, w), dtype=np.uint8)
                m[by:by+bh, bx:bx+bw] = sub_mask
                mascaras_objetos.append(m)

    _, img_corr_sin_dil = binarizar_correccion_iluminacion(img_gauss)
    kh_c, kw_c = ajustar_kernel(3, 3, h, w)
    se_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw_c, kh_c))

    IsegEtiq = np.zeros((h, w), dtype=np.int32)
    centroides_lista = []
    contornos_lista = []

    etiqueta_actual = 1
    for m_obj in mascaras_objetos:
        ys, xs = np.where(m_obj > 0)
        if len(xs) == 0:
            continue
        x0, x1 = int(np.min(xs)), int(np.max(xs)) + 1
        y0, y1 = int(np.min(ys)), int(np.max(ys)) + 1

        recorte_guia_base = m_obj[y0:y1, x0:x1]
        recorte_ref = img_corr_sin_dil[y0:y1, x0:x1]
        recorte_guia = cv2.dilate(recorte_guia_base, se_close)
        recorte_final = ((recorte_ref & recorte_guia) | recorte_guia_base).astype(np.uint8)
        recorte_final = cv2.morphologyEx(recorte_final, cv2.MORPH_CLOSE, se_close)

        m_limpia = np.zeros((h, w), dtype=np.uint8)
        m_limpia[y0:y1, x0:x1] = recorte_final
        ys_f, xs_f = np.where(m_limpia > 0)
        if len(xs_f) == 0:
            continue

        fx0, fx1 = int(np.min(xs_f)), int(np.max(xs_f))
        fy0, fy1 = int(np.min(ys_f)), int(np.max(ys_f))
        fw = fx1 - fx0 + 1
        fh = fy1 - fy0 + 1
        cx = float(np.mean(xs_f))
        cy = float(np.mean(ys_f))

        IsegEtiq[m_limpia > 0] = etiqueta_actual
        centroides_lista.append([cx, cy])
        contornos_lista.append([fx0, fy0, fw, fh])
        etiqueta_actual += 1

    numObjetos = etiqueta_actual - 1
    centroides = np.array(centroides_lista, dtype=np.float64) if numObjetos > 0 else np.empty((0, 2), dtype=np.float64)
    contornos = np.array(contornos_lista, dtype=np.int32) if numObjetos > 0 else np.empty((0, 4), dtype=np.int32)

    if flagFiguras:
        fig, axes = plt.subplots(4, 1, figsize=(10, 8))
        axes[0].imshow(canal_rojo, cmap='gray')
        axes[0].set_title('Componente Roja')
        axes[1].imshow(img_corr, cmap='gray')
        axes[1].set_title('Correccion de Iluminacion')
        axes[2].imshow(img_bin, cmap='gray')
        axes[2].set_title('Imagen Binarizada')
        axes[3].imshow(IsegEtiq, cmap='nipy_spectral')
        axes[3].set_title('Caracteres Segmentados Etiquetados')
        for ax in axes:
            ax.axis('off')
        plt.tight_layout()
        plt.show()

    return IsegEtiq, numObjetos, centroides, contornos