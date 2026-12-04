import numpy as np
import cv2
import matplotlib.pyplot as plt
from .utilidades import filtro_percentil, filtro_minimo, filtro_maximo, binarizar_otsu_float

def funcion_segmenta_placa(Ic_orig, flagFiguras=False):
    h_orig, w_orig = Ic_orig.shape[:2]
    w_red = 120
    h_red = max(1, int(round(h_orig * (w_red / float(w_orig)))))

    Ic_red = cv2.resize(Ic_orig, (w_red, h_red), interpolation=cv2.INTER_AREA)
    I = cv2.cvtColor(Ic_red, cv2.COLOR_RGB2GRAY).astype(np.float64)
    I_log = 100.0 + 20.0 * np.log(I + 1.0)

    kernel_prewitt = np.array([[-1.0, 0.0, 1.0],
                               [-1.0, 0.0, 1.0],
                               [-1.0, 0.0, 1.0]], dtype=np.float64) / 6.0

    grad_v = np.abs(cv2.filter2D(I_log, cv2.CV_64F, kernel_prewitt, borderType=cv2.BORDER_REFLECT))
    grad_p80 = filtro_percentil(grad_v, 3, 24, 80)
    bin_otsu = binarizar_otsu_float(grad_p80)
    bin_min = filtro_minimo(bin_otsu, 3, 24)

    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bin_min, connectivity=8)
    bin_filtrado = np.zeros_like(bin_min, dtype=np.uint8)
    etiquetas_validas = []
    for lbl in range(1, num_lbl):
        if stats[lbl, cv2.CC_STAT_AREA] > 300:
            bin_filtrado[labels == lbl] = 1
            etiquetas_validas.append(lbl)

    if len(etiquetas_validas) == 0 and num_lbl > 1:
        mejor_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        bin_filtrado[labels == mejor_lbl] = 1
        etiquetas_validas.append(mejor_lbl)

    IFM = filtro_maximo(I, 1, 9)
    mejor_cociente = np.inf
    lbl_placa = etiquetas_validas[0]
    for lbl in etiquetas_validas:
        mascara_reg = (labels == lbl)
        std_orig = float(np.std(I[mascara_reg]))
        std_filt = float(np.std(IFM[mascara_reg]))
        cociente = (std_filt / std_orig) if std_orig > 0.0 else np.inf
        if cociente < mejor_cociente:
            mejor_cociente = cociente
            lbl_placa = lbl

    bin_region_placa = (labels == lbl_placa).astype(np.uint8)
    bin_placa_dil = filtro_maximo(bin_region_placa, 3, 24)

    ys_placa = np.where(bin_placa_dil > 0)[0]
    fila_min = int(np.min(ys_placa))
    fila_max = int(np.max(ys_placa))
    fila_min_placa = max(0, fila_min - 3)
    fila_max_placa = min(h_red - 1, fila_max + 3)

    Ired = Ic_red[fila_min_placa:fila_max_placa + 1, :, 2].astype(np.float64)
    n_filas_red = Ired.shape[0]
    Ired_max = filtro_maximo(Ired, n_filas_red, 1)
    grad_vert_ired = np.abs(cv2.filter2D(Ired_max, cv2.CV_64F, kernel_prewitt, borderType=cv2.BORDER_REFLECT))
    grad_vert_min = filtro_minimo(grad_vert_ired, n_filas_red, 1)

    proy_horiz = np.mean(grad_vert_min, axis=0)
    proy_pad = np.pad(proy_horiz, pad_width=1, mode='reflect')
    proy_suav = (proy_pad[:-2] + proy_pad[1:-1] + proy_pad[2:]) / 3.0

    proy_sym = np.pad(proy_suav, pad_width=5, mode='symmetric')
    candidatos_picos = []
    for idx in range(5, 5 + len(proy_suav)):
        if (proy_sym[idx] >= proy_sym[idx - 1] and proy_sym[idx] > proy_sym[idx + 1]) or \
           (proy_sym[idx] > proy_sym[idx - 1] and proy_sym[idx] >= proy_sym[idx + 1]):
            candidatos_picos.append((idx - 5, float(proy_sym[idx])))

    candidatos_picos.sort(key=lambda x: x[1], reverse=True)
    picos_filtrados = []
    for pos, val in candidatos_picos:
        if all(abs(pos - p_pos) >= 4 for p_pos, _ in picos_filtrados):
            picos_filtrados.append((pos, val))

    picos_filtrados.sort(key=lambda x: x[1], reverse=True)
    if len(picos_filtrados) >= 2:
        umbral_sig = 0.5 * picos_filtrados[1][1]
        picos_sig = [pos for pos, val in picos_filtrados if val > umbral_sig]
    elif len(picos_filtrados) == 1:
        picos_sig = [picos_filtrados[0][0]]
    else:
        picos_sig = [0, w_red - 1]

    columna_min_placa = int(min(picos_sig))
    columna_max_placa = int(max(picos_sig))

    escala_y = h_orig / float(h_red)
    escala_x = w_orig / float(w_red)

    f_min_orig = max(0, int(round(fila_min_placa * escala_y)))
    f_max_orig = min(h_orig - 1, int(round((fila_max_placa + 1) * escala_y)) - 1)
    c_min_orig = max(0, int(round(columna_min_placa * escala_x)))
    c_max_orig = min(w_orig - 1, int(round((columna_max_placa + 1) * escala_x)) - 1)

    ancho_placa_orig = c_max_orig - c_min_orig + 1
    recorte_lateral = int(round(0.05 * ancho_placa_orig / 2.0))

    c_min_final = max(0, c_min_orig + recorte_lateral)
    c_max_final = min(w_orig - 1, c_max_orig - recorte_lateral)

    Ic_placa = Ic_orig[f_min_orig:f_max_orig + 1, c_min_final:c_max_final + 1].copy()

    if flagFiguras:
        fig, axes = plt.subplots(2, 3, figsize=(14, 7))
        axes[0, 0].imshow(Ic_orig)
        axes[0, 0].set_title('Imagen Original')
        axes[0, 0].axis('off')
        axes[0, 1].imshow(I_log, cmap='gray', vmin=0, vmax=255)
        axes[0, 1].set_title('Imagen Logaritmica')
        axes[0, 1].axis('off')
        axes[0, 2].imshow(bin_placa_dil, cmap='gray')
        axes[0, 2].set_title('Region Placa Dilatada')
        axes[0, 2].axis('off')
        axes[1, 0].imshow(grad_vert_min, cmap='gray')
        axes[1, 0].set_title('Bordes Verticales Filtrados')
        axes[1, 0].axis('off')
        axes[1, 1].plot(proy_suav)
        axes[1, 1].plot(picos_sig, proy_suav[picos_sig], 'r*')
        axes[1, 1].set_title('Proyecciones y Maximos Significativos')
        axes[1, 2].imshow(Ic_placa)
        axes[1, 2].set_title('Placa Segmentada')
        axes[1, 2].axis('off')
        plt.tight_layout()
        plt.show()

    return Ic_placa