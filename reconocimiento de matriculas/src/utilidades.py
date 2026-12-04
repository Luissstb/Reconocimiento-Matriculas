import numpy as np
import cv2

CARACTERES = '0123456789ABCDFGHKLNRSTXYZ'
ANGULOS = np.array([-9, -6, -3, 0, 3, 6, 9])

def filtro_percentil(img, kh, kw, percentil):
    ph = kh // 2
    pw = kw // 2
    pad_top = ph
    pad_bottom = kh - 1 - ph
    pad_left = pw
    pad_right = kw - 1 - pw
    img_pad = np.pad(img, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='reflect')
    ventanas = np.lib.stride_tricks.sliding_window_view(img_pad, (kh, kw))
    return np.percentile(ventanas, percentil, axis=(-2, -1))

def filtro_minimo(img, kh, kw):
    ph = kh // 2
    pw = kw // 2
    pad_top = ph
    pad_bottom = kh - 1 - ph
    pad_left = pw
    pad_right = kw - 1 - pw
    img_pad = np.pad(img, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='reflect')
    ventanas = np.lib.stride_tricks.sliding_window_view(img_pad, (kh, kw))
    return np.min(ventanas, axis=(-2, -1))

def filtro_maximo(img, kh, kw):
    ph = kh // 2
    pw = kw // 2
    pad_top = ph
    pad_bottom = kh - 1 - ph
    pad_left = pw
    pad_right = kw - 1 - pw
    img_pad = np.pad(img, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='reflect')
    ventanas = np.lib.stride_tricks.sliding_window_view(img_pad, (kh, kw))
    return np.max(ventanas, axis=(-2, -1))

def binarizar_otsu_float(mat):
    m_min = float(np.min(mat))
    m_max = float(np.max(mat))
    if m_max <= m_min:
        return np.zeros_like(mat, dtype=np.uint8)
    mat_u8 = np.round((mat - m_min) / (m_max - m_min) * 255.0).astype(np.uint8)
    _, bin_img = cv2.threshold(mat_u8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bin_img.astype(np.uint8)

def ajustar_kernel(base_h, base_w, img_h, img_w):
    kh = max(1, int(round(base_h * img_h / 175.0)))
    kw = max(1, int(round(base_w * img_w / 1092.0)))
    if kh % 2 == 0:
        kh += 1
    if kw % 2 == 0:
        kw += 1
    return kh, kw

def binarizar_local_con_std(img_filt):
    h, w = img_filt.shape
    kh, kw = ajustar_kernel(35, 35, h, w)
    img_f = img_filt.astype(np.float32)
    media_local = cv2.blur(img_f, (kw, kh))
    media_cuad = cv2.blur(img_f ** 2, (kw, kh))
    var_local = np.maximum(0.0, media_cuad - media_local ** 2)
    std_local = np.sqrt(var_local)
    mask_local = img_f < (media_local - 12.0)
    mask_std = std_local > 10.0
    return (mask_local & mask_std).astype(np.uint8)

def binarizar_correccion_iluminacion(img_filt):
    h, w = img_filt.shape
    kh, kw = ajustar_kernel(45, 45, h, w)
    se_fondo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kh))
    fondo = cv2.morphologyEx(img_filt, cv2.MORPH_CLOSE, se_fondo)
    img_corr = np.clip((img_filt.astype(np.float32) / (fondo.astype(np.float32) + 1e-5)) * 255.0, 0, 255).astype(np.uint8)
    _, bin_otsu = cv2.threshold(img_corr, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bin_otsu.astype(np.uint8), img_corr

def Funcion_CorrelacionEntreMatrices(Matriz1, Matriz2):
    m1 = Matriz1.astype(np.float64)
    m2 = Matriz2.astype(np.float64)
    diff1 = m1 - np.mean(m1)
    diff2 = m2 - np.mean(m2)
    numerador = np.sum(diff1 * diff2)
    denominador = np.sqrt(np.sum(diff1 ** 2) * np.sum(diff2 ** 2))
    if denominador == 0.0:
        return 0.0
    return float(numerador / denominador)