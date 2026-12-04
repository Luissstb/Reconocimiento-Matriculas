import os
import glob
import time
import numpy as np
import cv2
from .utilidades import CARACTERES, ajustar_kernel, binarizar_local_con_std, binarizar_correccion_iluminacion
from .funcion_segmenta_placa import funcion_segmenta_placa
from .funcion_segmenta_caracteres_matricula import funcion_segmenta_caracteres_matricula
from .funcion_reconoce_caracteres_matricula import funcion_reconoce_caracteres_matricula, PLANTILLAS_DEFECTO

def es_matricula_valida(texto):
    num_digitos = sum(ch.isdigit() for ch in texto)
    num_letras = sum(ch.isalpha() for ch in texto)
    return len(texto) >= 6 and num_digitos >= 3 and num_letras >= 2

def cargar_etiquetas_txt(ruta_txt):
    mapa_listas = {}
    lista_ordenada = []
    if not os.path.exists(ruta_txt):
        return mapa_listas, lista_ordenada
    with open(ruta_txt, 'r', encoding='utf-8', errors='ignore') as f:
        for linea in f:
            linea_limpia = linea.strip()
            if not linea_limpia:
                continue
            for sep in [':', ';', ',', '=', '\t']:
                linea_limpia = linea_limpia.replace(sep, ' ')
            partes = [p for p in linea_limpia.split() if p]
            es_clave_archivo = (
                len(partes) >= 2 and (
                    '.' in partes[0] or '/' in partes[0] or '\\' in partes[0] or
                    (len(partes[0]) <= 3 and partes[0].isdigit())
                )
            )
            if es_clave_archivo:
                clave = os.path.splitext(os.path.basename(partes[0]))[0].lower()
                valor = ''.join([ch for ch in ''.join(partes[1:]).upper() if ch in CARACTERES])
                if es_matricula_valida(valor):
                    mapa_listas.setdefault(clave, []).append(valor)
            else:
                valor = ''.join([ch for ch in ''.join(partes).upper() if ch in CARACTERES])
                if es_matricula_valida(valor):
                    lista_ordenada.append(valor)
    return mapa_listas, lista_ordenada

def obtener_etiqueta_real(ruta_archivo, mapa_etiquetas, lista_etiquetas, indice_global=None, ocurrencia_clave=0, permitir_lista_global=True):
    clave = os.path.splitext(os.path.basename(ruta_archivo))[0].lower()
    if clave in mapa_etiquetas and ocurrencia_clave < len(mapa_etiquetas[clave]):
        return mapa_etiquetas[clave][ocurrencia_clave]
    if permitir_lista_global and indice_global is not None and indice_global < len(lista_etiquetas):
        return lista_etiquetas[indice_global]
    return ''

def evaluar_conjunto(ruta_carpeta, ruta_txt, usar_todos_angulos=True, segmentar_placa=False, offset_lista=0, ocurrencia_clave=0, permitir_lista_global=True):
    mapa_etiquetas, lista_etiquetas = cargar_etiquetas_txt(ruta_txt)
    rutas = sorted(glob.glob(os.path.join(ruta_carpeta, '*.*')))
    total_matriculas = 0
    matriculas_evaluadas_gt = 0
    matriculas_exactas = 0
    total_caracteres = 0
    caracteres_acertados = 0
    tiempos_placa = []
    tiempos_seg = []
    tiempos_rec = []
    predicciones_lista = []
    errores_detalle = []

    idx_valido = 0
    for ruta in rutas:
        img_bgr = cv2.imread(ruta)
        if img_bgr is None:
            continue

        etiqueta_real = obtener_etiqueta_real(
            ruta,
            mapa_etiquetas,
            lista_etiquetas,
            indice_global=offset_lista + idx_valido,
            ocurrencia_clave=ocurrencia_clave,
            permitir_lista_global=permitir_lista_global
        )
        idx_valido += 1
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if segmentar_placa:
            tp0 = time.perf_counter()
            Ic_placa = funcion_segmenta_placa(img_rgb, False)
            tiempos_placa.append(time.perf_counter() - tp0)
        else:
            Ic_placa = img_rgb

        t0 = time.perf_counter()
        IsegEtiq, numObjetos, centroides, contornos = funcion_segmenta_caracteres_matricula(Ic_placa, False)
        tiempos_seg.append(time.perf_counter() - t0)

        prediccion, angulos, datos = funcion_reconoce_caracteres_matricula(
            IsegEtiq, numObjetos, contornos, PLANTILLAS_DEFECTO, usar_todos_angulos=usar_todos_angulos
        )
        tiempos_rec.append(datos['tiempo_segundos'])

        total_matriculas += 1
        predicciones_lista.append((os.path.basename(ruta), prediccion))

        if len(etiqueta_real) > 0:
            matriculas_evaluadas_gt += 1
            if prediccion == etiqueta_real:
                matriculas_exactas += 1
            else:
                errores_detalle.append((os.path.basename(ruta), etiqueta_real, prediccion))

            n_comp = min(len(etiqueta_real), len(prediccion))
            total_caracteres += len(etiqueta_real)
            for k in range(n_comp):
                if etiqueta_real[k] == prediccion[k]:
                    caracteres_acertados += 1

    return {
        'matriculas_total': total_matriculas,
        'matriculas_con_etiqueta': matriculas_evaluadas_gt,
        'matriculas_exactas': matriculas_exactas,
        'tasa_acierto_matriculas': (matriculas_exactas / matriculas_evaluadas_gt * 100.0) if matriculas_evaluadas_gt > 0 else None,
        'caracteres_total': total_caracteres,
        'caracteres_acertados': caracteres_acertados,
        'tasa_acierto_caracteres': (caracteres_acertados / total_caracteres * 100.0) if total_caracteres > 0 else None,
        'tiempo_medio_placa': float(np.mean(tiempos_placa)) if tiempos_placa else 0.0,
        'tiempo_medio_seg': float(np.mean(tiempos_seg)) if tiempos_seg else 0.0,
        'tiempo_medio_rec': float(np.mean(tiempos_rec)) if tiempos_rec else 0.0,
        'predicciones': predicciones_lista,
        'errores': errores_detalle
    }

def comparar_binarizacion_training(ruta_training):
    rutas = sorted(glob.glob(os.path.join(ruta_training, '*.*')))
    resultados = []
    for ruta in rutas:
        img_bgr = cv2.imread(ruta)
        if img_bgr is None:
            continue
        Ic = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        r = Ic[:, :, 0]
        h, w = r.shape
        kh_g, kw_g = ajustar_kernel(9, 9, h, w)
        kh_d, kw_d = ajustar_kernel(5, 5, h, w)
        r_f = cv2.dilate(cv2.GaussianBlur(r, (kw_g, kh_g), 0), cv2.getStructuringElement(cv2.MORPH_RECT, (kw_d, kh_d)))
        b_local = binarizar_local_con_std(r_f)
        b_ilum, _ = binarizar_correccion_iluminacion(r_f)
        n_loc, _, _, _ = cv2.connectedComponentsWithStats(b_local)
        n_ilu, _, _, _ = cv2.connectedComponentsWithStats(b_ilum)
        resultados.append((os.path.basename(ruta), n_loc - 1, n_ilu - 1))
    return resultados