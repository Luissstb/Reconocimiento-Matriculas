import os
import time
import numpy as np
import cv2
from .utilidades import CARACTERES, ANGULOS, Funcion_CorrelacionEntreMatrices

RUTA_PLANTILLAS_DEFECTO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'templates', 'plantillas.npz')
PLANTILLAS_DEFECTO = np.load(RUTA_PLANTILLAS_DEFECTO, allow_pickle=True)['plantillas']

def funcion_reconoce_caracteres_matricula(IsegEtiq, numObjetos, contornos, plantillas=PLANTILLAS_DEFECTO, usar_todos_angulos=True):
    t_inicio = time.perf_counter()
    num_chars, num_angs = plantillas.shape
    indices_angulos = range(num_angs) if usar_todos_angulos else [num_angs // 2]

    caracteres_reconocidos = []
    angulos_detectados = []
    correlaciones_max = []
    matriz_correlaciones = np.full((numObjetos, num_chars, num_angs), -1.0, dtype=np.float64)

    for i in range(numObjetos):
        x, y, w, h = contornos[i]
        obj_bin = (IsegEtiq[y:y+h, x:x+w] == (i + 1)).astype(np.float64)

        mejor_corr = -2.0
        mejor_c = 0
        mejor_a = num_angs // 2

        for c in range(num_chars):
            for a in indices_angulos:
                plantilla = plantillas[c, a].astype(np.float64)
                ph, pw = plantilla.shape
                obj_redim = cv2.resize(obj_bin, (pw, ph), interpolation=cv2.INTER_NEAREST)
                corr = Funcion_CorrelacionEntreMatrices(obj_redim, plantilla)
                matriz_correlaciones[i, c, a] = corr
                if corr > mejor_corr:
                    mejor_corr = corr
                    mejor_c = c
                    mejor_a = a

        caracteres_reconocidos.append(CARACTERES[mejor_c])
        angulos_detectados.append(int(ANGULOS[mejor_a]))
        correlaciones_max.append(mejor_corr)

    prediccion = ''.join(caracteres_reconocidos)
    angulos = np.array(angulos_detectados, dtype=np.int32)
    datos = {
        'correlaciones_max': np.array(correlaciones_max, dtype=np.float64),
        'matriz_correlaciones': matriz_correlaciones,
        'tiempo_segundos': time.perf_counter() - t_inicio
    }
    return prediccion, angulos, datos