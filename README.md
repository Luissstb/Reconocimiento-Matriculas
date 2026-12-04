# Reconocimiento Automático de Matrículas (ANPR) — Visión por Computador Clásica

Pipeline completo *end-to-end* desarrollado en Python (**OpenCV**, **NumPy** y **Matplotlib**) para localizar placas de matrícula en imágenes reales de vehículos, segmentar sus caracteres bajo condiciones adversas de iluminación y reconocerlos mediante correlación cruzada 2D normalizada multi-ángulo, sin necesidad de *deep learning*.

## Demostración Visual del Pipeline

### 1. Localización y Recorte de la Placa
![Localización de la placa](<img width="1390" height="692" alt="01_plate_localization" src="https://github.com/user-attachments/assets/46aa41b3-0d5e-4120-9649-f63c71d243e4" />
)

### 2. Corrección de Iluminación y Segmentación de Caracteres
![Segmentación de caracteres](<img width="808" height="790" alt="02_character_segmentation" src="https://github.com/user-attachments/assets/72382fff-f4b1-4fdd-afc9-cd0e7e8edc30" />
)

### 3. Reconocimiento Multi-Ángulo y Bounding Boxes
![Reconocimiento final](<img width="990" height="241" alt="03_final_recognition" src="https://github.com/user-attachments/assets/637fa7e0-559a-4a86-b951-53f6386311c6" />
)

## Arquitectura y Metodología

1. **Detección de Placa (`src/funcion_segmenta_placa.py`)**: Compresión de rango dinámico logarítmica ($I_{log} = 100 + 20\log(I + 1)$), magnitud de gradiente horizontal de Prewitt ($1/6$), filtrado de orden (percentil 80), umbralización global de Otsu, selección de candidata por menor cociente de desviaciones típicas ($\sigma_{IFM}/\sigma_I$) y delimitación lateral mediante picos de proyecciones verticales suavizadas.
2. **Segmentación de Caracteres (`src/funcion_segmenta_caracteres_matricula.py`)**: Extracción de la componente roja, filtrado gaussiano y morfológico adaptativo a la resolución, corrección de iluminación por división frente a cierre morfológico (robusta ante sombras fuertes y suciedad), filtrado de componentes en la línea media, descarte automático de la banda azul de la UE y recuperación del grosor real del trazo.
3. **Reconocimiento por Correlación (`src/funcion_reconoce_caracteres_matricula.py`)**: Ajuste de plantillas (*template matching*) mediante correlación bidimensional normalizada sobre 26 caracteres alfanuméricos evaluados en 7 ángulos de rotación (`-9°` a `+9°`).

## Resultados Cuantitativos

| Conjunto de Datos | Modo de Orientación | Precisión por Matrícula | Precisión por Carácter | Tiempo Medio / Imagen |
| :--- | :--- | :---: | :---: | :---: |
| **Training (5 placas)** | 7 ángulos (`-9°` a `+9°`) | **100,0 %** (5/5) | **100,0 %** (34/34) | ~70,6 ms |
| **Training (5 placas)** | Solo `0°` | 60,0 % (3/5) | 94,12 % (32/34) | ~29,9 ms |
| **Test (20 placas)** | 7 ángulos (`-9°` a `+9°`) | **100,0 %** (20/20) | **100,0 %** (135/135) | ~71,4 ms |
| **Test (20 placas)** | Solo `0°` | 95,0 % (19/20) | 99,26 % (134/135) | ~32,8 ms |
| **Vehículos Completos (20)** | Pipeline completo (7 ángulos) | **100,0 %** (en alfabeto) | **100,0 %** (en alfabeto) | ~88,1 ms |

## Estructura del Repositorio y Ejecución

* `src/`: Módulos independientes de localización, segmentación, reconocimiento, visualización y evaluación.
* `notebooks/demo_pipeline.ipynb`: Notebook interactivo con la ejecución completa y análisis comparativo.
* `data/`: Plantillas (`templates/`), conjuntos de entrenamiento/test y escenas completas de vehículos (`vehicles_full/`).
* `assets/`: Capturas visuales de las etapas del procesamiento.

```bash
pip install -r requirements.txt
jupyter notebook notebooks/demo_pipeline.ipynb
```
