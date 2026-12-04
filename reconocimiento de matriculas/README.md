# Automatic License Plate Recognition (Classical Computer Vision)

End-to-end license plate localization, character segmentation, and multi-angle normalized 2D cross-correlation recognition implemented in Python using NumPy, OpenCV, and Matplotlib.

## Pipeline Overview

1. **Plate Localization (`src/funcion_segmenta_placa.py`)**: Logarithmic dynamic range compression, horizontal Prewitt gradient magnitude, percentile order filtering, Otsu thresholding, local standard deviation ratio selection, and vertical projection peak analysis.
2. **Character Segmentation (`src/funcion_segmenta_caracteres_matricula.py`)**: Red-channel extraction, resolution-adaptive Gaussian and morphological filtering, illumination correction via morphological closing background division, connected-component filtering, EU strip removal, and stroke restoration.
3. **Character Recognition (`src/funcion_reconoce_caracteres_matricula.py`)**: Normalized 2D cross-correlation template matching across 26 alphanumeric characters and 7 rotation angles (`-9°` to `+9°`).

![Plate Localization](assets/01_plate_localization.png)
![Character Segmentation](assets/02_character_segmentation.png)
![Final Recognition](assets/03_final_recognition.png)

## Quantitative Results

| Dataset | Orientation Mode | Exact Plate Accuracy | Character Accuracy | Avg. Processing Time |
| :--- | :--- | :---: | :---: | :---: |
| **Training (5 plates)** | 7 angles (`-9°` to `+9°`) | **100.0 %** (5/5) | **100.0 %** (34/34) | ~70.6 ms |
| **Training (5 plates)** | Single angle (`0°`) | 60.0 % (3/5) | 94.12 % (32/34) | ~29.9 ms |
| **Test (20 plates)** | 7 angles (`-9°` to `+9°`) | **100.0 %** (20/20) | **100.0 %** (135/135) | ~71.4 ms |
| **Test (20 plates)** | Single angle (`0°`) | 95.0 % (19/20) | 99.26 % (134/135) | ~32.8 ms |
| **Full Vehicle Images (20)** | Full pipeline (7 angles) | **100.0 %** (in-vocab) | **100.0 %** (in-vocab) | ~88.1 ms |

## Usage

```bash
pip install -r requirements.txt
jupyter notebook notebooks/demo_pipeline.ipynb
```
