import matplotlib.pyplot as plt

def representa_resultados_segmentacion_reconocimiento(Ic_placa, prediccion, centroides, contornos):
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.imshow(Ic_placa)

    for i in range(len(contornos)):
        x, y, w, h = contornos[i]
        cx, cy = centroides[i]
        rect = plt.Rectangle((x, y), w, h, fill=False, edgecolor='red', linewidth=2)
        ax.add_patch(rect)
        ax.plot(cx, cy, 'r*', markersize=7)

    ax.set_title(prediccion, fontsize=16, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    plt.show()