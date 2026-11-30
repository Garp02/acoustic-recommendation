import unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, precision_recall_curve, average_precision_score, confusion_matrix, ConfusionMatrixDisplay)

figuras = 'img/'
resultados = 'resultados/'


def metricas(modelo: Pipeline, X: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    """Calcula exactitud, precisión, exhaustividad y F1 macro y ponderados, y AUC-ROC uno contra el resto."""
    prediccion = modelo.predict(X)
    probabilidad = modelo.predict_proba(X)

    resultado = {'accuracy': accuracy_score(y, prediccion)}

    for promedio in ['macro', 'weighted']:

        resultado[f'precision_{promedio}'] = precision_score(y, prediccion, average = promedio, zero_division = 0)
        resultado[f'recall_{promedio}'] = recall_score(y, prediccion, average = promedio, zero_division = 0)
        resultado[f'f1_{promedio}'] = f1_score(y, prediccion, average = promedio, zero_division = 0)

    resultado['auc_roc_ovr_macro'] = roc_auc_score(y, probabilidad, multi_class = 'ovr', average = 'macro')

    return resultado

def tabla_comparativa(modelos: dict[str, Pipeline], particion: dict[str, object]) -> pd.DataFrame:
    """Reúne las métricas de cada modelo en entrenamiento y prueba en una sola tabla."""
    filas = {}

    for nombre, modelo in modelos.items():

        filas[(nombre, 'entrenamiento')] = metricas(modelo, particion['X_train'], particion['y_train'])
        filas[(nombre, 'prueba')] = metricas(modelo, particion['X_test'], particion['y_test'])

    tabla = pd.DataFrame.from_dict(filas, orient = 'index')
    tabla.index.names = ['modelo', 'conjunto']

    return tabla

def nombre_archivo(nombre: str) -> str:
    """Convierte el nombre de un modelo en un nombre de archivo sin acentos, espacios ni símbolos."""
    plano = unicodedata.normalize('NFKD', nombre).encode('ascii', 'ignore').decode()

    limpio = ''.join(c if c.isalnum() else ' ' for c in plano.lower())

    return '_'.join(limpio.split())

def graficar_confusion(nombre: str, modelo: Pipeline, X: pd.DataFrame, y: np.ndarray, clases: list[str], salida: Path) -> None:
    """Guarda la matriz de confusión normalizada por fila de un modelo sobre el conjunto de prueba."""
    matriz = confusion_matrix(y, modelo.predict(X), normalize = 'true')

    fig, eje = plt.subplots(figsize = (8, 7))
    ConfusionMatrixDisplay(matriz, display_labels = clases).plot(ax = eje, cmap = 'Blues', values_format = '.2f', colorbar = False, xticks_rotation = 45)
    eje.set(title = f'Matriz de confusión normalizada de {nombre} (prueba)', xlabel = 'Género predicho', ylabel = 'Género real')

    fig.tight_layout()
    salida.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(salida, dpi = 120)
    plt.close(fig)

def graficar_roc(modelos: dict[str, Pipeline], X: pd.DataFrame, y: np.ndarray, salida: Path) -> None:
    """Guarda las curvas ROC con promedio micro de todos los modelos sobre el conjunto de prueba."""
    binaria = label_binarize(y, classes = np.unique(y))

    fig, eje = plt.subplots(figsize = (8, 6.5))

    for nombre, modelo in modelos.items():

        probabilidad = modelo.predict_proba(X)
        fpr, tpr, _ = roc_curve(binaria.ravel(), probabilidad.ravel())
        auc = roc_auc_score(binaria, probabilidad, average = 'micro')
        eje.plot(fpr, tpr, linewidth = 1.5, label = f'{nombre} (AUC = {auc:.3f})')

    eje.plot([0, 1], [0, 1], color = 'gray', linestyle = '--', linewidth = 1, label = 'Azar')
    eje.set(title = 'Curvas ROC con promedio micro (prueba)', xlabel = 'Tasa de falsos positivos', ylabel = 'Tasa de verdaderos positivos')
    eje.legend(loc = 'lower right', fontsize = 9)
    eje.grid(alpha = 0.3)

    fig.tight_layout()
    salida.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(salida, dpi = 120)
    plt.close(fig)

def graficar_precision_recall(modelos: dict[str, Pipeline], X: pd.DataFrame, y: np.ndarray, salida: Path) -> None:
    """Guarda las curvas Precision-Recall con promedio micro de todos los modelos sobre el conjunto de prueba."""
    binaria = label_binarize(y, classes = np.unique(y))

    fig, eje = plt.subplots(figsize = (8, 6.5))

    for nombre, modelo in modelos.items():

        probabilidad = modelo.predict_proba(X)
        precision, recall, _ = precision_recall_curve(binaria.ravel(), probabilidad.ravel())
        ap = average_precision_score(binaria, probabilidad, average = 'micro')
        eje.plot(recall, precision, linewidth = 1.5, label = f'{nombre} (AP = {ap:.3f})')

    eje.axhline(1 / binaria.shape[1], color = 'gray', linestyle = '--', linewidth = 1, label = 'Azar')
    eje.set(title = 'Curvas Precision-Recall con promedio micro (prueba)', xlabel = 'Exhaustividad (recall)', ylabel = 'Precisión')
    eje.legend(loc = 'upper right', fontsize = 9)
    eje.grid(alpha = 0.3)

    fig.tight_layout()
    salida.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(salida, dpi = 120)
    plt.close(fig)

def evaluar(modelos: dict[str, Pipeline], particion: dict[str, object], clases: list[str], carpeta: str = figuras, destino: str = resultados) -> pd.DataFrame:
    """Calcula la tabla comparativa, la guarda en CSV y genera las gráficas diagnósticas."""
    tabla = tabla_comparativa(modelos, particion)
    Path(destino).mkdir(parents = True, exist_ok = True)
    tabla.to_csv(Path(destino) / 'metricas.csv', float_format = '%.4f')

    for nombre, modelo in modelos.items(): graficar_confusion(nombre, modelo, particion['X_test'], particion['y_test'], clases, Path(carpeta) / f'confusion_{nombre_archivo(nombre)}.png')

    graficar_roc(modelos, particion['X_test'], particion['y_test'], Path(carpeta) / 'roc.png')
    graficar_precision_recall(modelos, particion['X_test'], particion['y_test'], Path(carpeta) / 'precision_recall.png')

    return tabla
