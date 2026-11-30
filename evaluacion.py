import unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from itertools import combinations
from scipy.stats import binomtest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, precision_recall_curve, average_precision_score, confusion_matrix, ConfusionMatrixDisplay, classification_report)
from modelos import referencia, sin_probabilidades
from preprocesamiento import semilla

figuras = 'img/'
resultados = 'resultados/'
remuestreos = 1000
confianza = 0.95
significancia = 0.05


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

def metricas_por_genero(modelos: dict[str, Pipeline], X: pd.DataFrame, y: np.ndarray, clases: list[str]) -> pd.DataFrame:
    """Calcula precisión, exhaustividad y F1 de cada género para cada modelo sobre el conjunto de prueba."""
    filas = {}

    for nombre, modelo in modelos.items():

        reporte = classification_report(y, modelo.predict(X), labels = range(len(clases)), target_names = clases, output_dict = True, zero_division = 0)

        for genero in clases: filas[(nombre, genero)] = {clave: reporte[genero][clave] for clave in ['precision', 'recall', 'f1-score']}

    tabla = pd.DataFrame.from_dict(filas, orient = 'index').rename(columns = {'f1-score': 'f1'})
    tabla.index.names = ['modelo', 'genero']

    return tabla

def graficar_roc_clases(nombre: str, modelo: Pipeline, X: pd.DataFrame, y: np.ndarray, clases: list[str], salida: Path) -> None:
    """Guarda una curva ROC uno contra el resto por cada género para un modelo sobre el conjunto de prueba."""
    binaria = label_binarize(y, classes = range(len(clases)))
    probabilidad = modelo.predict_proba(X)
    colores = plt.get_cmap('tab10')

    fig, eje = plt.subplots(figsize = (8, 6.5))

    for indice, genero in enumerate(clases):

        fpr, tpr, _ = roc_curve(binaria[:, indice], probabilidad[:, indice])
        auc = roc_auc_score(binaria[:, indice], probabilidad[:, indice])
        eje.plot(fpr, tpr, linewidth = 1.5, color = colores(indice), label = f'{genero} (AUC = {auc:.3f})')

    eje.plot([0, 1], [0, 1], color = 'gray', linestyle = '--', linewidth = 1, label = 'Azar')
    eje.set(title = f'Curvas ROC por género de {nombre} (prueba)', xlabel = 'Tasa de falsos positivos', ylabel = 'Tasa de verdaderos positivos')
    eje.legend(loc = 'lower right', fontsize = 9)
    eje.grid(alpha = 0.3)

    fig.tight_layout()
    salida.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(salida, dpi = 120)
    plt.close(fig)

def intervalos_bootstrap(modelos: dict[str, Pipeline], X: pd.DataFrame, y: np.ndarray, remuestreos: int = remuestreos, confianza: float = confianza, seed: int = semilla) -> pd.DataFrame:
    """Estima el intervalo de confianza del accuracy y el F1 macro en prueba remuestreando las pistas de prueba con reemplazo."""
    generador = np.random.default_rng(seed)
    muestras = [generador.integers(0, len(y), len(y)) for _ in range(remuestreos)]
    cola = (1 - confianza) / 2
    filas = {}

    for nombre, modelo in modelos.items():

        prediccion = modelo.predict(X)
        fila = {}

        for metrica, funcion in [('accuracy', accuracy_score), ('f1_macro', lambda real, estimada: f1_score(real, estimada, average = 'macro', zero_division = 0))]:

            valores = np.array([funcion(y[indices], prediccion[indices]) for indices in muestras])
            fila[metrica] = funcion(y, prediccion)
            fila[f'{metrica}_inferior'] = np.quantile(valores, cola)
            fila[f'{metrica}_superior'] = np.quantile(valores, 1 - cola)

        filas[nombre] = fila

    return pd.DataFrame.from_dict(filas, orient = 'index')

def holm(p: np.ndarray) -> np.ndarray:
    """Ajusta los valores p por comparaciones múltiples con el método de Holm-Bonferroni."""
    orden = np.argsort(p)
    ajustados = np.empty_like(p)
    acumulado = 0.0

    for posicion, indice in enumerate(orden):

        acumulado = max(acumulado, min(1.0, (len(p) - posicion) * p[indice]))
        ajustados[indice] = acumulado

    return ajustados

def mcnemar(modelos: dict[str, Pipeline], X: pd.DataFrame, y: np.ndarray, significancia: float = significancia) -> pd.DataFrame:
    """Compara cada par de modelos con la prueba exacta de McNemar sobre sus aciertos en prueba y ajusta los valores p con Holm."""
    aciertos = {nombre: modelo.predict(X) == y for nombre, modelo in modelos.items()}
    filas = []

    for primero, segundo in combinations(modelos, 2):

        solo_primero = int(np.sum(aciertos[primero] & ~aciertos[segundo]))
        solo_segundo = int(np.sum(~aciertos[primero] & aciertos[segundo]))
        discordantes = solo_primero + solo_segundo
        p = binomtest(min(solo_primero, solo_segundo), discordantes, 0.5).pvalue if discordantes else 1.0

        filas.append({'modelo_a': primero, 'modelo_b': segundo, 'solo_a_acierta': solo_primero, 'solo_b_acierta': solo_segundo, 'p': p})

    tabla = pd.DataFrame(filas, columns = ['modelo_a', 'modelo_b', 'solo_a_acierta', 'solo_b_acierta', 'p'])
    tabla['p_holm'] = holm(tabla['p'].to_numpy())
    tabla['significativo'] = tabla['p_holm'] < significancia

    return tabla

def comparar_validacion_prueba(modelos: dict[str, Pipeline], particion: dict[str, object]) -> pd.DataFrame:
    """Reentrena cada modelo solo con la división 'training' y compara su F1 macro en la división 'validation' y en la de prueba."""
    entrenamiento = particion['division'] == 'training'
    validacion = particion['division'] == 'validation'
    X, y = particion['X_train'], particion['y_train']
    filas = {}

    for nombre, modelo in modelos.items():

        copia = sin_probabilidades(modelo).fit(X.loc[entrenamiento], y[entrenamiento])
        f1_validacion = f1_score(y[validacion], copia.predict(X.loc[validacion]), average = 'macro')
        f1_prueba = f1_score(particion['y_test'], copia.predict(particion['X_test']), average = 'macro')

        filas[nombre] = {'f1_validacion_oficial': f1_validacion, 'f1_prueba': f1_prueba, 'diferencia': f1_validacion - f1_prueba}

    return pd.DataFrame.from_dict(filas, orient = 'index')

def evaluar(modelos: dict[str, Pipeline], particion: dict[str, object], clases: list[str], carpeta: str = figuras, destino: str = resultados) -> dict[str, pd.DataFrame]:
    """Calcula la tabla comparativa, las métricas por género, los intervalos, las pruebas de McNemar y la brecha entre validación y prueba, las guarda en CSV y genera las gráficas diagnósticas."""
    X, y = particion['X_test'], particion['y_test']
    clasificadores = {nombre: modelo for nombre, modelo in modelos.items() if nombre != referencia}

    tablas = {
        'metricas': tabla_comparativa(modelos, particion),
        'metricas_por_genero': metricas_por_genero(modelos, X, y, clases),
        'intervalos': intervalos_bootstrap(modelos, X, y),
        'mcnemar': mcnemar(clasificadores, X, y),
        'validacion_prueba': comparar_validacion_prueba(clasificadores, particion),
    }

    Path(destino).mkdir(parents = True, exist_ok = True)

    for nombre, tabla in tablas.items(): tabla.to_csv(Path(destino) / f'{nombre}.csv', float_format = '%.4f', index = nombre != 'mcnemar')

    for nombre, modelo in modelos.items():

        graficar_confusion(nombre, modelo, X, y, clases, Path(carpeta) / f'confusion_{nombre_archivo(nombre)}.png')
        graficar_roc_clases(nombre, modelo, X, y, clases, Path(carpeta) / f'roc_clases_{nombre_archivo(nombre)}.png')

    graficar_roc(modelos, X, y, Path(carpeta) / 'roc.png')
    graficar_precision_recall(modelos, X, y, Path(carpeta) / 'precision_recall.png')

    return tablas
