import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import learning_curve
from evaluacion import nombre_archivo
from preprocesamiento import semilla, validacion_cruzada

metrica = 'f1_macro'
tamanos = np.linspace(0.1, 1.0, 5)
rondas = 10
brecha_maxima = 0.10
minimo_entrenamiento = 0.70
nucleos = -1
figuras = 'img/'
resultados = 'resultados/'


def sin_probabilidades(modelo: Pipeline) -> Pipeline:
    """Clona el modelo y desactiva las probabilidades de la SVM, que no hacen falta para predecir y multiplican el tiempo."""
    copia = clone(modelo)

    if 'clasificador__probability' in copia.get_params(): copia.set_params(clasificador__probability = False)

    return copia

def curva_aprendizaje(modelo: Pipeline, particion: dict[str, object], seed: int = semilla) -> dict[str, np.ndarray]:
    """Mide el F1 macro en entrenamiento y validación cruzada al crecer el tamaño del conjunto de entrenamiento."""
    tamano, entrenamiento, validacion = learning_curve(
        sin_probabilidades(modelo), particion['X_train'], particion['y_train'], groups = particion['grupos'],
        train_sizes = tamanos, cv = validacion_cruzada(seed = seed), scoring = metrica,
        n_jobs = nucleos, shuffle = True, random_state = seed,
    )

    return {'tamano': tamano, 'entrenamiento': entrenamiento, 'validacion': validacion}

def graficar_curva(nombre: str, curva: dict[str, np.ndarray], salida: Path) -> None:
    """Guarda la curva de aprendizaje de un modelo con la media y una desviación estándar de cada pliegue."""
    fig, eje = plt.subplots(figsize = (8, 5.5))

    for clave, etiqueta, color in [('entrenamiento', 'Entrenamiento', 'steelblue'), ('validacion', 'Validación cruzada', 'crimson')]:

        media, desviacion = curva[clave].mean(axis = 1), curva[clave].std(axis = 1)
        eje.plot(curva['tamano'], media, marker = 'o', color = color, label = etiqueta)
        eje.fill_between(curva['tamano'], media - desviacion, media + desviacion, color = color, alpha = 0.15)

    eje.set(title = f'Curva de aprendizaje de {nombre}', xlabel = 'Pistas de entrenamiento', ylabel = 'F1 macro', ylim = (0, 1.05))
    eje.legend(loc = 'lower right')
    eje.grid(alpha = 0.3)

    fig.tight_layout()
    salida.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(salida, dpi = 120)
    plt.close(fig)

def ajustar_ronda(modelo: Pipeline, X: pd.DataFrame, y: np.ndarray, X_test: pd.DataFrame, indices: np.ndarray) -> np.ndarray:
    """Entrena una copia del modelo con una muestra bootstrap y predice el conjunto de prueba."""
    return clone(modelo).fit(X.iloc[indices], y[indices]).predict(X_test)

def descomponer(modelo: Pipeline, particion: dict[str, object], rondas: int = rondas, seed: int = semilla) -> dict[str, float]:
    """Estima error, sesgo y varianza de la pérdida 0-1 con remuestreo bootstrap del entrenamiento (Domingos, 2000)."""
    X, y = particion['X_train'], particion['y_train']
    y_test = particion['y_test']
    generador = np.random.default_rng(seed)
    muestras = [generador.integers(0, len(y), len(y)) for _ in range(rondas)]

    predicciones = np.array(Parallel(n_jobs = nucleos)(delayed(ajustar_ronda)(sin_probabilidades(modelo), X, y, particion['X_test'], indices) for indices in muestras))
    principal = np.array([np.bincount(columna).argmax() for columna in predicciones.T])

    return {
        'error': float((predicciones != y_test).mean()),
        'sesgo': float((principal != y_test).mean()),
        'varianza': float((predicciones != principal).mean()),
    }

def diagnosticar(entrenamiento: float, validacion: float) -> str:
    """Clasifica el comportamiento del modelo según su desempeño en entrenamiento y la brecha con validación."""
    etiquetas = []

    if entrenamiento < minimo_entrenamiento: etiquetas.append('sesgo alto')

    if entrenamiento - validacion > brecha_maxima: etiquetas.append('varianza alta')

    return ', '.join(etiquetas) if etiquetas else 'equilibrado'

def analizar(modelos: dict[str, Pipeline], particion: dict[str, object], carpeta: str = figuras, destino: str = resultados) -> pd.DataFrame:
    """Genera las curvas de aprendizaje y la descomposición sesgo-varianza de cada modelo y guarda la tabla resumen."""
    filas = {}

    for nombre, modelo in modelos.items():

        print(f'Sesgo y varianza de {nombre}')
        curva = curva_aprendizaje(modelo, particion)
        graficar_curva(nombre, curva, Path(carpeta) / f'aprendizaje_{nombre_archivo(nombre)}.png')

        entrenamiento = float(curva['entrenamiento'][-1].mean())
        validacion = float(curva['validacion'][-1].mean())

        filas[nombre] = {
            'f1_entrenamiento': entrenamiento,
            'f1_validacion': validacion,
            'brecha': entrenamiento - validacion,
            **descomponer(modelo, particion),
            'diagnostico': diagnosticar(entrenamiento, validacion),
        }

    tabla = pd.DataFrame.from_dict(filas, orient = 'index')
    Path(destino).mkdir(parents = True, exist_ok = True)
    tabla.to_csv(Path(destino) / 'sesgo_varianza.csv', float_format = '%.4f')

    return tabla
