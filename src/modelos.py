import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, BaseCrossValidator
from src.configuracion import semilla
from src.preprocesamiento import construir_preprocesador, validacion_cruzada

metrica = 'f1_macro'
nucleos = -1
varianza_pca = 0.95
referencia = 'Referencia (azar)'


def catalogo(seed: int = semilla) -> dict[str, tuple[object, dict[str, list]]]:
    """Define cada clasificador con su semilla fija y su malla de hiperparámetros, más un modelo de referencia que predice al azar."""
    return {
        referencia: (
            DummyClassifier(strategy = 'stratified', random_state = seed),
            {},
        ),
        'Regresión logística': (
            LogisticRegression(max_iter = 5000, random_state = seed),
            {'C': [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1, 1.0]},
        ),
        'k-NN': (
            KNeighborsClassifier(metric = 'cosine'),
            {'n_neighbors': [5, 10, 15, 25, 35, 50], 'weights': ['uniform', 'distance']},
        ),
        'SVM': (
            SVC(kernel = 'rbf', random_state = seed),
            {'C': [0.1, 1.0, 10.0, 100.0], 'gamma': [0.0001, 0.0005, 0.001, 0.005]},
        ),
        'MLP': (
            MLPClassifier(max_iter = 500, early_stopping = True, random_state = seed),
            {'hidden_layer_sizes': [(128,), (256,), (512, 128)], 'alpha': [0.0001, 0.001, 0.01, 0.1, 1.0, 3.0, 10.0, 30.0]},
        ),
    }

def construir_pipeline(estimador: object) -> Pipeline:
    """Añade una reducción de dimensión opcional y el clasificador al final del preprocesador para que cada pliegue se ajuste sin ver el resto."""
    pasos = construir_preprocesador().steps + [('reduccion', 'passthrough'), ('clasificador', estimador)]

    return Pipeline(pasos)

def malla_completa(estimador: object, malla: dict[str, list], seed: int = semilla) -> dict[str, list]:
    """Prefija la malla del clasificador y agrega como hiperparámetro usar o no PCA con el 95 % de la varianza."""
    completa = {f'clasificador__{nombre}': valores for nombre, valores in malla.items()}

    if not isinstance(estimador, DummyClassifier): completa['reduccion'] = ['passthrough', PCA(n_components = varianza_pca, random_state = seed)]

    return completa

def ajustar(estimador: object, malla: dict[str, list], X: pd.DataFrame, y: np.ndarray, grupos: np.ndarray, cv: BaseCrossValidator, seed: int = semilla) -> GridSearchCV:
    """Busca los mejores hiperparámetros con validación cruzada sobre el conjunto de entrenamiento."""
    busqueda = GridSearchCV(construir_pipeline(estimador), malla_completa(estimador, malla, seed), scoring = metrica, cv = cv, n_jobs = nucleos, refit = True)
    busqueda.fit(X, y, groups = grupos)

    return busqueda

def habilitar_probabilidades(busqueda: GridSearchCV, X: pd.DataFrame, y: np.ndarray) -> Pipeline:
    """Reentrena la SVM ganadora con probabilidades calibradas para poder calcular AUC-ROC."""
    mejor = busqueda.best_estimator_

    if not isinstance(mejor.named_steps['clasificador'], SVC): return mejor

    mejor = clone(mejor).set_params(clasificador__probability = True)

    return mejor.fit(X, y)

def sin_probabilidades(modelo: Pipeline) -> Pipeline:
    """Clona el modelo y desactiva las probabilidades de la SVM, que no hacen falta para predecir y multiplican el tiempo."""
    copia = clone(modelo)

    if 'clasificador__probability' in copia.get_params(): copia.set_params(clasificador__probability = False)

    return copia

def describir(parametros: dict[str, object]) -> str:
    """Convierte los mejores hiperparámetros en texto legible, sin prefijos y con la reducción como 'PCA' o 'ninguna'."""
    partes = []

    for nombre, valor in parametros.items():

        if nombre == 'reduccion': valor = 'PCA' if isinstance(valor, PCA) else 'ninguna'

        partes.append(f"{nombre.replace('clasificador__', '')} = {valor}")

    return ', '.join(partes)

def en_borde(parametros: dict[str, object], malla: dict[str, list]) -> str:
    """Lista los hiperparámetros numéricos cuyo valor elegido es el mínimo o el máximo de la malla, señal de que conviene ampliarla."""
    bordes = []

    for nombre, valores in malla.items():

        numericos = [valor for valor in valores if isinstance(valor, (int, float))]

        if len(numericos) < 2: continue

        if parametros[f'clasificador__{nombre}'] in (min(numericos), max(numericos)): bordes.append(nombre)

    return ', '.join(bordes) if bordes else 'ninguno'

def componentes(modelo: Pipeline, X: pd.DataFrame) -> int:
    """Devuelve el número de variables que recibe el clasificador después de la reducción de dimensión."""
    reduccion = modelo.named_steps['reduccion']

    return int(reduccion.n_components_) if isinstance(reduccion, PCA) else X.shape[1]

def entrenar_todos(particion: dict[str, object], seed: int = semilla) -> tuple[dict[str, Pipeline], pd.DataFrame]:
    """Ajusta todos los modelos con los mismos pliegues y devuelve los ganadores y su resumen."""
    X, y, grupos = particion['X_train'], particion['y_train'], particion['grupos']
    modelos, filas = {}, {}

    for nombre, (estimador, malla) in catalogo(seed).items():

        print(f'Ajustando {nombre}')
        busqueda = ajustar(estimador, malla, X, y, grupos, validacion_cruzada(seed = seed), seed)
        modelos[nombre] = habilitar_probabilidades(busqueda, X, y)
        indice = busqueda.best_index_

        filas[nombre] = {
            'mejores_parametros': describir(busqueda.best_params_),
            'parametros_en_borde': en_borde(busqueda.best_params_, malla),
            'variables': componentes(modelos[nombre], X),
            'combinaciones': len(busqueda.cv_results_['params']),
            f'{metrica}_cv_media': busqueda.cv_results_['mean_test_score'][indice],
            f'{metrica}_cv_desviacion': busqueda.cv_results_['std_test_score'][indice],
        }

    return modelos, pd.DataFrame.from_dict(filas, orient = 'index')

def main() -> pd.DataFrame:

    """Entrena los modelos sobre la partición oficial e imprime los hiperparámetros elegidos."""
    from src.eda import cargar_datos, filtrar_subconjunto
    from src.preprocesamiento import codificar_etiquetas, particionar

    tracks, features = cargar_datos()
    X, generos = filtrar_subconjunto(tracks, features)
    y, _ = codificar_etiquetas(generos)
    _, resumen = entrenar_todos(particionar(tracks, X, y))
    print(resumen)

    return resumen

if __name__ == '__main__':

    main()
