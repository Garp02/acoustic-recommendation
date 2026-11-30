import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, BaseCrossValidator
from preprocesamiento import semilla, construir_preprocesador, validacion_cruzada

metrica = 'f1_macro'
nucleos = -1


def catalogo(seed: int = semilla) -> dict[str, tuple[object, dict[str, list]]]:
    """Define cada clasificador con su semilla fija y su malla de hiperparámetros."""
    return {
        'Regresión logística': (
            LogisticRegression(max_iter = 3000, random_state = seed),
            {'C': [0.01, 0.1, 1.0]},
        ),
        'k-NN': (
            KNeighborsClassifier(metric = 'cosine'),
            {'n_neighbors': [5, 15, 30, 50], 'weights': ['uniform', 'distance']},
        ),
        'SVM': (
            SVC(kernel = 'rbf', random_state = seed),
            {'C': [1.0, 10.0], 'gamma': ['scale', 0.0005]},
        ),
        'MLP': (
            MLPClassifier(max_iter = 500, early_stopping = True, random_state = seed),
            {'hidden_layer_sizes': [(256,), (512, 128)], 'alpha': [0.001, 0.1]},
        ),
    }

def construir_pipeline(estimador: object) -> Pipeline:
    """Añade el clasificador al final del preprocesador para que cada pliegue se ajuste sin ver el resto."""
    pasos = construir_preprocesador().steps + [('clasificador', estimador)]

    return Pipeline(pasos)

def ajustar(estimador: object, malla: dict[str, list], X: pd.DataFrame, y: np.ndarray, grupos: np.ndarray, cv: BaseCrossValidator) -> GridSearchCV:
    """Busca los mejores hiperparámetros con validación cruzada sobre el conjunto de entrenamiento."""
    malla = {f'clasificador__{nombre}': valores for nombre, valores in malla.items()}
    busqueda = GridSearchCV(construir_pipeline(estimador), malla, scoring = metrica, cv = cv, n_jobs = nucleos, refit = True)
    busqueda.fit(X, y, groups = grupos)

    return busqueda

def habilitar_probabilidades(busqueda: GridSearchCV, X: pd.DataFrame, y: np.ndarray) -> Pipeline:
    """Reentrena la SVM ganadora con probabilidades calibradas para poder calcular AUC-ROC."""
    mejor = busqueda.best_estimator_

    if not isinstance(mejor.named_steps['clasificador'], SVC): return mejor

    mejor = clone(mejor).set_params(clasificador__probability = True)

    return mejor.fit(X, y)

def entrenar_todos(particion: dict[str, object], seed: int = semilla) -> tuple[dict[str, Pipeline], pd.DataFrame]:
    """Ajusta todos los modelos con los mismos pliegues y devuelve los ganadores y su resumen."""
    X, y, grupos = particion['X_train'], particion['y_train'], particion['grupos']
    modelos, filas = {}, {}

    for nombre, (estimador, malla) in catalogo(seed).items():

        print(f'Ajustando {nombre}')
        busqueda = ajustar(estimador, malla, X, y, grupos, validacion_cruzada(seed = seed))
        modelos[nombre] = habilitar_probabilidades(busqueda, X, y)
        indice = busqueda.best_index_

        filas[nombre] = {
            'mejores_parametros': busqueda.best_params_,
            f'{metrica}_cv_media': busqueda.cv_results_['mean_test_score'][indice],
            f'{metrica}_cv_desviacion': busqueda.cv_results_['std_test_score'][indice],
        }

    return modelos, pd.DataFrame.from_dict(filas, orient = 'index')

def main() -> pd.DataFrame:

    """Entrena los modelos sobre la partición oficial e imprime los hiperparámetros elegidos."""
    from eda import cargar_datos, filtrar_subconjunto
    from preprocesamiento import codificar_etiquetas, particionar

    tracks, features = cargar_datos()
    X, generos = filtrar_subconjunto(tracks, features)
    y, _ = codificar_etiquetas(generos)
    _, resumen = entrenar_todos(particionar(tracks, X, y))
    print(resumen)

    return resumen

if __name__ == '__main__':

    main()
