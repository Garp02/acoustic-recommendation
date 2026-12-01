import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from src.configuracion import semilla

pliegues = 5
inferior = 0.01
superior = 0.99
entrenamiento = ['training', 'validation']
prueba = ['test']


class Recorte(BaseEstimator, TransformerMixin):
    """Recorta cada variable a los percentiles aprendidos en el conjunto con el que se ajusta."""

    def __init__(self, inferior: float = inferior, superior: float = superior):
        self.inferior = inferior
        self.superior = superior

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> 'Recorte':
        """Guarda los percentiles inferior y superior de cada columna."""
        self.minimos_ = np.quantile(X, self.inferior, axis = 0)
        self.maximos_ = np.quantile(X, self.superior, axis = 0)

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Sustituye los valores fuera de los percentiles por el límite más cercano."""
        return np.clip(X, self.minimos_, self.maximos_)

def construir_preprocesador() -> Pipeline:
    """Encadena imputación por mediana, recorte de atípicos y estandarización Z-score."""
    pasos = [
        ('imputacion', SimpleImputer(strategy = 'median')),
        ('recorte', Recorte()),
        ('escala', StandardScaler()),
    ]

    return Pipeline(pasos)

def codificar_etiquetas(y: pd.Series) -> tuple[np.ndarray, LabelEncoder]:
    """Convierte los nombres de género en enteros y devuelve el codificador para recuperar los nombres."""
    codificador = LabelEncoder()

    return codificador.fit_transform(y), codificador

def particionar(tracks: pd.DataFrame, X: pd.DataFrame, y: np.ndarray) -> dict[str, object]:
    """Separa entrenamiento y prueba con la partición oficial de FMA, que no repite artistas entre conjuntos."""
    division = tracks.loc[X.index, ('set', 'split')]
    artistas = tracks.loc[X.index, ('artist', 'id')]
    es_entrenamiento = division.isin(entrenamiento).values
    es_prueba = division.isin(prueba).values

    return {
        'X_train': X.loc[es_entrenamiento],
        'X_test': X.loc[es_prueba],
        'y_train': y[es_entrenamiento],
        'y_test': y[es_prueba],
        'grupos': artistas.loc[es_entrenamiento].values,
        'division': division.loc[es_entrenamiento].values,
    }

def validacion_cruzada(pliegues: int = pliegues, seed: int = semilla) -> StratifiedGroupKFold:
    """Crea pliegues estratificados por género que mantienen a cada artista en un solo pliegue."""
    return StratifiedGroupKFold(n_splits = pliegues, shuffle = True, random_state = seed)

def main() -> dict[str, object]:

    """Construye la partición del subconjunto e imprime sus tamaños y balance de clases."""
    from src.eda import cargar_datos, filtrar_subconjunto

    tracks, features = cargar_datos()
    X, generos = filtrar_subconjunto(tracks, features)
    y, codificador = codificar_etiquetas(generos)
    particion = particionar(tracks, X, y)

    print('Entrenamiento:', particion['X_train'].shape, '| Prueba:', particion['X_test'].shape)
    print(pd.Series(codificador.inverse_transform(particion['y_train'])).value_counts())
    print(pd.Series(codificador.inverse_transform(particion['y_test'])).value_counts())

    return particion

if __name__ == '__main__':

    main()
