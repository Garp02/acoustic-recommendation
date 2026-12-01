import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.metrics.pairwise import cosine_similarity
from src.configuracion import semilla, resultados
from src.preprocesamiento import construir_preprocesador

valores_k = [5, 10, 20]


def similitudes(particion: dict[str, object]) -> tuple[np.ndarray, Pipeline]:
    """Calcula la similitud coseno entre cada pista de prueba y las de entrenamiento en el espacio estandarizado."""
    preprocesador = construir_preprocesador().fit(particion['X_train'])
    entrenamiento = preprocesador.transform(particion['X_train'])
    prueba = preprocesador.transform(particion['X_test'])

    return cosine_similarity(prueba, entrenamiento), preprocesador

def precision_en_k(similitud: np.ndarray, y_train: np.ndarray, y_test: np.ndarray, valores_k: list[int] = valores_k) -> pd.Series:
    """Mide la fracción media de recomendaciones que comparten género con la pista de consulta."""
    orden = np.argsort(-similitud, axis = 1)
    resultado = {}

    for k in valores_k:

        vecinos = y_train[orden[:, :k]]
        resultado[f'precision@{k}'] = float((vecinos == y_test[:, None]).mean())

    resultado['azar'] = float(np.mean([np.mean(y_train == clase) for clase in y_test]))

    return pd.Series(resultado)

def recomendar(posicion: int, similitud: np.ndarray, particion: dict[str, object], generos: np.ndarray, k: int = 5) -> pd.DataFrame:
    """Devuelve las k pistas de entrenamiento más parecidas a una pista de prueba, con su género y similitud."""
    orden = np.argsort(-similitud[posicion])[:k]

    return pd.DataFrame({
        'track_id': particion['X_train'].index[orden],
        'genero': generos[particion['y_train'][orden]],
        'similitud': similitud[posicion, orden],
    })

def evaluar_recomendaciones(particion: dict[str, object], generos: np.ndarray, seed: int = semilla, destino: str = resultados) -> pd.Series:
    """Evalúa el ranking con precisión@k, lo guarda en CSV e imprime un ejemplo con una pista elegida con semilla fija."""
    similitud, _ = similitudes(particion)
    tabla = precision_en_k(similitud, particion['y_train'], particion['y_test'])
    Path(destino).mkdir(parents = True, exist_ok = True)
    tabla.to_frame('valor').to_csv(Path(destino) / 'recomendacion.csv', float_format = '%.4f')

    posicion = int(np.random.default_rng(seed).integers(len(particion['y_test'])))
    consulta = particion['X_test'].index[posicion]
    print(f'Consulta: pista {consulta} ({generos[particion["y_test"][posicion]]})')
    print(recomendar(posicion, similitud, particion, generos))

    return tabla

def main() -> pd.Series:

    """Evalúa las recomendaciones por similitud coseno sobre la partición oficial."""
    from src.eda import cargar_datos, filtrar_subconjunto
    from src.preprocesamiento import codificar_etiquetas, particionar

    tracks, features = cargar_datos()
    X, generos = filtrar_subconjunto(tracks, features)
    y, codificador = codificar_etiquetas(generos)
    tabla = evaluar_recomendaciones(particionar(tracks, X, y), codificador.classes_)
    print(tabla)

    return tabla

if __name__ == '__main__':

    main()
