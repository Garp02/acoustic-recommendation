import random
import numpy as np
import pandas as pd

from pathlib import Path

import eda
import modelos
import evaluacion
import recomendacion
import preprocesamiento
import sesgo_varianza

resultados = 'resultados/'


def fijar_semilla(seed: int = eda.semilla) -> None:
    """Fija las semillas de Python y NumPy; cada modelo recibe además su propio random_state."""
    random.seed(seed)
    np.random.seed(seed)

def explorar_datos() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Descarga los metadatos si faltan, filtra fma_small y ejecuta el análisis exploratorio."""
    eda.descargar_metadatos()
    tracks, features = eda.cargar_datos()
    X, generos = eda.filtrar_subconjunto(tracks, features)
    tablas = eda.explorar(X, generos)

    Path(resultados).mkdir(parents = True, exist_ok = True)

    for nombre, tabla in tablas.items(): tabla.to_csv(Path(resultados) / f'eda_{nombre}.csv')

    if Path(eda.audio).exists():

        audio = eda.graficar_pistas(tracks, eda.paleta(generos.unique().tolist()))
        audio.to_csv(Path(resultados) / 'eda_audio.csv')
        print(audio.T)

    return tracks, X, generos

def main() -> pd.DataFrame:

    """Ejecuta el pipeline completo: exploración, preprocesamiento, modelos, evaluación, sesgo-varianza y recomendación."""
    fijar_semilla()

    print('1. Análisis exploratorio')
    tracks, X, generos = explorar_datos()

    print('2. Preprocesamiento y partición')
    y, codificador = preprocesamiento.codificar_etiquetas(generos)
    particion = preprocesamiento.particionar(tracks, X, y)
    print('Entrenamiento:', particion['X_train'].shape, '| Prueba:', particion['X_test'].shape)

    print('3. Entrenamiento y ajuste de hiperparámetros')
    ganadores, resumen = modelos.entrenar_todos(particion)
    resumen.to_csv(Path(resultados) / 'hiperparametros.csv')
    print(resumen)

    print('4. Evaluación')
    tablas = evaluacion.evaluar(ganadores, particion, list(codificador.classes_))

    for nombre, tabla in tablas.items(): print(nombre, tabla.round(4), sep = '\n')

    print('5. Sesgo y varianza')
    print(sesgo_varianza.analizar(ganadores, particion).round(4))

    print('6. Recomendación por similitud acústica')
    print(recomendacion.evaluar_recomendaciones(particion, codificador.classes_))

    return tablas['metricas']

if __name__ == '__main__':

    main()
