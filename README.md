# Motor de Recomendación Acústica

Autor(es):

- Briones Sánchez Erick Alan
- Esteva Gallegos Carlos Fabián
- Munive Ramírez Ibrahim

## Descripción
 
Recomienda pistas musicales a partir de su firma acústica, sin usar género ni artista como criterio.

Describe cada pista con 518 características espectrales calculadas con librosa.

Enmarca el problema como **clasificación supervisada multiclase**: predice el género de una pista a partir de su firma acústica y compara cuatro clasificadores bajo la misma partición.

Usa el mismo espacio de características para recomendar las pistas más parecidas a una consulta y mide con el género qué tan coherentes son las recomendaciones.
 
## Dataset
 
Subconjunto fma_small de [Free Music Archive](https://github.com/mdeff/fma) (Defferrard et al., ISMIR 2017): 8\,000 pistas de 30 s en 8 géneros balanceados (1\,000 por género).

Usa las características precalculadas de `features.csv` y los metadatos de `tracks.csv`.

| Variable | Tipo | Cantidad |
| --- | --- | --- |
| `mfcc`, `chroma_cens`, `chroma_cqt`, `chroma_stft`, `spectral_contrast`, `tonnetz`, `rmse`, `spectral_centroid`, `spectral_bandwidth`, `spectral_rolloff`, `zcr` | numérica continua | 518 (7 estadísticos por coeficiente: media, mediana, desviación, mínimo, máximo, asimetría y curtosis) |
| `genre_top` | categórica nominal (objetivo) | 8 clases |

## Modelos
 
Clasificación: regresión logística, k-NN con similitud coseno, SVM con kernel RBF y perceptrón multicapa (MLP).

Recomendación: vecinos más cercanos por similitud coseno en el espacio estandarizado, evaluados con precisión@k frente al género.

## Flujo de trabajo

| Etapa del proyecto | Implementación |
| --- | --- |
| EDA y limpieza | Tipos de variables, nulos, proporción de atípicos por criterio 1.5 IQR, correlación de Pearson, pares con \|r\| > 0.95 y gráficas de géneros, correlación y cajas por género. Con el audio, una gráfica de forma de onda y espectrograma por género con el color del género. |
| Valores faltantes | El subconjunto no tiene nulos; aun así el pipeline imputa con la mediana para que el código no falle con otros subconjuntos. |
| Atípicos | Estadísticos como curtosis y máximo tienen colas largas. Se recortan a los percentiles 1 y 99 aprendidos solo con entrenamiento, en lugar de eliminar pistas. |
| Codificación | Todas las variables explicativas son numéricas. Solo se codifica el género con `LabelEncoder`. |
| Escalamiento | Estandarización Z-score, indispensable para k-NN, SVM y MLP. |
| Partición | Partición oficial de FMA: entrenamiento y validación (7\,200 pistas) para ajustar, prueba (800) para reportar. Ningún artista aparece en dos conjuntos. |
| Ajuste de hiperparámetros | `GridSearchCV` con F1 macro y 5 pliegues `StratifiedGroupKFold` agrupados por artista, iguales para los cuatro modelos. |
| Fugas de datos | Imputación, recorte y escala viven dentro de un `Pipeline`, así que en cada pliegue se ajustan solo con los datos de entrenamiento de ese pliegue. |
| Métricas | Accuracy, precisión, recall, F1 macro y ponderado, y AUC-ROC uno contra el resto, en entrenamiento y en prueba. |
| Gráficas | Una matriz de confusión normalizada por modelo, y curvas ROC y Precision-Recall con promedio micro en imágenes separadas. |
| Sesgo y varianza | Curvas de aprendizaje con la misma validación cruzada y descomposición sesgo-varianza de la pérdida 0-1 con 10 remuestreos bootstrap. |
| Reproducibilidad | Semilla fija `semilla = 43`, definida una sola vez en `eda.py`, en los pliegues, los modelos, los remuestreos bootstrap y la elección de pistas de ejemplo. |

Las métricas macro son apropiadas porque las clases están balanceadas y todas pesan lo mismo; las ponderadas se reportan como complemento.

## Instalación
 
Instala las dependencias con `pip install -r requirements.txt`.

`proyecto_final.py` descarga y descomprime `fma_metadata.zip` en `data/` si no encuentra `tracks.csv` y `features.csv`. El enlace directo es <https://os.unil.cloud.switch.ch/fma/fma_metadata.zip>.

El audio es opcional y solo se usa para las gráficas de forma de onda y espectrograma. Para incluirlo, descarga <https://os.unil.cloud.switch.ch/fma/fma_small.zip> (7.2 GiB) y descomprímelo en `data/`.
 
## Ejecución

Ejecuta `python proyecto_final.py` desde la raíz del proyecto. La corrida completa tarda alrededor de 10 minutos en un equipo de escritorio; la mayor parte corresponde al análisis de sesgo y varianza.

`proyecto_final.py` llama en orden a los scripts de cada etapa del pipeline. Cada script también puede ejecutarse por separado, salvo `evaluacion.py` y `sesgo_varianza.py`, que necesitan los modelos entrenados.
 
## Estructura
 
El proyecto se organiza en un script por etapa del pipeline, y `proyecto_final.py` los ejecuta.
 
| Archivo | Etapa |
| --- | --- |
| `proyecto_final.py` | Script principal |
| `eda.py` | Datos y análisis exploratorio |
| `preprocesamiento.py` | Limpieza, escala y partición |
| `modelos.py` | Entrenamiento y ajuste |
| `evaluacion.py` | Métricas y gráficas |
| `sesgo_varianza.py` | Diagnóstico de sesgo y varianza |
| `recomendacion.py` | Recomendación por similitud |

`proyecto_final.py` fija la semilla, importa cada etapa y llama sus funciones en el orden del pipeline: datos, preprocesamiento, modelos, evaluación, sesgo y varianza, y recomendación.
 
`eda.py` descarga los metadatos si faltan, carga `tracks.csv` y `features.csv`, filtra el subconjunto fma_small y devuelve las matrices de características y las etiquetas de género. También reporta tipos de variables, nulos, atípicos, correlaciones y estadísticas descriptivas, y guarda sus gráficas. Con el audio disponible, analiza y grafica con librosa una pista de cada género.
 
`preprocesamiento.py` define el preprocesador (imputación, recorte de atípicos y estandarización), codifica el género y genera la partición oficial y los pliegues de validación cruzada agrupados por artista.
 
`modelos.py` ajusta la regresión logística, k-NN con similitud coseno, SVM y MLP con la misma validación cruzada, y devuelve los modelos ganadores con sus hiperparámetros.
 
`evaluacion.py` calcula accuracy, precisión, recall, F1 macro y ponderado, y AUC-ROC para cada modelo en entrenamiento y prueba. También genera la matriz de confusión normalizada, las curvas ROC y Precision-Recall, y la tabla comparativa.
 
`sesgo_varianza.py` genera la curva de aprendizaje de cada modelo y estima su error, sesgo y varianza con remuestreo bootstrap.

`recomendacion.py` recupera las pistas de entrenamiento más parecidas a cada pista de prueba por similitud coseno y evalúa el ranking con precisión@k frente al género, comparándolo con el azar.

## Resultados

Las figuras se guardan en `img/` y las tablas en `resultados/`.

| Archivo | Contenido |
| --- | --- |
| `img/generos.png`, `img/correlacion.png`, `img/cajas_*.png` | Visualizaciones del EDA |
| `img/pista_*.png` | Forma de onda, energía y espectrograma de una pista por género |
| `img/confusion_*.png`, `img/roc.png`, `img/precision_recall.png` | Gráficas diagnósticas de los modelos |
| `img/aprendizaje_*.png` | Curvas de aprendizaje |
| `resultados/eda_*.csv` | Descriptivas, tipos, atípicos y correlaciones |
| `resultados/hiperparametros.csv` | Mejores hiperparámetros y F1 macro de validación cruzada |
| `resultados/metricas.csv` | Tabla comparativa en entrenamiento y prueba |
| `resultados/sesgo_varianza.csv` | Brecha entre entrenamiento y validación, error, sesgo y varianza |
| `resultados/recomendacion.csv` | Precisión@k de las recomendaciones |

### Comparativa en prueba

| Modelo | Accuracy | F1 macro | AUC-ROC |
| --- | --- | --- | --- |
| SVM | 0.481 | 0.478 | 0.836 |
| MLP | 0.468 | 0.461 | 0.819 |
| Regresión logística | 0.455 | 0.451 | 0.818 |
| k-NN | 0.409 | 0.407 | 0.786 |

Con 800 pistas de prueba, el error estándar de la exactitud ronda 0.018, así que las diferencias de uno o dos puntos entre los mejores modelos no son concluyentes por sí solas.

## Sesgo y varianza

| Modelo | F1 entrenamiento | F1 validación | Brecha | Error | Sesgo | Varianza |
| --- | --- | --- | --- | --- | --- | --- |
| Regresión logística | 0.684 | 0.528 | 0.156 | 0.560 | 0.543 | 0.182 |
| k-NN | 1.000 | 0.429 | 0.571 | 0.610 | 0.601 | 0.233 |
| SVM | 0.890 | 0.539 | 0.351 | 0.538 | 0.525 | 0.200 |
| MLP | 0.935 | 0.507 | 0.428 | 0.556 | 0.534 | 0.231 |

El sesgo y la varianza siguen la descomposición de la pérdida 0-1 de Domingos (2000). El sesgo es el error de la predicción más frecuente entre los 10 modelos bootstrap e incluye el ruido irreducible, que no puede separarse sin etiquetas repetidas. La varianza es la fracción de predicciones que se apartan de esa predicción más frecuente.

- **Varianza.** Todos los modelos salvo la regresión logística ajustan casi perfecto el entrenamiento y pierden de 35 a 57 puntos de F1 en validación. Las curvas de aprendizaje muestran que la validación sigue subiendo poco a poco con más pistas, por lo que más datos (fma_medium) ayudarían.
- **Sesgo.** El sesgo, de 0.52 a 0.60 según el modelo, pesa más que la varianza. Las características precalculadas no separan bien géneros como Experimental, Folk y Pop, como muestran las matrices de confusión. La regresión logística, lineal, es la única que tampoco ajusta bien el entrenamiento.

## Trabajo futuro

La red de Hopfield queda fuera de la comparativa porque no es un clasificador del paradigma elegido y su capacidad, cercana a $0.14N$ patrones para $N$ neuronas (unos 72 con 518 variables), no alcanza para memorizar las 7\,200 pistas de entrenamiento. Puede retomarse como extensión, por ejemplo almacenando un prototipo binarizado por género.

$$\tag*{$\blacksquare$}{ }$$
