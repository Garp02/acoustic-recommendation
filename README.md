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
 
Clasificación: regresión logística, k-NN con similitud coseno, SVM con kernel RBF y perceptrón multicapa (MLP). Un clasificador de referencia que predice al azar respetando la proporción de clases (`DummyClassifier` estratificado) sirve como piso de comparación.

Recomendación: vecinos más cercanos por similitud coseno en el espacio estandarizado, evaluados con precisión@k frente al género.

## Flujo de trabajo

| Etapa del proyecto | Implementación |
| --- | --- |
| EDA y limpieza | Tipos de variables, nulos, proporción de atípicos por criterio 1.5 IQR, correlación de Pearson, pares con \|r\| > 0.95 y gráficas de géneros, correlación y cajas por género. Con el audio, una gráfica de forma de onda y espectrograma por género con el color del género. |
| Valores faltantes | El subconjunto no tiene nulos; aun así el pipeline imputa con la mediana para que el código no falle con otros subconjuntos. |
| Atípicos | Estadísticos como curtosis y máximo tienen colas largas. Se recortan a los percentiles 1 y 99 aprendidos solo con entrenamiento, en lugar de eliminar pistas. |
| Codificación | Todas las variables explicativas son numéricas. Solo se codifica el género con `LabelEncoder`. |
| Escalamiento | Estandarización Z-score, indispensable para k-NN, SVM y MLP. |
| Reducción de dimensión | Muchas variables están casi duplicadas (\|r\| > 0.95), así que PCA con el 95 % de la varianza entra como hiperparámetro: cada modelo elige con validación cruzada entre usar las 518 variables o los componentes principales. |
| Partición | Partición oficial de FMA: entrenamiento y validación (7\,200 pistas) para ajustar, prueba (800) para reportar. Ningún artista aparece en dos conjuntos. |
| Ajuste de hiperparámetros | `GridSearchCV` con F1 macro y 5 pliegues `StratifiedGroupKFold` agrupados por artista, iguales para los cuatro modelos. Las mallas cubren varios órdenes de magnitud, y `hiperparametros.csv` señala si el valor elegido quedó en un extremo de la malla. |
| Fugas de datos | Imputación, recorte y escala viven dentro de un `Pipeline`, así que en cada pliegue se ajustan solo con los datos de entrenamiento de ese pliegue. |
| Métricas | Accuracy, precisión, recall, F1 macro y ponderado, y AUC-ROC uno contra el resto, en entrenamiento y en prueba. También precisión, recall y F1 por género. |
| Comparación estadística | Intervalos de confianza al 95 % del accuracy y el F1 macro en prueba con 1\,000 remuestreos bootstrap, y prueba exacta de McNemar entre cada par de modelos con corrección de Holm. |
| Brecha entre validación y prueba | Cada modelo se reentrena solo con la división `training` de FMA y se mide en `validation` y en `test`, para saber si la caída en prueba viene del modelo o del conjunto. |
| Gráficas | Una matriz de confusión normalizada y una gráfica de curvas ROC por género para cada modelo, y curvas ROC y Precision-Recall con promedio micro de todos los modelos. |
| Sesgo y varianza | Curvas de aprendizaje con la misma validación cruzada y descomposición sesgo-varianza de la pérdida 0-1 con 10 remuestreos bootstrap. |
| Reproducibilidad | Semilla fija `semilla = 2049`, definida una sola vez en `src/configuracion.py`, en los pliegues, los modelos, los remuestreos bootstrap y la elección de pistas de ejemplo. |

Las métricas macro son apropiadas porque las clases están balanceadas y todas pesan lo mismo; las ponderadas se reportan como complemento.

## Instalación
 
Instala las dependencias con `pip install -r requirements.txt`.

`proyecto_final.py` descarga y descomprime `fma_metadata.zip` en `data/` si no encuentra `tracks.csv` y `features.csv`. El enlace directo es <https://os.unil.cloud.switch.ch/fma/fma_metadata.zip>.

El audio es opcional y solo se usa para las gráficas de forma de onda y espectrograma. Para incluirlo, descarga <https://os.unil.cloud.switch.ch/fma/fma_small.zip> (7.2 GiB) y descomprímelo en `data/`.
 
## Ejecución

Ejecuta `python proyecto_final.py` desde la raíz del proyecto. La corrida completa tarda alrededor de 30 minutos en un equipo de escritorio de 12 núcleos; la mayor parte corresponde a la búsqueda de hiperparámetros de la SVM y la MLP y al análisis de sesgo y varianza.

`proyecto_final.py` llama en orden a los scripts de cada etapa del pipeline, que están en `src/`. Cada script también puede ejecutarse por separado desde la raíz como módulo, por ejemplo `python -m src.modelos`, salvo `evaluacion.py` y `sesgo_varianza.py`, que necesitan los modelos entrenados.
 
## Estructura
 
El proyecto se organiza en un script por etapa del pipeline dentro del paquete `src/`, y `proyecto_final.py`, en la raíz, los ejecuta.
 
| Archivo | Etapa |
| --- | --- |
| `proyecto_final.py` | Script principal |
| `src/configuracion.py` | Semilla y rutas |
| `src/eda.py` | Datos y análisis exploratorio |
| `src/preprocesamiento.py` | Limpieza, escala y partición |
| `src/modelos.py` | Entrenamiento y ajuste |
| `src/evaluacion.py` | Métricas y gráficas |
| `src/sesgo_varianza.py` | Diagnóstico de sesgo y varianza |
| `src/recomendacion.py` | Recomendación por similitud |

`proyecto_final.py` fija la semilla, importa cada etapa de `src/` y llama sus funciones en el orden del pipeline: datos, preprocesamiento, modelos, evaluación, sesgo y varianza, y recomendación.

`configuracion.py` define la semilla y las rutas de los datos, las gráficas y las tablas, que comparten todas las etapas.
 
`eda.py` descarga los metadatos si faltan, carga `tracks.csv` y `features.csv`, filtra el subconjunto fma_small y devuelve las matrices de características y las etiquetas de género. También reporta tipos de variables, nulos, atípicos, correlaciones y estadísticas descriptivas, y guarda sus gráficas. Con el audio disponible, analiza y grafica con librosa una pista de cada género.
 
`preprocesamiento.py` define el preprocesador (imputación, recorte de atípicos y estandarización), codifica el género y genera la partición oficial y los pliegues de validación cruzada agrupados por artista.
 
`modelos.py` ajusta el clasificador de referencia, la regresión logística, k-NN con similitud coseno, SVM y MLP con la misma validación cruzada, con PCA como hiperparámetro opcional, y devuelve los modelos ganadores con sus hiperparámetros.
 
`evaluacion.py` calcula accuracy, precisión, recall, F1 macro y ponderado, y AUC-ROC para cada modelo en entrenamiento y prueba, y las métricas por género. Estima intervalos de confianza bootstrap, compara los modelos con la prueba de McNemar y mide la brecha entre la validación y la prueba oficiales. También genera las matrices de confusión normalizadas, las curvas ROC por género, las curvas ROC y Precision-Recall, y la tabla comparativa.
 
`sesgo_varianza.py` genera la curva de aprendizaje de cada modelo y estima su error, sesgo y varianza con remuestreo bootstrap.

`recomendacion.py` recupera las pistas de entrenamiento más parecidas a cada pista de prueba por similitud coseno y evalúa el ranking con precisión@k frente al género, comparándolo con el azar.

## Resultados

Las figuras se guardan en `img/` y las tablas en `resultados/`.

| Archivo | Contenido |
| --- | --- |
| `img/generos.png`, `img/correlacion.png`, `img/cajas_*.png` | Visualizaciones del EDA |
| `img/pista_*.png` | Forma de onda, energía y espectrograma de una pista por género |
| `img/confusion_*.png`, `img/roc_clases_*.png`, `img/roc.png`, `img/precision_recall.png` | Gráficas diagnósticas de los modelos |
| `img/aprendizaje_*.png` | Curvas de aprendizaje |
| `resultados/eda_*.csv` | Descriptivas, tipos, atípicos y correlaciones |
| `resultados/hiperparametros.csv` | Mejores hiperparámetros, parámetros en el borde de la malla, variables usadas y F1 macro de validación cruzada |
| `resultados/metricas.csv` | Tabla comparativa en entrenamiento y prueba |
| `resultados/metricas_por_genero.csv` | Precisión, recall y F1 de cada género en prueba |
| `resultados/intervalos.csv` | Intervalos de confianza bootstrap al 95 % del accuracy y el F1 macro en prueba |
| `resultados/mcnemar.csv` | Prueba de McNemar entre cada par de modelos, con valores p ajustados por Holm |
| `resultados/validacion_prueba.csv` | F1 macro en la validación y en la prueba oficiales, entrenando solo con `training` |
| `resultados/sesgo_varianza.csv` | Brecha entre entrenamiento y validación, error, sesgo y varianza |
| `resultados/recomendacion.csv` | Precisión@k de las recomendaciones |

### Hiperparámetros elegidos

| Modelo | Hiperparámetros | Variables | F1 macro en validación cruzada |
| --- | --- | --- | --- |
| Regresión logística | C = 0.01 | 518 | 0.528 ± 0.014 |
| k-NN | 15 vecinos ponderados por distancia, con PCA | 185 | 0.434 ± 0.011 |
| SVM | C = 10, γ = 0.0005 | 518 | 0.539 ± 0.007 |
| MLP | una capa de 128 neuronas, α = 3 | 518 | 0.538 ± 0.018 |

Solo k-NN mejora con PCA: la distancia coseno sufre con variables redundantes, mientras que los demás modelos aprovechan las 518. La MLP necesita una regularización L2 fuerte (α = 3); con α = 10 su F1 ya baja y con α = 30 cae a 0.47.

### Comparativa en prueba

| Modelo | Accuracy | F1 macro (IC 95 %) | AUC-ROC |
| --- | --- | --- | --- |
| MLP | 0.494 | 0.484 (0.451–0.516) | 0.827 |
| SVM | 0.481 | 0.478 (0.445–0.509) | 0.836 |
| Regresión logística | 0.455 | 0.451 (0.419–0.482) | 0.818 |
| k-NN | 0.404 | 0.402 (0.370–0.432) | 0.785 |
| Referencia (azar) | 0.121 | 0.121 (0.098–0.142) | 0.498 |

Todos los modelos superan con amplitud a la referencia, cuyo F1 de 0.12 corresponde a adivinar entre 8 géneros.

La prueba de McNemar con corrección de Holm encuentra diferencias significativas (p < 0.05) entre k-NN y cada uno de los otros tres modelos, y entre la MLP y la regresión logística. La diferencia entre la MLP y la SVM no es significativa (p = 0.40), y la de la SVM con la regresión logística tampoco (p = 0.09). La MLP y la SVM comparten el primer lugar; k-NN es claramente el peor.

### Brecha entre validación y prueba

| Modelo | F1 en `validation` | F1 en `test` | Diferencia |
| --- | --- | --- | --- |
| Regresión logística | 0.537 | 0.467 | 0.070 |
| k-NN | 0.467 | 0.411 | 0.056 |
| SVM | 0.542 | 0.477 | 0.065 |
| MLP | 0.562 | 0.476 | 0.087 |

El F1 de validación cruzada (≈0.53) es unos 5 puntos mayor que el de prueba (≈0.48) en todos los modelos. Al entrenar solo con la división `training` y medir en las divisiones `validation` y `test` de FMA, los cuatro modelos pierden de 6 a 9 puntos con los mismos datos de entrenamiento. La caída viene del conjunto de prueba oficial, que es más difícil, y no de un sobreajuste a la validación cruzada.

### Desempeño por género

| Género | Regresión logística | k-NN | SVM | MLP |
| --- | --- | --- | --- | --- |
| Hip-Hop | 0.683 | 0.556 | 0.695 | 0.735 |
| Rock | 0.593 | 0.632 | 0.602 | 0.595 |
| International | 0.470 | 0.406 | 0.550 | 0.569 |
| Electronic | 0.569 | 0.479 | 0.544 | 0.535 |
| Instrumental | 0.459 | 0.354 | 0.484 | 0.540 |
| Pop | 0.343 | 0.248 | 0.425 | 0.383 |
| Experimental | 0.383 | 0.284 | 0.355 | 0.383 |
| Folk | 0.110 | 0.258 | 0.166 | 0.132 |

Valores de F1 en prueba. Hip-Hop y Rock son los géneros que mejor se reconocen. Folk es el género más difícil: su F1 queda entre 0.11 y 0.26, y con la regresión logística y la MLP es menor que el de la referencia al azar (0.157). Pop y Experimental son categorías amplias que se confunden con los demás géneros.

## Sesgo y varianza

| Modelo | F1 entrenamiento | F1 validación | Brecha | Error | Sesgo | Varianza |
| --- | --- | --- | --- | --- | --- | --- |
| Regresión logística | 0.684 | 0.528 | 0.156 | 0.560 | 0.543 | 0.182 |
| k-NN | 1.000 | 0.434 | 0.566 | 0.614 | 0.599 | 0.240 |
| SVM | 0.890 | 0.539 | 0.351 | 0.538 | 0.525 | 0.200 |
| MLP | 0.838 | 0.541 | 0.297 | 0.543 | 0.521 | 0.213 |

El error, el sesgo y la varianza se miden sobre el conjunto de prueba solo como diagnóstico, después de elegir los modelos; ninguna decisión de ajuste depende de ellos.

El sesgo y la varianza siguen la descomposición de la pérdida 0-1 de Domingos (2000). El sesgo es el error de la predicción más frecuente entre los 10 modelos bootstrap e incluye el ruido irreducible, que no puede separarse sin etiquetas repetidas. La varianza es la fracción de predicciones que se apartan de esa predicción más frecuente.

- **Varianza.** Todos los modelos salvo la regresión logística ajustan muy bien el entrenamiento (F1 de 0.84 a 1.00) y pierden de 30 a 57 puntos de F1 en validación. La regularización fuerte de la MLP (α = 3) reduce su brecha a 30 puntos, la menor después de la regresión logística. Las curvas de aprendizaje muestran que la validación sigue subiendo poco a poco con más pistas, por lo que más datos (fma_medium) ayudarían.
- **Sesgo.** El sesgo, de 0.52 a 0.60 según el modelo, pesa más que la varianza. Las características precalculadas no separan bien géneros como Experimental, Folk y Pop, como muestran las matrices de confusión y el F1 por género. La regresión logística, lineal, es la única que tampoco ajusta bien el entrenamiento.

## Trabajo futuro

La red de Hopfield queda fuera de la comparativa porque no es un clasificador del paradigma elegido y su capacidad, cercana a $0.14N$ patrones para $N$ neuronas (unos 72 con 518 variables), no alcanza para memorizar las 7\,200 pistas de entrenamiento. Puede retomarse como extensión, por ejemplo almacenando un prototipo binarizado por género.

$$\tag*{$\blacksquare$}{ }$$
