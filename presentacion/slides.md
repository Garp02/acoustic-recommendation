---
theme: default
title: Clasificación de género musical y recomendación por similitud acústica
info: |
  Clasificación de género y recomendación por similitud acústica con fma_small.
  Presentación de 10 minutos.
colorSchema: dark
fonts:
  provider: none
transition: fade
mdc: true
layout: center
class: portada
---

<div class="etiqueta">Machine Learning - Proyecto final</div>

# Clasificación de género musical y recomendación por similitud acústica

<p class="subtitulo">Predecir el género y encontrar pistas parecidas solo a partir de cómo suenan.</p>

<Onda class="onda" />

<div class="autores">
<b>Briones Sánchez Erick Alan</b> - <b>Esteva Gallegos Carlos Fabián</b> - <b>Munive Ramírez Ibrahim</b>
</div>

<!--
[0:30] Presentamos un recomendador de música que solo escucha la señal: no mira género ni artista.
Las barras de colores son una pista, y cada color es uno de los 8 géneros del proyecto.
-->

---

# El problema y los datos

<div class="rejilla c2 centrado" style="gap: 1.6rem">
<div>

<div class="rejilla c3" style="margin-bottom: 0.9rem">
<div class="tarjeta"><div class="cifra" style="white-space:nowrap">8 000</div><div class="etiq">pistas</div></div>
<div class="tarjeta"><div class="cifra">8</div><div class="etiq">géneros</div></div>
<div class="tarjeta"><div class="cifra">518</div><div class="etiq">características</div></div>
</div>

<div style="margin-bottom: 0.8rem">
<span class="genero"><i class="punto" style="background:#1f77b4"></i>Electronic</span>
<span class="genero"><i class="punto" style="background:#ff7f0e"></i>Experimental</span>
<span class="genero"><i class="punto" style="background:#2ca02c"></i>Folk</span>
<span class="genero"><i class="punto" style="background:#d62728"></i>Hip-Hop</span>
<span class="genero"><i class="punto" style="background:#9467bd"></i>Instrumental</span>
<span class="genero"><i class="punto" style="background:#8c564b"></i>International</span>
<span class="genero"><i class="punto" style="background:#e377c2"></i>Pop</span>
<span class="genero"><i class="punto" style="background:#17becf"></i>Rock</span>
</div>

- **Free Music Archive**, `fma_small`: 1 000 pistas de 30 s por género
- **518 estadísticos espectrales** por pista (MFCC, croma, contraste…) con librosa
- **Meta:** clasificar el género por su firma acústica y **recomendar** pistas parecidas

</div>
<div>
<div class="cuadro lienzo"><Pista genero="Rock" color="#17becf" completa /></div>
<p class="chico suave" style="text-align:center">Forma de onda y espectrograma de una pista de Rock</p>
</div>
</div>

<!--
[1:00] fma_small: 8 000 pistas, 8 géneros balanceados. No usamos el audio crudo sino 518 estadísticos precalculados.
Lo planteamos como clasificación multiclase y reutilizamos el espacio para recomendar.
-->

---

# Objetivos y preguntas

<span class="respaldo">Respaldo</span>

<div class="rejilla c3" style="margin-top: 0.4rem">
<div class="tarjeta" style="border-top: 3px solid #22d3ee">
<div class="cifra">¿1?</div>
<h4 style="margin-top:0.5rem">Predecir el género</h4>
<div class="detalle">¿Basta la firma acústica de una pista para decir de qué género es?</div>
</div>
<div class="tarjeta" style="border-top: 3px solid #818cf8">
<div class="cifra">¿2?</div>
<h4 style="margin-top:0.5rem">Comparar clasificadores</h4>
<div class="detalle">¿Cuál lo hace mejor, y esa diferencia es estadísticamente real o ruido de la muestra?</div>
</div>
<div class="tarjeta" style="border-top: 3px solid #e879f9">
<div class="cifra">¿3?</div>
<h4 style="margin-top:0.5rem">Recomendar por sonido</h4>
<div class="detalle">¿Sirve el mismo espacio de características para encontrar pistas parecidas?</div>
</div>
</div>

<h3 style="margin-top: 1.4rem">Enfoque</h3>

<div class="rejilla c2">
<div class="tarjeta lateral"><h4>Clasificación supervisada multiclase</h4><div class="detalle">Cuatro clasificadores y un piso de azar, comparados bajo la misma partición, los mismos pliegues y la misma métrica.</div></div>
<div class="tarjeta lateral" style="border-left-color: var(--violeta)"><h4>Recomendación sin género ni artista</h4><div class="detalle">Vecinos por similitud coseno. El género no entra como criterio: solo sirve después para medir la coherencia.</div></div>
</div>
---

# Las 518 características

<span class="respaldo">Respaldo</span>

<div class="rejilla c2" style="grid-template-columns: 1.5fr 1fr; gap: 1.6rem">
<div>

<h3>Variables por familia espectral</h3>

<Barra nombre="mfcc" :valor="140" :max="140" :decimales="0" color="#22d3ee" />
<Barra nombre="chroma_cens" :valor="84" :max="140" :decimales="0" color="#818cf8" />
<Barra nombre="chroma_cqt" :valor="84" :max="140" :decimales="0" color="#818cf8" />
<Barra nombre="chroma_stft" :valor="84" :max="140" :decimales="0" color="#818cf8" />
<Barra nombre="spectral_contrast" :valor="49" :max="140" :decimales="0" color="#e879f9" />
<Barra nombre="tonnetz" :valor="42" :max="140" :decimales="0" color="#fb923c" />
<Barra nombre="5 familias simples" :valor="35" :max="140" :decimales="0" color="#64748b" />

<p class="chico suave">Las 5 simples tienen 7 variables cada una: rmse, centroide, ancho de banda, rolloff y zcr.</p>

</div>
<div>

<div class="tarjeta" style="margin-bottom:0.8rem">
<div class="cifra">74 × 7</div>
<div class="etiq">series × estadísticos = 518</div>
</div>

<h3>7 estadísticos por serie</h3>

<span class="genero">media</span><span class="genero">mediana</span><span class="genero">desviación</span><span class="genero">mínimo</span><span class="genero">máximo</span><span class="genero">asimetría</span><span class="genero">curtosis</span>

<p class="chico suave" style="margin-top:0.8rem">Todas son numéricas continuas. La única variable categórica es el género, que es el objetivo y se codifica con <code>LabelEncoder</code>.</p>

</div>
</div>
---

# Exploración: atípicos y redundancia

<span class="respaldo">Respaldo</span>

<div class="rejilla c2" style="grid-template-columns: 1.15fr 1fr; gap: 1.6rem">
<div>

<h3>% de valores atípicos (1.5 IQR)</h3>

<Barra nombre="spectral_centroid" :valor="7.1" :max="8" :decimales="1" color="#fb923c" />
<Barra nombre="spectral_rolloff" :valor="6.9" :max="8" :decimales="1" color="#fb923c" />
<Barra nombre="chroma_cens" :valor="5.3" :max="8" :decimales="1" color="#fb923c" />
<Barra nombre="zcr" :valor="4.8" :max="8" :decimales="1" color="#fb923c" />
<Barra nombre="mfcc" :valor="3.1" :max="8" :decimales="1" color="#fb923c" />

<div class="tarjeta lateral" style="margin-top:0.8rem; border-left-color: var(--naranja)"><div class="detalle">Entre 2.8 % y 7.1 % por familia. Los estadísticos como curtosis y máximo tienen colas largas, así que <b style="color:#fff">se recortan a los percentiles 1 y 99</b> en lugar de eliminar pistas.</div></div>

</div>
<div class="figura">
<div class="cuadro lienzo"><Grafica tipo="correlacion" /></div>
<p class="chico suave">Correlación entre familias. Muchas variables están casi duplicadas (|r| &gt; 0.95): por eso PCA entra como hiperparámetro.</p>
</div>
</div>
---

# Una pista de cada género - 1 de 2

<span class="respaldo">Respaldo</span>

<div class="galeria">
<div class="miniatura"><div class="etiqueta-g"><i class="punto" style="background:#1f77b4"></i>Electronic</div><Pista genero="Electronic" color="#1f77b4" /></div>
<div class="miniatura"><div class="etiqueta-g"><i class="punto" style="background:#ff7f0e"></i>Experimental</div><Pista genero="Experimental" color="#ff7f0e" /></div>
<div class="miniatura"><div class="etiqueta-g"><i class="punto" style="background:#2ca02c"></i>Folk</div><Pista genero="Folk" color="#2ca02c" /></div>
<div class="miniatura"><div class="etiqueta-g"><i class="punto" style="background:#d62728"></i>Hip-Hop</div><Pista genero="Hip-Hop" color="#d62728" /></div>
</div>

<p class="chico suave" style="margin-top:0.7rem">Forma de onda con energía RMS (línea blanca) y espectrograma de mel de una pista por género, elegida con semilla fija.</p>

---

# Una pista de cada género - 2 de 2

<span class="respaldo">Respaldo</span>

<div class="galeria">
<div class="miniatura"><div class="etiqueta-g"><i class="punto" style="background:#9467bd"></i>Instrumental</div><Pista genero="Instrumental" color="#9467bd" /></div>
<div class="miniatura"><div class="etiqueta-g"><i class="punto" style="background:#8c564b"></i>International</div><Pista genero="International" color="#8c564b" /></div>
<div class="miniatura"><div class="etiqueta-g"><i class="punto" style="background:#e377c2"></i>Pop</div><Pista genero="Pop" color="#e377c2" /></div>
<div class="miniatura"><div class="etiqueta-g"><i class="punto" style="background:#17becf"></i>Rock</div><Pista genero="Rock" color="#17becf" /></div>
</div>

<p class="chico suave" style="margin-top:0.7rem">Forma de onda con energía RMS (línea blanca) y espectrograma de mel de una pista por género, elegida con semilla fija.</p>

---

# Preprocesamiento sin fugas de datos

<div class="flujo">
<div class="paso"><b>518 variables</b><span>sin nulos</span></div>
<div class="paso ajuste"><b>Imputar</b><span>mediana</span></div>
<div class="paso ajuste"><b>Recortar</b><span>percentiles 1 y 99</span></div>
<div class="paso ajuste"><b>Estandarizar</b><span>Z-score</span></div>
<div class="paso ajuste"><b>PCA</b><span>opcional, 95 %</span></div>
<div class="paso"><b>Modelo</b><span>4 clasificadores</span></div>
</div>
<div class="llave" style="margin-left: 16.6%; margin-right: 16.6%"></div>
<div class="llave-texto">Todo dentro de un <code>Pipeline</code>: en cada pliegue se ajusta solo con sus datos de entrenamiento</div>

<h3 style="margin-top: 1.3rem">Partición oficial de FMA, sin artistas repetidos</h3>

<div class="reparto">
<div class="entrena">Entrenamiento + validación - 7 200 pistas</div>
<div class="prueba">Prueba - 800</div>
</div>

<div class="rejilla c2" style="margin-top: 0.9rem">
<div class="tarjeta lateral"><h4>Por qué separar por artista</h4><div class="detalle">Las pistas de un mismo artista suenan parecido. Si se repartieran entre conjuntos, el modelo acertaría reconociendo al artista y no al género.</div></div>
<div class="tarjeta lateral" style="border-left-color: var(--violeta)"><h4>Validación cruzada agrupada</h4><div class="detalle">5 pliegues <code>StratifiedGroupKFold</code> por artista, iguales para todos los modelos. Métrica: F1 macro. Semilla 2049.</div></div>
</div>

<!--
[1:15] Imputación, recorte y escala viven dentro de un Pipeline, así que no hay fuga entre pliegues.
Usamos la partición oficial de FMA, que no repite artistas. Eso baja las métricas pero las hace honestas.
-->

---

# Métricas y protocolo de evaluación

<span class="respaldo">Respaldo</span>

<div class="rejilla c3" style="margin-top: 0.3rem">
<div class="tarjeta" style="border-top: 3px solid #22d3ee"><h4>Métricas globales</h4><div class="detalle">Accuracy, precisión, recall, F1 macro y ponderado, y AUC-ROC uno contra el resto, en entrenamiento y en prueba.</div></div>
<div class="tarjeta" style="border-top: 3px solid #818cf8"><h4>Por qué F1 macro</h4><div class="detalle">Las 8 clases están balanceadas y todas pesan igual. Las ponderadas se reportan como complemento.</div></div>
<div class="tarjeta" style="border-top: 3px solid #e879f9"><h4>Por género</h4><div class="detalle">Precisión, recall y F1 de cada género, más una curva ROC uno contra el resto por modelo.</div></div>
<div class="tarjeta" style="border-top: 3px solid #fb923c"><h4>Intervalos</h4><div class="detalle">IC al 95 % del accuracy y del F1 macro, con 1 000 remuestreos bootstrap de las pistas de prueba.</div></div>
<div class="tarjeta" style="border-top: 3px solid #4ade80"><h4>Comparación</h4><div class="detalle">Prueba exacta de McNemar entre cada par de modelos, con corrección de Holm por comparaciones múltiples.</div></div>
<div class="tarjeta" style="border-top: 3px solid #f87171"><h4>Reproducibilidad</h4><div class="detalle">Semilla 2049 en los pliegues, los modelos, los remuestreos y la elección de pistas de ejemplo.</div></div>
</div>

---

# Cuatro modelos, un mismo protocolo

<div class="rejilla c4" style="margin-top: 0.4rem">
<div class="tarjeta" style="border-top: 3px solid #e879f9">
<h4>Regresión logística</h4>
<div class="detalle">C = 0.01<br>518 variables</div>
<div class="cifra" style="margin-top:0.6rem">0.528</div><div class="etiq">F1 macro CV</div>
</div>
<div class="tarjeta" style="border-top: 3px solid #fb923c">
<h4>k-NN coseno</h4>
<div class="detalle">15 vecinos ponderados<br>PCA → 185 variables</div>
<div class="cifra" style="margin-top:0.6rem">0.434</div><div class="etiq">F1 macro CV</div>
</div>
<div class="tarjeta" style="border-top: 3px solid #818cf8">
<h4>SVM (RBF)</h4>
<div class="detalle">C = 10, γ = 0.0005<br>518 variables</div>
<div class="cifra" style="margin-top:0.6rem">0.539</div><div class="etiq">F1 macro CV</div>
</div>
<div class="tarjeta" style="border-top: 3px solid #22d3ee">
<h4>MLP</h4>
<div class="detalle">1 capa de 128, α = 3<br>518 variables</div>
<div class="cifra" style="margin-top:0.6rem">0.538</div><div class="etiq">F1 macro CV</div>
</div>
</div>

<div class="rejilla c2" style="margin-top: 1rem">
<div class="tarjeta lateral"><h4>Piso de comparación</h4><div class="detalle">Un clasificador que adivina respetando la proporción de clases: F1 macro de 0.12 (azar entre 8 géneros).</div></div>
<div class="tarjeta lateral" style="border-left-color: var(--violeta)"><h4>Qué aprendimos del ajuste</h4><div class="detalle">Solo k-NN mejora con PCA, porque la distancia coseno sufre con variables redundantes. La MLP necesita regularización L2 fuerte.</div></div>
</div>

<!--
[0:45] Regresión logística, k-NN con coseno, SVM y MLP, todos con GridSearchCV, los mismos pliegues y F1 macro.
Las diferencias en validación cruzada ya anticipan quién gana. Más tiempo no vale la pena aquí.
-->

---

# Mallas de hiperparámetros

<span class="respaldo">Respaldo</span>

<table class="nw">
<thead><tr><th>Modelo</th><th>Valores explorados</th><th>Combinaciones</th><th>Elegido</th></tr></thead>
<tbody>
<tr><td>Reg. logística</td><td class="chico">C ∈ {0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1, 1}</td><td class="num">14</td><td><b>C = 0.01</b></td></tr>
<tr><td>k-NN</td><td class="chico">vecinos ∈ {5, 10, 15, 25, 35, 50} × peso ∈ {uniforme, distancia}</td><td class="num">24</td><td><b>15, distancia, PCA</b></td></tr>
<tr><td>SVM</td><td class="chico">C ∈ {0.1, 1, 10, 100} × γ ∈ {0.0001, 0.0005, 0.001, 0.005}</td><td class="num">32</td><td><b>C = 10, γ = 0.0005</b></td></tr>
<tr><td>MLP</td><td class="chico">capas ∈ {(128), (256), (512, 128)} × α ∈ {0.0001 … 30}, 8 valores</td><td class="num">48</td><td><b>(128), α = 3</b></td></tr>
<tr><td>Referencia</td><td class="chico">sin hiperparámetros</td><td class="num">1</td><td>azar estratificado</td></tr>
</tbody>
</table>

<div class="rejilla c2" style="margin-top: 1rem">
<div class="tarjeta lateral"><div class="detalle">Las combinaciones incluyen la opción de usar o no PCA. Cada una se evalúa con <b style="color:#fff">5 pliegues agrupados por artista</b> y F1 macro.</div></div>
<div class="tarjeta lateral" style="border-left-color: var(--verde)"><div class="detalle">Ningún valor elegido quedó en un extremo de la malla, así que ampliarla no habría cambiado el resultado.</div></div>
</div>

---

# Reducción de dimensión con PCA

<span class="respaldo">Respaldo</span>

<div class="rejilla c2" style="gap: 1.6rem">
<div>

<div class="tarjeta lateral" style="margin-bottom:0.8rem"><h4>El problema</h4><div class="detalle">Muchas de las 518 variables son casi copias entre sí (|r| &gt; 0.95). Con distancias, la redundancia pesa de más.</div></div>
<div class="tarjeta lateral" style="margin-bottom:0.8rem; border-left-color: var(--violeta)"><h4>La decisión</h4><div class="detalle">PCA con el 95 % de la varianza entra como <b style="color:#fff">hiperparámetro</b>: cada modelo elige con validación cruzada entre las 518 variables o los componentes.</div></div>
<div class="tarjeta lateral" style="border-left-color: var(--rosa)"><h4>Sin fugas</h4><div class="detalle">El PCA vive dentro del <code>Pipeline</code>, así que se ajusta en cada pliegue solo con sus datos de entrenamiento.</div></div>

</div>
<div>

<h3>Qué eligió cada modelo</h3>

<table>
<thead><tr><th>Modelo</th><th>Reducción</th><th>Variables</th></tr></thead>
<tbody>
<tr><td>Reg. logística</td><td>ninguna</td><td class="num">518</td></tr>
<tr><td>k-NN</td><td style="color:var(--cian)"><b>PCA</b></td><td class="num"><b>185</b></td></tr>
<tr><td>SVM</td><td>ninguna</td><td class="num">518</td></tr>
<tr><td>MLP</td><td>ninguna</td><td class="num">518</td></tr>
</tbody>
</table>

<p class="chico suave" style="margin-top:0.8rem">Solo k-NN mejora con PCA: la distancia coseno sufre con variables redundantes, mientras que los demás modelos aprovechan las 518.</p>

</div>
</div>
---

# Resultados en prueba

<div class="rejilla c2" style="grid-template-columns: 1.55fr 1fr; gap: 1.6rem">
<div>

<h3>F1 macro - IC 95 % bootstrap</h3>

<Barra nombre="MLP" :valor="0.484" :bajo="0.451" :alto="0.516" color="#22d3ee" />
<Barra nombre="SVM" :valor="0.478" :bajo="0.445" :alto="0.509" color="#818cf8" />
<Barra nombre="Regresión logística" :valor="0.451" :bajo="0.419" :alto="0.482" color="#e879f9" />
<Barra nombre="k-NN" :valor="0.402" :bajo="0.370" :alto="0.432" color="#fb923c" />
<Barra nombre="Azar" :valor="0.121" :bajo="0.098" :alto="0.142" color="#64748b" />

<p class="chico suave" style="margin-top:0.8rem">Accuracy: MLP 0.494 - SVM 0.481 - Reg. logística 0.455 - k-NN 0.404<br>AUC-ROC: SVM 0.836 - MLP 0.827 - Reg. logística 0.818 - k-NN 0.785</p>

</div>
<div>

<div class="tarjeta" style="text-align:center; margin-bottom: 0.7rem">
<div class="cifra grande">4×</div>
<div class="etiq">el F1 del azar</div>
</div>

<div class="tarjeta lateral"><h4>Empate arriba</h4><div class="detalle">Los intervalos de MLP y SVM se traslapan casi por completo. k-NN queda claramente debajo.</div></div>

</div>
</div>

<!--
[1:30] Con 8 géneros el azar da 0.12; nuestros mejores modelos rondan 0.48, unas cuatro veces más.
Las rayas blancas son los intervalos de confianza: MLP y SVM no se distinguen.
-->

---

# Curvas ROC y Precision-Recall

<span class="respaldo">Respaldo</span>

<div class="rejilla c2">
<div class="figura"><h3>Curva ROC - promedio micro</h3><Grafica tipo="roc" /></div>
<div class="figura"><h3>Precision-Recall - promedio micro</h3><Grafica tipo="precision_recall" /></div>
</div>

<p class="chico suave" style="margin-top:0.6rem">Promedio micro de todos los modelos sobre el conjunto de prueba. La SVM tiene el mayor AUC (0.839) y la MLP la mayor precisión promedio (AP = 0.512).</p>

---

# ¿Las diferencias son reales?

<div class="rejilla c2" style="gap: 1.6rem">
<div>

<h3>Prueba de McNemar - valor p con Holm</h3>

<table class="calor">
<thead><tr><th></th><th class="v">k-NN</th><th class="v">SVM</th><th class="v">MLP</th></tr></thead>
<tbody>
<tr><td>Reg. logística</td><td class="v" style="--v:.55">0.032</td><td class="v" style="--v:0.08">0.088</td><td class="v" style="--v:.65">0.020</td></tr>
<tr><td>k-NN</td><td class="v" style="--v:0"></td><td class="v" style="--v:.9">&lt; 0.001</td><td class="v" style="--v:.9">&lt; 0.001</td></tr>
<tr><td>SVM</td><td class="v" style="--v:0"></td><td class="v" style="--v:0"></td><td class="v" style="--v:0.02">0.404</td></tr>
</tbody>
</table>

<p class="chico suave" style="margin-top:0.6rem">Celda iluminada: diferencia significativa (p &lt; 0.05). <b style="color:#fff">SVM y MLP no se distinguen</b> (p = 0.40).</p>

</div>
<div>

<h3>Validación vs. prueba oficiales</h3>

<table>
<thead><tr><th>Modelo</th><th>Validación</th><th>Prueba</th><th>Caída</th></tr></thead>
<tbody>
<tr><td>Reg. logística</td><td class="num">0.537</td><td class="num">0.467</td><td class="num" style="color:var(--naranja)">−0.070</td></tr>
<tr><td>k-NN</td><td class="num">0.467</td><td class="num">0.411</td><td class="num" style="color:var(--naranja)">−0.056</td></tr>
<tr><td>SVM</td><td class="num">0.542</td><td class="num">0.477</td><td class="num" style="color:var(--naranja)">−0.065</td></tr>
<tr><td>MLP</td><td class="num">0.562</td><td class="num">0.476</td><td class="num" style="color:var(--naranja)">−0.087</td></tr>
</tbody>
</table>

<p class="chico suave" style="margin-top:0.6rem">Entrenando solo con <code>training</code>, los cuatro pierden de 6 a 9 puntos. Apunta a un conjunto de prueba más difícil, no a sobreajuste de la validación cruzada.</p>

</div>
</div>

<!--
[1:15] McNemar con corrección de Holm: k-NN es peor que todos; MLP y SVM empatan.
Y la brecha entre validación cruzada (0.53) y prueba (0.48) la revisamos: con los mismos datos de entrenamiento, la caída es de 6 a 9 puntos en todos los modelos, así que el culpable es el conjunto de prueba, no el ajuste.
-->

---

# Desempeño por género

<div class="rejilla c2" style="grid-template-columns: 1.5fr 1fr; gap: 1.6rem">
<div>

<h3>F1 en prueba</h3>

<table class="calor">
<thead><tr><th>Género</th><th class="v">Reg. log.</th><th class="v">k-NN</th><th class="v">SVM</th><th class="v">MLP</th></tr></thead>
<tbody>
<tr><td><i class="punto" style="background:#d62728"></i> Hip-Hop</td><td class="v" style="--v:.91">0.683</td><td class="v" style="--v:.74">0.556</td><td class="v" style="--v:.93">0.695</td><td class="v" style="--v:.98">0.735</td></tr>
<tr><td><i class="punto" style="background:#17becf"></i> Rock</td><td class="v" style="--v:.79">0.593</td><td class="v" style="--v:.84">0.632</td><td class="v" style="--v:.80">0.602</td><td class="v" style="--v:.79">0.595</td></tr>
<tr><td><i class="punto" style="background:#8c564b"></i> International</td><td class="v" style="--v:.63">0.470</td><td class="v" style="--v:.54">0.406</td><td class="v" style="--v:.73">0.550</td><td class="v" style="--v:.76">0.569</td></tr>
<tr><td><i class="punto" style="background:#1f77b4"></i> Electronic</td><td class="v" style="--v:.76">0.569</td><td class="v" style="--v:.64">0.479</td><td class="v" style="--v:.73">0.544</td><td class="v" style="--v:.71">0.535</td></tr>
<tr><td><i class="punto" style="background:#9467bd"></i> Instrumental</td><td class="v" style="--v:.61">0.459</td><td class="v" style="--v:.47">0.354</td><td class="v" style="--v:.65">0.484</td><td class="v" style="--v:.72">0.540</td></tr>
<tr><td><i class="punto" style="background:#e377c2"></i> Pop</td><td class="v" style="--v:.46">0.343</td><td class="v" style="--v:.33">0.248</td><td class="v" style="--v:.57">0.425</td><td class="v" style="--v:.51">0.383</td></tr>
<tr><td><i class="punto" style="background:#ff7f0e"></i> Experimental</td><td class="v" style="--v:.51">0.383</td><td class="v" style="--v:.38">0.284</td><td class="v" style="--v:.47">0.355</td><td class="v" style="--v:.51">0.383</td></tr>
<tr><td><i class="punto" style="background:#2ca02c"></i> Folk</td><td class="v" style="--v:.15">0.110</td><td class="v" style="--v:.34">0.258</td><td class="v" style="--v:.22">0.166</td><td class="v" style="--v:.18">0.132</td></tr>
</tbody>
</table>

</div>
<div>

<div class="tarjeta lateral" style="margin-bottom:0.7rem"><h4>Se reconocen bien</h4><div class="detalle"><b style="color:#fff">Hip-Hop y Rock</b>: su firma acústica es distintiva.</div></div>
<div class="tarjeta lateral" style="margin-bottom:0.7rem; border-left-color: var(--rojo)"><h4>Folk es el más difícil</h4><div class="detalle">F1 de 0.11 a 0.26; con regresión logística y MLP queda por debajo del azar (0.157).</div></div>
<div class="tarjeta lateral" style="border-left-color: var(--naranja)"><h4>Géneros amplios</h4><div class="detalle">Pop y Experimental se confunden con los demás.</div></div>

</div>
</div>

<!--
[1:00] Hip-Hop y Rock son los más reconocibles. Folk es el más difícil: con regresión logística y MLP queda incluso por debajo del azar.
Pop y Experimental son categorías tan amplias que se mezclan con otras. Esto prepara el diagnóstico de sesgo.
-->

---

# Dónde se equivoca la MLP

<span class="respaldo">Respaldo</span>

<div class="rejilla c2" style="grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr) minmax(0, 0.75fr); gap: 1.1rem">
<div class="figura"><h3>Matriz de confusión</h3><Grafica tipo="confusion" /></div>
<div class="figura"><h3>ROC por género - AUC</h3><Grafica tipo="roc_generos" /></div>
<div>

<div class="tarjeta lateral" style="margin-bottom:0.6rem"><div class="detalle"><b style="color:#fff">Hip-Hop:</b> 79 % de las pistas bien clasificadas y AUC de 0.941.</div></div>
<div class="tarjeta lateral" style="margin-bottom:0.6rem; border-left-color: var(--rojo)"><div class="detalle"><b style="color:#fff">Folk:</b> solo 11 % de aciertos (AUC 0.625). Se reparte entre Pop (24 %), Experimental (22 %) e International (17 %).</div></div>
<div class="tarjeta lateral" style="border-left-color: var(--naranja)"><div class="detalle"><b style="color:#fff">Rock y Pop:</b> el 18 % del Rock se predice como Pop.</div></div>

</div>
</div>

<p class="chico suave" style="margin-top:0.6rem">Matriz normalizada por fila y curvas ROC uno contra el resto, en prueba.</p>

---

# Sesgo y varianza

<div class="rejilla c2" style="grid-template-columns: 1.4fr 1fr; gap: 1.6rem">
<div>

<h3>F1: entrenamiento vs. validación</h3>

<Barra nombre="Reg. logística - entren." :valor="0.684" color="#e879f9" :max="1" />
<Barra nombre="validación" :valor="0.528" color="#7c3a86" :max="1" />
<Barra nombre="k-NN - entren." :valor="1.0" color="#fb923c" :max="1" />
<Barra nombre="validación" :valor="0.434" color="#8a4e1d" :max="1" />
<Barra nombre="SVM - entren." :valor="0.890" color="#818cf8" :max="1" />
<Barra nombre="validación" :valor="0.539" color="#464b87" :max="1" />
<Barra nombre="MLP - entren." :valor="0.838" color="#22d3ee" :max="1" />
<Barra nombre="validación" :valor="0.541" color="#137083" :max="1" />

</div>
<div>

<div class="tarjeta lateral" style="margin-bottom:0.7rem; border-left-color: var(--naranja)"><h4>Varianza</h4><div class="detalle">k-NN memoriza el entrenamiento (F1 = 1.0) y pierde 57 puntos en validación. Los demás pierden de 30 a 35, salvo la logística (16).</div></div>
<div class="tarjeta lateral" style="margin-bottom:0.7rem; border-left-color: var(--rojo)"><h4>Sesgo, el factor dominante</h4><div class="detalle">Sesgo de 0.52 a 0.60 frente a varianza de 0.18 a 0.24. Las características no separan Folk, Pop ni Experimental.</div></div>
<div class="tarjeta lateral"><h4>Con más pistas</h4><div class="detalle">La validación sigue subiendo: más datos (fma_medium) ayudarían.</div></div>

</div>
</div>

<!--
[1:00] El diagnóstico: k-NN tiene varianza altísima, memoriza. Pero el problema de fondo es el sesgo, que pesa más que la varianza.
Es decir, el techo lo pone la representación, no el algoritmo. La validación sigue subiendo con más datos.
-->

---

# Curvas de aprendizaje

<span class="respaldo">Respaldo</span>

<div class="rejilla c2">
<div class="figura"><h3>SVM</h3><Grafica tipo="aprendizaje" modelo="SVM" /></div>
<div class="figura"><h3>MLP</h3><Grafica tipo="aprendizaje" modelo="MLP" /></div>
</div>

<div class="rejilla c2" style="margin-top: 0.8rem">
<div class="tarjeta lateral"><div class="detalle">En la SVM, el F1 de entrenamiento baja de 0.98 a 0.89 y el de validación sube de 0.44 a 0.54 al pasar de unas 600 a unas 5 900 pistas.</div></div>
<div class="tarjeta lateral" style="border-left-color: var(--violeta)"><div class="detalle">La validación sigue subiendo, aunque despacio al final. Hay brecha por varianza, y más datos podrían ayudar.</div></div>
</div>

---

# Recomendación por similitud acústica

<div class="flujo">
<div class="paso"><b>Pista de consulta</b><span>del conjunto de prueba</span></div>
<div class="paso ajuste"><b>Espacio estandarizado</b><span>518 variables</span></div>
<div class="paso ajuste"><b>Similitud coseno</b><span>contra 7 200 pistas</span></div>
<div class="paso"><b>Top-k vecinos</b><span>se recomiendan</span></div>
</div>

<div class="rejilla c2 centrado" style="grid-template-columns: 1.1fr 1fr; gap: 1.6rem; margin-top: 1.1rem">
<div>

<h3>Precisión@k: misma clase de género</h3>

<Barra nombre="k = 5" :valor="0.327" color="#22d3ee" :max="0.4" />
<Barra nombre="k = 10" :valor="0.320" color="#22d3ee" :max="0.4" />
<Barra nombre="k = 20" :valor="0.306" color="#22d3ee" :max="0.4" />
<Barra nombre="Azar" :valor="0.125" color="#64748b" :max="0.4" />

</div>
<div>

<div class="tarjeta" style="text-align:center; margin-bottom:0.7rem">
<div class="cifra grande">2.6×</div>
<div class="etiq">más coherente que el azar (k = 5)</div>
</div>

<p class="chico suave">Las recomendaciones salen solo de pistas de entrenamiento, de artistas distintos al de la consulta. Es una vara exigente: acierta con música parecida y no con otra canción del mismo artista.</p>

</div>
</div>

<!--
[0:45] El recomendador reutiliza el preprocesamiento: para cada consulta toma las pistas más parecidas por coseno.
El género solo sirve para medir. Con k = 5, 33 % de las recomendaciones comparten género contra 12.5 % del azar.
-->

---

# Limitaciones

<span class="respaldo">Respaldo</span>

<div class="rejilla c3" style="margin-top: 0.3rem">
<div class="tarjeta lateral"><h4>El género como vara</h4><div class="detalle">La precisión@k mide coherencia de género, no gusto ni similitud percibida. No hay evaluación con oyentes.</div></div>
<div class="tarjeta lateral" style="border-left-color: var(--violeta)"><h4>Una sola etiqueta</h4><div class="detalle">Cada pista tiene un único género principal, aunque la música real suele mezclar varios. Eso limita lo que puede aprender el modelo.</div></div>
<div class="tarjeta lateral" style="border-left-color: var(--rosa)"><h4>Características fijas</h4><div class="detalle">Se usan las 518 precalculadas de FMA, sin poder cambiar cómo se resume el audio.</div></div>
<div class="tarjeta lateral" style="border-left-color: var(--naranja)"><h4>Prueba más difícil</h4><div class="detalle">Los modelos pierden de 6 a 9 puntos de validación a prueba. Lo atribuimos al conjunto de prueba, pero no lo comprobamos con un experimento aparte.</div></div>
<div class="tarjeta lateral" style="border-left-color: var(--rojo)"><h4>Sesgo con ruido</h4><div class="detalle">El sesgo medido incluye el ruido irreducible, y la descomposición usa solo 10 remuestreos: es una estimación gruesa.</div></div>
<div class="tarjeta lateral" style="border-left-color: var(--verde)"><h4>Alcance</h4><div class="detalle">Solo fma_small: 8 000 pistas y 8 géneros balanceados. No sabemos cómo escalaría a catálogos reales.</div></div>
</div>

---

# Conclusiones

<div class="rejilla c3" style="margin-top: 0.5rem">
<div class="tarjeta" style="border-top: 3px solid #22d3ee">
<div class="cifra">01</div>
<h4 style="margin-top:0.5rem">MLP y SVM, empatados</h4>
<div class="detalle">F1 macro ≈ 0.48 frente a 0.12 del azar. k-NN es el peor.</div>
</div>
<div class="tarjeta" style="border-top: 3px solid #818cf8">
<div class="cifra">02</div>
<h4 style="margin-top:0.5rem">Evaluación honesta</h4>
<div class="detalle">Partición por artista y pipeline sin fugas: métricas más bajas, pero reales.</div>
</div>
<div class="tarjeta" style="border-top: 3px solid #e879f9">
<div class="cifra">03</div>
<h4 style="margin-top:0.5rem">Techo: la representación</h4>
<div class="detalle">El sesgo domina y Folk, Pop y Experimental no se separan.</div>
</div>
</div>

<h3 style="margin-top: 1.4rem">Trabajo futuro</h3>

<div class="rejilla c3">
<div class="tarjeta lateral"><div class="detalle"><b style="color:#fff">Más datos</b><br>fma_medium</div></div>
<div class="tarjeta lateral" style="border-left-color: var(--violeta)"><div class="detalle"><b style="color:#fff">Mejor representación</b><br>características aprendidas de espectrogramas</div></div>
<div class="tarjeta lateral" style="border-left-color: var(--rosa)"><div class="detalle"><b style="color:#fff">Red de Hopfield</b><br>un prototipo binarizado por género</div></div>
</div>

<!--
[0:45] Tres ideas: MLP y SVM empatan arriba; la evaluación es honesta porque separamos por artista;
y el límite está en las características, no en el modelo. Siguiente paso: más datos y características aprendidas.
-->

---
layout: center
class: portada
---

<div class="etiqueta">Fin</div>

# Gracias

<p class="subtitulo">¿Preguntas?</p>

<Onda class="onda" :n="110" />

<div class="autores">
Código y resultados: <b>github.com/Garp02/acoustic-recommendation</b>
</div>
