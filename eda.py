import zipfile
import librosa
import numpy as np
import pandas as pd
import librosa.display
import urllib.request
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap

from pathlib import Path

semilla = 43
data = 'data/fma_metadata/'
audio = 'data/fma_small/'
url = 'https://os.unil.cloud.switch.ch/fma/fma_metadata.zip'
figuras = 'img/'
small = 'small'
frecuencia = 22050
duracion = 30
umbral = 0.95
representativas = ['spectral_centroid', 'zcr', 'rmse', 'mfcc']
tonos = [0, 1, 2, 3, 4, 5, 6, 9]


def descargar_metadatos(ruta: str = data, url: str = url) -> None:
    """Descarga y descomprime fma_metadata.zip si tracks.csv o features.csv no existen."""
    destino = Path(ruta)

    if (destino / 'tracks.csv').exists() and (destino / 'features.csv').exists(): return

    archivo = destino.parent / 'fma_metadata.zip'
    archivo.parent.mkdir(parents = True, exist_ok = True)

    if not archivo.exists():
        print(f'Descargando {url}')
        urllib.request.urlretrieve(url, archivo)

    with zipfile.ZipFile(archivo) as zip: zip.extractall(destino.parent)

def cargar_tracks(ruta: str = data) -> pd.DataFrame:
    """Lee solo tracks.csv, que es mucho más ligero que features.csv."""
    df = pd.read_csv(ruta + 'tracks.csv', index_col = 0, header = [0, 1])
    
    return df 

def cargar_datos(ruta: str = data) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lee tracks.csv y features.csv desde la ruta indicada."""
    tracks = cargar_tracks(ruta)
    features = pd.read_csv(ruta + 'features.csv', index_col=0, header=[0, 1, 2])
    
    return tracks, features

def filtrar_subconjunto(tracks: pd.DataFrame, features: pd.DataFrame, subset: str = small,) -> tuple:
    """Separa las características y los géneros de las pistas del subconjunto."""
    mascara = tracks['set']['subset'] == subset
    X = features.loc[mascara]
    y = tracks.loc[mascara, ('track', 'genre_top')]

    return X, y

def resumen(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Imprime dimensiones, nulos y distribución de géneros; devuelve estadísticas descriptivas."""
    print('Dimensiones:', X.shape)
    print('Nulos:', X.isna().sum().sum())
    print(y.value_counts())

    return X.describe().T

def ruta_audio(track_id: int, carpeta: str = audio) -> Path:
    """Devuelve la ruta del MP3 de una pista según la estructura de carpetas de FMA."""
    nombre = f'{track_id:06d}'
    return Path(carpeta) / nombre[:3] / f'{nombre}.mp3'

def muestrear_ids(tracks: pd.DataFrame, n: int = 5, seed: int = semilla, subset: str = small) -> list[int]:
    """Elige n identificadores aleatorios del subconjunto con semilla fija."""
    mascara = tracks['set']['subset'] == subset

    return tracks.loc[mascara].sample(n, random_state=seed).index.tolist()

def analizar_audio(ruta: Path, frecuencia: int = frecuencia, duracion: float = duracion) -> dict[str, float]:
    """Calcula estadísticas espectrales, temporales y de ritmo de un archivo de audio."""
    y, sr = librosa.load(ruta, sr = frecuencia, mono = True, duration = duracion)
    centroide = librosa.feature.spectral_centroid(y = y, sr = sr)[0]
    ancho = librosa.feature.spectral_bandwidth(y = y, sr = sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y = y, sr = sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    rms = librosa.feature.rms(y = y)[0]
    mfcc = librosa.feature.mfcc(y = y, sr = sr, n_mfcc = 13).mean(axis = 1)
    tempo, _ = librosa.beat.beat_track(y = y, sr = sr)

    resultado = {
        'duracion_s': float(librosa.get_duration(y = y, sr = sr)),
        'pico': float(np.max(np.abs(y))),
        'rms_medio': float(rms.mean()),
        'centroide_medio': float(centroide.mean()),
        'ancho_banda_medio': float(ancho.mean()),
        'rolloff_medio': float(rolloff.mean()),
        'zcr_medio': float(zcr.mean()),
        'tempo_bpm': float(np.atleast_1d(tempo)[0]),
    }

    for i, valor in enumerate(mfcc, start = 1): resultado[f'mfcc_{i}'] = float(valor)
    
    return resultado

def analizar_muestra(ids: list[int], carpeta: str = audio) -> pd.DataFrame:
    """Aplica analizar_audio a varias pistas y omite las que no existen en disco."""
    filas = {}

    for track_id in ids:
    
        ruta = ruta_audio(track_id, carpeta)
    
        if ruta.exists(): filas[track_id] = analizar_audio(ruta)
    
        else: print(f'No encontrado: {ruta}')
    
    return pd.DataFrame.from_dict(filas, orient = 'index')

def paleta(generos: list[str]) -> dict[str, tuple]:
    """Asigna a cada género un color fijo de la paleta tab10, sin el gris, para usarlo en todas las gráficas."""
    return {genero: plt.cm.tab10(tonos[i]) for i, genero in enumerate(sorted(generos))}

def muestrear_por_genero(tracks: pd.DataFrame, seed: int = semilla, subset: str = small) -> dict[str, int]:
    """Elige con semilla fija una pista con audio en disco de cada género del subconjunto."""
    mascara = tracks['set']['subset'] == subset
    generos = tracks.loc[mascara, ('track', 'genre_top')]
    elegidas = {}

    for genero in sorted(generos.unique()):

        candidatas = generos[generos == genero].sample(frac = 1, random_state = seed).index
        existentes = [track_id for track_id in candidatas if ruta_audio(track_id).exists()]

        if existentes: elegidas[genero] = existentes[0]

        else: print(f'Sin audio para {genero}')

    return elegidas

def graficar_pista(ruta: Path, salida: Path, genero: str, color: tuple, frecuencia: int = frecuencia, duracion: float = duracion) -> None:
    """Guarda una figura con la forma de onda, la energía RMS y el espectrograma de mel de una pista con el color de su género."""
    y, sr = librosa.load(ruta, sr = frecuencia, mono = True, duration = duracion)
    mel = librosa.feature.melspectrogram(y = y, sr = sr)
    mel_db = librosa.power_to_db(mel, ref = np.max)
    rms = librosa.feature.rms(y = y)[0]
    tiempos = librosa.times_like(rms, sr = sr)
    mapa = LinearSegmentedColormap.from_list(genero, ['black', color, 'white'])

    fig, ejes = plt.subplots(2, 1, figsize = (10, 7), sharex = True)
    fig.suptitle(f'{genero}: pista {ruta.stem} - muestreo de {duracion} s a {sr} Hz', fontsize = 13)

    librosa.display.waveshow(y, sr = sr, ax = ejes[0], color = color, alpha = 0.6)
    ejes[0].plot(tiempos, rms, color = 'black', linewidth = 1.5, label = 'Energía RMS')
    ejes[0].set(title = 'Forma de onda y energía', xlabel = '', ylabel = 'Amplitud')
    ejes[0].legend(loc = 'upper right')
    ejes[0].grid(alpha = 0.3)

    img = librosa.display.specshow(mel_db, sr = sr, x_axis = 'time', y_axis = 'mel', ax = ejes[1], cmap = mapa)
    cbar = fig.colorbar(img, ax = ejes[1], format = '%+2.0f dB')
    cbar.set_label('Intensidad (dB respecto al máximo)')
    ejes[1].set(title = 'Espectrograma de mel', xlabel = 'Tiempo (s)', ylabel = 'Frecuencia (Hz, escala mel)')

    fig.tight_layout(rect = (0, 0, 1, 0.96))
    salida.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(salida, dpi = 120)
    plt.close(fig)

def graficar_pistas(tracks: pd.DataFrame, colores: dict[str, tuple], carpeta: str = figuras, seed: int = semilla) -> pd.DataFrame:
    """Analiza y grafica una pista de cada género; devuelve la tabla de sus características de audio."""
    elegidas = muestrear_por_genero(tracks, seed)

    for genero, track_id in elegidas.items(): graficar_pista(ruta_audio(track_id), Path(carpeta) / f'pista_{genero.lower()}.png', genero, colores[genero])

    tabla = analizar_muestra(list(elegidas.values()))
    tabla.insert(0, 'genero', list(elegidas.keys()))

    return tabla

def tipos_variables(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Agrupa las variables explicativas por familia e indica su tipo, estadísticos y cantidad."""
    columnas = X.columns.to_frame(index = False)
    columnas['tipo'] = X.dtypes.astype(str).values
    tabla = columnas.groupby('feature').agg(variables = ('number', 'size'), tipo = ('tipo', 'first'), estadisticos = ('statistics', lambda s: ', '.join(sorted(s.unique()))))
    tabla.loc['genre_top'] = [1, f'categórica nominal ({y.nunique()} clases)', 'objetivo']

    return tabla

def contar_atipicos(X: pd.DataFrame, factor: float = 1.5) -> pd.Series:
    """Calcula la proporción de valores fuera del rango intercuartílico extendido por familia de variables."""
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    rango = q3 - q1
    fuera = (X < q1 - factor * rango) | (X > q3 + factor * rango)

    return fuera.mean().groupby(level = 'feature').mean().sort_values(ascending = False)

def correlacion(X: pd.DataFrame) -> pd.DataFrame:
    """Calcula la correlación de Pearson entre la media del primer coeficiente de cada familia."""
    familias = X.columns.get_level_values('feature').unique()
    columnas = [(familia, 'mean', '01') for familia in familias]
    medias = X[columnas]
    medias.columns = familias

    return medias.corr()

def pares_correlacionados(X: pd.DataFrame, umbral: float = umbral) -> int:
    """Cuenta los pares de variables cuya correlación absoluta supera el umbral."""
    corr = np.abs(np.corrcoef(X.values, rowvar = False))
    superior = np.triu(corr, k = 1)

    return int((superior > umbral).sum())

def graficar_generos(y: pd.Series, salida: Path, colores: dict[str, tuple]) -> None:
    """Guarda una gráfica de barras con el número de pistas por género, cada una con el color de su género."""
    conteo = y.value_counts().sort_index()

    fig, eje = plt.subplots(figsize = (9, 5))
    eje.bar(conteo.index.tolist(), conteo.to_numpy(), color = [colores[genero] for genero in conteo.index])
    eje.set(title = 'Distribución de géneros en fma_small', xlabel = 'Género', ylabel = 'Número de pistas')
    eje.tick_params(axis = 'x', rotation = 30)
    eje.grid(axis = 'y', alpha = 0.3)

    fig.tight_layout()
    salida.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(salida, dpi = 120)
    plt.close(fig)

def graficar_correlacion(corr: pd.DataFrame, salida: Path) -> None:
    """Guarda un mapa de calor con la matriz de correlación de las variables representativas."""
    fig, eje = plt.subplots(figsize = (9, 8))
    eje.imshow(corr.values, cmap = 'coolwarm', vmin = -1, vmax = 1)

    eje.set_xticks(range(len(corr)), corr.columns, rotation = 45, ha = 'right')
    eje.set_yticks(range(len(corr)), corr.index)
    eje.set_title('Correlación entre familias de características (media, coeficiente 01)')

    for i in range(len(corr)):

        for j in range(len(corr)): eje.text(j, i, f'{corr.iat[i, j]:.2f}', ha = 'center', va = 'center', fontsize = 7)

    fig.tight_layout()
    salida.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(salida, dpi = 120)
    plt.close(fig)

def graficar_cajas(X: pd.DataFrame, y: pd.Series, carpeta: str, colores: dict[str, tuple], familias: list[str] = representativas) -> None:
    """Guarda un diagrama de caja por género para la media del primer coeficiente de cada familia, en imágenes separadas."""
    generos = sorted(y.unique())

    for familia in familias:

        valores = X[(familia, 'mean', '01')]

        fig, eje = plt.subplots(figsize = (9, 5))
        cajas = eje.boxplot([valores[y == genero] for genero in generos], tick_labels = generos, patch_artist = True, medianprops = {'color': 'black'}, flierprops = {'markersize': 2})

        for caja, genero in zip(cajas['boxes'], generos): caja.set(facecolor = colores[genero], alpha = 0.7)

        eje.set(title = f'Distribución por género de {familia} (media)', xlabel = 'Género', ylabel = 'Valor')
        eje.tick_params(axis = 'x', rotation = 30)
        eje.grid(axis = 'y', alpha = 0.3)

        fig.tight_layout()
        salida = Path(carpeta) / f'cajas_{familia}.png'
        salida.parent.mkdir(parents = True, exist_ok = True)
        fig.savefig(salida, dpi = 120)
        plt.close(fig)

def explorar(X: pd.DataFrame, y: pd.Series, carpeta: str = figuras) -> dict[str, pd.DataFrame]:
    """Reporta tipos, nulos, atípicos y correlaciones del subconjunto y guarda sus visualizaciones."""
    descriptivas = resumen(X, y)
    tipos = tipos_variables(X, y)
    atipicos = contar_atipicos(X)
    corr = correlacion(X)

    print(tipos)
    print('Proporción de atípicos por familia (criterio 1.5 IQR):')
    print(atipicos.round(4))
    print(f'Pares con |r| > {umbral}:', pares_correlacionados(X))

    colores = paleta(y.unique().tolist())
    graficar_generos(y, Path(carpeta) / 'generos.png', colores)
    graficar_correlacion(corr, Path(carpeta) / 'correlacion.png')
    graficar_cajas(X, y, carpeta, colores)

    return {'descriptivas': descriptivas, 'tipos': tipos, 'atipicos': atipicos.to_frame('proporcion'), 'correlacion': corr}

def main() -> pd.DataFrame:

    """Explora las características del subconjunto y analiza y grafica una pista de cada género."""
    descargar_metadatos()
    tracks, features = cargar_datos()
    X, y = filtrar_subconjunto(tracks, features)
    explorar(X, y)

    tabla = graficar_pistas(tracks, paleta(y.unique().tolist()))
    print(tabla.T)

    return tabla

if __name__ == '__main__':
    
    main()