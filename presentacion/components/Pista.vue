<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import pistas from '../data/pistas.json'

const props = withDefaults(defineProps<{ genero: string; color: string; completa?: boolean }>(), { completa: false })

// Escala de mel de Slaney, la que usa librosa por defecto, para ubicar las marcas de frecuencia.
const mel = (f: number) => f < 1000 ? f / (200 / 3) : 15 + Math.log(f / 1000) / (Math.log(6.4) / 27)

const pista = computed(() => pistas.find(p => p.genero === props.genero)!)
const lienzo = ref<HTMLCanvasElement>()
const n = computed(() => pista.value.maximo.length)
const amplitud = 1.05
const alto = 100

const y = (v: number) => (alto / 2) * (1 - v / amplitud)
const contorno = computed(() => {
  const { maximo, minimo } = pista.value
  const arriba = maximo.map((v, i) => `${i},${y(v).toFixed(1)}`)
  const abajo = minimo.map((v, i) => `${i},${y(v).toFixed(1)}`).reverse()

  return [...arriba, ...abajo].join(' ')
})
const energia = computed(() => pista.value.rms.map((v, i) => `${i},${y(v).toFixed(1)}`).join(' '))
const segundos = computed(() => [0, 5, 10, 15, 20, 25, 30].filter(s => s <= pista.value.duracion))
const frecuencias = [512, 1024, 2048, 4096, 8192].map(f => ({ f, pos: 100 * (1 - mel(f) / mel(11025)) }))

function rgb(hex: string): number[] {
  return [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16))
}

// Mismo mapa que las figuras originales: negro en −80 dB, el color del género a la mitad y blanco en 0 dB.
function mapa(t: number, base: number[]): number[] {
  if (t < 0.5) return base.map(c => c * (t / 0.5))
  return base.map(c => c + (255 - c) * ((t - 0.5) / 0.5))
}

onMounted(() => {
  const datos = pista.value.mel
  const filas = datos.length
  const columnas = datos[0].length
  const ctx = lienzo.value!.getContext('2d')!
  const imagen = ctx.createImageData(columnas, filas)
  const base = rgb(props.color)

  datos.forEach((fila, r) => fila.forEach((db, c) => {
    const [rr, gg, bb] = mapa(1 - db / 80, base)
    const k = ((filas - 1 - r) * columnas + c) * 4
    imagen.data.set([rr, gg, bb, 255], k)
  }))

  ctx.putImageData(imagen, 0, 0)
})
</script>

<template>
  <div class="pista" :class="{ completa }">
    <div v-if="completa" class="titulo">Forma de onda y energía RMS</div>
    <div class="panel onda">
      <div v-if="completa" class="eje-y"><span>+1</span><span>0</span><span>−1</span></div>
      <svg :viewBox="`0 0 ${n - 1} ${alto}`" preserveAspectRatio="none" role="img" :aria-label="`Forma de onda de la pista ${pista.id} (${genero})`">
        <line x1="0" :x2="n - 1" :y1="alto / 2" :y2="alto / 2" class="cero" />
        <polygon :points="contorno" :fill="color" opacity="0.75" />
        <polyline :points="energia" class="rms" />
      </svg>
    </div>
    <div v-if="completa" class="titulo">Espectrograma de mel</div>
    <div class="panel espectro">
      <div v-if="completa" class="eje-y frec">
        <span v-for="m in frecuencias" :key="m.f" :style="{ top: `${m.pos}%` }">{{ m.f }}</span>
      </div>
      <canvas ref="lienzo" :width="pista.mel[0].length" :height="pista.mel.length" :aria-label="`Espectrograma de mel de la pista ${pista.id}`" />
    </div>
    <div v-if="completa" class="eje-x">
      <span v-for="s in segundos" :key="s" :style="{ left: `${(100 * s) / pista.duracion}%` }">{{ s }}</span>
    </div>
    <div v-if="completa" class="notas">
      <span>Tiempo (s)</span>
      <span class="escala"><i class="rms-muestra" /> Energía RMS</span>
      <span class="escala">−80 dB <i class="barra" :style="{ background: `linear-gradient(90deg, #000, ${color}, #fff)` }" /> 0 dB</span>
    </div>
  </div>
</template>

<style scoped>
.pista { display: flex; flex-direction: column; gap: 3px; }
.panel { position: relative; }
.panel svg, .panel canvas { display: block; width: 100%; border-radius: 4px; }
.onda svg { height: 3.2rem; background: rgba(255, 255, 255, 0.03); }
.espectro canvas { height: 4.2rem; }
.cero { stroke: rgba(255, 255, 255, 0.15); stroke-width: 0.6; vector-effect: non-scaling-stroke; }
.rms { fill: none; stroke: #fff; stroke-width: 1.5; vector-effect: non-scaling-stroke; stroke-linejoin: round; }

.completa { padding-left: 2.6rem; }
.completa .onda svg { height: 5.4rem; }
.completa .espectro canvas { height: 8.4rem; }
.titulo { font-size: 0.72rem; color: var(--suave); text-transform: uppercase; letter-spacing: 0.08em; margin-top: 0.2rem; }
.eje-y { position: absolute; left: -2.6rem; top: 0; bottom: 0; width: 2.3rem; display: flex; flex-direction: column; justify-content: space-between; align-items: flex-end; font-size: 0.64rem; color: var(--suave); font-variant-numeric: tabular-nums; }
.eje-y.frec { display: block; }
.eje-y.frec span { position: absolute; right: 0; transform: translateY(-50%); }
.eje-x { position: relative; height: 0.9rem; font-size: 0.64rem; color: var(--suave); font-variant-numeric: tabular-nums; }
.eje-x span { position: absolute; transform: translateX(-50%); }
.notas { display: flex; justify-content: space-between; align-items: center; font-size: 0.7rem; color: var(--suave); margin-top: 0.15rem; }
.notas span { white-space: nowrap; }
.escala { display: inline-flex; align-items: center; gap: 0.35rem; }
.barra { display: inline-block; width: 3rem; height: 0.45rem; border-radius: 2px; }
.rms-muestra { display: inline-block; width: 1rem; height: 2px; background: #fff; }
</style>
