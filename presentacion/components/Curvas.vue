<script setup lang="ts">
import { computed } from 'vue'

interface Serie { nombre: string; color: string; y: number[]; banda?: number[]; valor?: string; grueso?: boolean }

const props = withDefaults(defineProps<{
  series: Serie[]
  x?: number[]
  xmin?: number
  xmax?: number
  ymin?: number
  ymax?: number
  xticks?: number[]
  yticks?: number[]
  xlabel?: string
  ylabel?: string
  diagonal?: boolean
  marcadores?: boolean
  alto?: number
  columnas?: number
  ancho?: number
}>(), { xmin: 0, xmax: 1, ymin: 0, ymax: 1, xticks: () => [0, 0.2, 0.4, 0.6, 0.8, 1], yticks: () => [0, 0.2, 0.4, 0.6, 0.8, 1], diagonal: false, marcadores: false, alto: 250, columnas: 3, ancho: 400 })

const m = { izq: 40, der: 10, arr: 8, aba: 34 }

const sx = (v: number) => m.izq + ((v - props.xmin) / (props.xmax - props.xmin)) * (props.ancho - m.izq - m.der)
const sy = (v: number) => props.alto - m.aba - ((v - props.ymin) / (props.ymax - props.ymin)) * (props.alto - m.arr - m.aba)
const xs = (s: Serie) => props.x ?? s.y.map((_, i) => props.xmin + (i / (s.y.length - 1)) * (props.xmax - props.xmin))
const fmt = (v: number) => Number.isInteger(v) ? String(v).replace(/\B(?=(\d{3})+(?!\d))/g, '\u2009') : v.toFixed(1)

const trazos = computed(() => props.series.map(s => {
  const x = xs(s)
  const linea = s.y.map((v, i) => `${sx(x[i]).toFixed(1)},${sy(v).toFixed(1)}`).join(' ')
  const banda = s.banda
    ? [...s.y.map((v, i) => `${sx(x[i]).toFixed(1)},${sy(v + s.banda![i]).toFixed(1)}`), ...s.y.map((v, i) => `${sx(x[i]).toFixed(1)},${sy(v - s.banda![i]).toFixed(1)}`).reverse()].join(' ')
    : null
  const puntos = s.y.map((v, i) => ({ cx: sx(x[i]), cy: sy(v), titulo: `${s.nombre} - ${fmt(x[i])}: ${v.toFixed(3)}` }))

  return { ...s, linea, banda: banda, puntos }
}))
</script>

<template>
  <div class="curvas">
    <svg :viewBox="`0 0 ${ancho} ${alto}`" role="img" :aria-label="`${ylabel} contra ${xlabel}`">
      <g class="rejilla-g">
        <line v-for="t in yticks" :key="`y${t}`" :x1="m.izq" :x2="ancho - m.der" :y1="sy(t)" :y2="sy(t)" />
      </g>
      <g class="ejes">
        <text v-for="t in yticks" :key="`ty${t}`" :x="m.izq - 6" :y="sy(t) + 3.5" text-anchor="end">{{ fmt(t) }}</text>
        <text v-for="t in xticks" :key="`tx${t}`" :x="sx(t)" :y="alto - m.aba + 14" text-anchor="middle">{{ fmt(t) }}</text>
        <text :x="(m.izq + ancho - m.der) / 2" :y="alto - 4" text-anchor="middle" class="titulo-eje">{{ xlabel }}</text>
        <text :transform="`translate(11 ${(m.arr + alto - m.aba) / 2}) rotate(-90)`" text-anchor="middle" class="titulo-eje">{{ ylabel }}</text>
        <line :x1="m.izq" :x2="ancho - m.der" :y1="sy(ymin)" :y2="sy(ymin)" class="base" />
      </g>
      <line v-if="diagonal" :x1="sx(0)" :y1="sy(0)" :x2="sx(1)" :y2="sy(1)" class="diagonal" />
      <g v-for="t in trazos" :key="t.nombre">
        <polygon v-if="t.banda" :points="t.banda" :fill="t.color" opacity="0.18" />
        <polyline :points="t.linea" :stroke="t.color" :stroke-width="t.grueso ? 2.6 : 2" fill="none" stroke-linejoin="round" stroke-linecap="round">
          <title>{{ t.nombre }}{{ t.valor ? ` - ${t.valor}` : '' }}</title>
        </polyline>
        <template v-if="marcadores">
          <circle v-for="(p, i) in t.puntos" :key="i" :cx="p.cx" :cy="p.cy" r="4" :fill="t.color" stroke="var(--fondo)" stroke-width="2">
            <title>{{ p.titulo }}</title>
          </circle>
        </template>
      </g>
    </svg>
    <div class="leyenda" :style="{ gridTemplateColumns: `repeat(${columnas}, auto)` }">
      <span v-for="s in series" :key="s.nombre"><i :style="{ background: s.color }" />{{ s.nombre }}<b v-if="s.valor">{{ s.valor }}</b></span>
    </div>
  </div>
</template>

<style scoped>
.curvas svg { display: block; width: 100%; overflow: visible; }
.rejilla-g line { stroke: rgba(255, 255, 255, 0.07); stroke-width: 1; }
.ejes text { fill: var(--suave); font-size: 10.5px; font-variant-numeric: tabular-nums; }
.ejes .titulo-eje { font-size: 11px; letter-spacing: 0.04em; }
.ejes .base { stroke: rgba(255, 255, 255, 0.25); stroke-width: 1; }
.diagonal { stroke: rgba(255, 255, 255, 0.3); stroke-width: 1.2; stroke-dasharray: 4 4; }
.leyenda { display: grid; justify-content: center; column-gap: 1rem; row-gap: 0.1rem; margin-top: 0.3rem; font-size: 0.74rem; color: var(--texto); }
.leyenda span { display: inline-flex; align-items: center; gap: 0.35rem; white-space: nowrap; }
.leyenda i { display: inline-block; width: 0.85rem; height: 3px; border-radius: 2px; }
.leyenda b { color: var(--suave); font-weight: 600; font-variant-numeric: tabular-nums; }
</style>
