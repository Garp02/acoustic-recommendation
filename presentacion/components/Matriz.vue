<script setup lang="ts">
import { computed } from 'vue'

const props = withDefaults(defineProps<{
  filas: string[]
  columnas?: string[]
  valores: number[][]
  colores?: Record<string, string>
  divergente?: boolean
  decimales?: number
  xlabel?: string
  ylabel?: string
  rotar?: boolean
  proporcion?: number
  etiquetas?: string
}>(), { divergente: false, decimales: 2, rotar: true, proporcion: 1.35, etiquetas: '4.2rem' })

const cols = computed(() => props.columnas ?? props.filas)

// Secuencial: un solo tono (cian) con opacidad según el valor, como las tablas de calor del resto de la presentación.
// Divergente: cian para valores positivos, rosa para negativos y el fondo del panel en cero.
function fondo(v: number): string {
  if (!props.divergente) return `rgba(34, 211, 238, ${(Math.min(1, v) * 0.9).toFixed(3)})`
  return v >= 0 ? `rgba(34, 211, 238, ${(v * 0.9).toFixed(3)})` : `rgba(232, 121, 249, ${(-v * 0.9).toFixed(3)})`
}

const texto = (v: number) => Math.abs(v) >= 0.45 ? '#fff' : 'var(--suave)'
const fmt = (v: number) => v.toFixed(props.decimales).replace('-', '−')
</script>

<template>
  <div class="matriz">
    <div v-if="ylabel" class="eje-y">{{ ylabel }}</div>
    <div class="cuerpo">
      <div class="rejilla-m" :style="{ gridTemplateColumns: `auto repeat(${cols.length}, 1fr)` }">
        <template v-for="(fila, i) in filas" :key="fila">
          <div class="nombre-f"><i v-if="colores" class="punto" :style="{ background: colores[fila] }" />{{ fila }}</div>
          <div v-for="(v, j) in valores[i]" :key="j" class="celda" :class="{ diagonal: !divergente && i === j }" :style="{ background: fondo(v), color: texto(v), aspectRatio: proporcion }" :title="`${fila} → ${cols[j]}: ${fmt(v)}`">{{ fmt(v) }}</div>
        </template>
        <div />
        <div v-for="c in cols" :key="c" class="nombre-c" :class="{ rotar }" :style="rotar ? { height: etiquetas } : {}"><span>{{ c }}</span></div>
      </div>
      <div v-if="xlabel" class="eje-x">{{ xlabel }}</div>
    </div>
  </div>
</template>

<style scoped>
.matriz { display: flex; align-items: center; gap: 0.3rem; }
.cuerpo { flex: 1; }
.rejilla-m { display: grid; gap: 2px; font-size: 0.7rem; }
.nombre-f { display: flex; align-items: center; justify-content: flex-end; gap: 0.3rem; padding-right: 0.35rem; color: var(--texto); white-space: nowrap; }
.celda { display: flex; align-items: center; justify-content: center; border-radius: 3px; font-variant-numeric: tabular-nums; font-weight: 600; outline: 1px solid rgba(255, 255, 255, 0.04); }
.celda.diagonal { outline: 1.5px solid rgba(255, 255, 255, 0.55); outline-offset: -1.5px; }
.nombre-c { color: var(--suave); text-align: center; white-space: nowrap; padding-top: 0.2rem; }
.nombre-c.rotar { position: relative; }
.nombre-c.rotar span { position: absolute; top: 0.25rem; right: 50%; transform-origin: right center; transform: rotate(-45deg); }
.eje-x { text-align: center; font-size: 0.7rem; color: var(--suave); text-transform: uppercase; letter-spacing: 0.08em; margin-top: 0.1rem; }
.eje-y { writing-mode: vertical-rl; transform: rotate(180deg); font-size: 0.7rem; color: var(--suave); text-transform: uppercase; letter-spacing: 0.08em; }
.punto { display: inline-block; width: 0.5rem; height: 0.5rem; border-radius: 50%; flex: none; }
</style>
