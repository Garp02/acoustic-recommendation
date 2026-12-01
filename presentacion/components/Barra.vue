<script setup lang="ts">
const props = withDefaults(defineProps<{
  nombre: string
  valor: number
  bajo?: number
  alto?: number
  color?: string
  max?: number
  decimales?: number
}>(), { color: '#22d3ee', max: 0.6, decimales: 3 })

const pct = (v: number) => `${((v / props.max) * 100).toFixed(2)}%`
</script>

<template>
  <div class="fila">
    <div class="nombre">{{ nombre }}</div>
    <div class="pista">
      <div class="relleno" :style="{ width: pct(valor), background: color }" />
      <div v-if="bajo !== undefined && alto !== undefined" class="ic" :style="{ left: pct(bajo), width: `calc(${pct(alto)} - ${pct(bajo)})` }" />
    </div>
    <div class="numero">{{ valor.toFixed(decimales) }}</div>
  </div>
</template>

<style scoped>
.fila { display: grid; grid-template-columns: 11rem 1fr 3.8rem; align-items: center; gap: 0.8rem; margin: 0.5rem 0; }
.nombre { font-size: 1rem; text-align: right; color: #e8ecf5; }
.pista { position: relative; height: 1.25rem; background: rgba(255, 255, 255, 0.06); border-radius: 5px; }
.relleno { height: 100%; border-radius: 5px; opacity: 0.9; }
.ic { position: absolute; top: 50%; height: 2px; background: #fff; transform: translateY(-50%); }
.ic::before, .ic::after { content: ''; position: absolute; top: -4px; width: 2px; height: 10px; background: #fff; }
.ic::before { left: 0; }
.ic::after { right: 0; }
.numero { font-size: 1rem; font-weight: 700; font-variant-numeric: tabular-nums; }
</style>
