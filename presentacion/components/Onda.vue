<script setup lang="ts">
const props = withDefaults(defineProps<{ n?: number; alto?: number; ancho?: number }>(), { n: 150, alto: 100, ancho: 1000 })

// Los ocho colores de los géneros, los mismos que usan las gráficas del proyecto.
const colores = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#17becf']

const paso = props.ancho / props.n

const barras = Array.from({ length: props.n }, (_, i) => {
  const t = i / props.n
  const onda = Math.abs(Math.sin(i * 0.37) * 0.5 + Math.sin(i * 0.13 + 1) * 0.35 + Math.sin(i * 0.91) * 0.15)
  const envolvente = 0.28 + 0.72 * Math.pow(Math.sin(Math.PI * t), 0.55)
  const alta = Math.max(4, onda * envolvente * props.alto)

  return { x: i * paso, y: (props.alto - alta) / 2, h: alta, color: colores[Math.min(colores.length - 1, Math.floor(t * colores.length))] }
})
</script>

<template>
  <svg :viewBox="`0 0 ${ancho} ${alto}`" preserveAspectRatio="none" aria-hidden="true">
    <rect v-for="(b, i) in barras" :key="i" :x="b.x" :y="b.y" :width="paso * 0.56" :height="b.h" rx="1.6" :fill="b.color" opacity="0.92" />
  </svg>
</template>
