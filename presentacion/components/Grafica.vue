<script setup lang="ts">
import { computed } from 'vue'
import datos from '../data/graficas.json'

const props = defineProps<{ tipo: 'roc' | 'precision_recall' | 'roc_generos' | 'confusion' | 'correlacion' | 'aprendizaje'; modelo?: string }>()

// Los mismos colores que usa el resto de la presentación para modelos y géneros.
const modelos: Record<string, { nombre: string; color: string }> = {
  'MLP': { nombre: 'MLP', color: '#22d3ee' },
  'SVM': { nombre: 'SVM', color: '#818cf8' },
  'Regresión logística': { nombre: 'Reg. logística', color: '#e879f9' },
  'k-NN': { nombre: 'k-NN', color: '#fb923c' },
  'Referencia (azar)': { nombre: 'Azar', color: '#64748b' },
}
const generos: Record<string, string> = {
  Electronic: '#1f77b4', Experimental: '#ff7f0e', Folk: '#2ca02c', 'Hip-Hop': '#d62728',
  Instrumental: '#9467bd', International: '#8c564b', Pop: '#e377c2', Rock: '#17becf',
}

const curvas = computed(() => Object.keys(modelos).map(clave => {
  const c = (datos.curvas as Record<string, any>)[clave]
  const roc = props.tipo === 'roc'

  return { nombre: modelos[clave].nombre, color: modelos[clave].color, y: roc ? c.roc : c.pr, valor: roc ? `AUC ${c.auc.toFixed(3)}` : `AP ${c.ap.toFixed(3)}`, grueso: clave === 'MLP' || clave === 'SVM' }
}))

const porGenero = computed(() => Object.entries(datos.roc_clases_mlp).map(([g, c]) => ({ nombre: g, color: generos[g], y: c.tpr, valor: c.auc.toFixed(2) })))

const curvaAprendizaje = computed(() => {
  const a = (datos.aprendizaje as Record<string, any>)[props.modelo ?? 'SVM']

  return {
    x: a.tamano as number[],
    series: [
      { nombre: 'Entrenamiento', color: '#818cf8', y: a.entrenamiento, banda: a.entrenamiento_sd },
      { nombre: 'Validación cruzada', color: '#22d3ee', y: a.validacion, banda: a.validacion_sd },
    ],
  }
})
</script>

<template>
  <Curvas v-if="tipo === 'roc'" :series="curvas" diagonal xlabel="Tasa de falsos positivos" ylabel="Tasa de verdaderos positivos" :columnas="3" />
  <Curvas v-else-if="tipo === 'precision_recall'" :series="curvas" xlabel="Recall" ylabel="Precisión" :columnas="3" />
  <Curvas v-else-if="tipo === 'roc_generos'" :series="porGenero" diagonal xlabel="Tasa de falsos positivos" ylabel="Tasa de verdaderos positivos" :columnas="2" :ancho="300" :alto="250" />
  <Curvas v-else-if="tipo === 'aprendizaje'" :series="curvaAprendizaje.series" :x="curvaAprendizaje.x" :xmin="0" :xmax="6000" :xticks="[0, 1000, 2000, 3000, 4000, 5000, 6000]" marcadores xlabel="Pistas de entrenamiento" ylabel="F1 macro" :columnas="2" :alto="230" />
  <Matriz v-else-if="tipo === 'confusion'" :filas="datos.clases" :valores="datos.confusion_mlp" :colores="generos" xlabel="Género predicho" ylabel="Género real" :proporcion="1.25" etiquetas="4.6rem" />
  <Matriz v-else-if="tipo === 'correlacion'" :filas="datos.correlacion.familias" :valores="datos.correlacion.valores" divergente :proporcion="1.7" etiquetas="5.6rem" />
</template>
