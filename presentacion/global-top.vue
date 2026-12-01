<script setup lang="ts">
import { computed } from 'vue'
import { useNav } from '@slidev/client'

const { currentPage, currentSlideRoute } = useNav()
const mostrar = computed(() => {
  const clase = currentSlideRoute.value?.meta?.slide?.frontmatter?.class
  return currentPage.value > 1 && !String(clase ?? '').includes('portada')
})
</script>

<template>
  <div v-if="mostrar" class="pie">
    <div class="texto">
      <span>CLASIFICACIÓN DE GÉNERO MUSICAL Y RECOMENDACIÓN POR SIMILITUD ACÚSTICA - fma_small</span>
      <span>{{ currentPage }}</span>
    </div>
    <div class="franja" />
  </div>
</template>
