import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'

export default defineConfig(({ command, mode, isPreview }) => {
  const env = loadEnv(mode, process.cwd(), '')
  return {
    base: command === 'build' || isPreview ? '/FlexiVL/' : '/',
    plugins: [react()],
    build: { rollupOptions: { output: { manualChunks: { charts: ['recharts'] } } } },
    server: {
      fs: { allow: ['.', '../docs/experiment_summary.json'] },
      proxy: {
        '/__gradio': {
          target: env.FLEXIVL_GRADIO_PROXY || 'http://127.0.0.1:7860',
          changeOrigin: true,
          rewrite: (path) => path.replace(/^\/__gradio/, ''),
        },
      },
    },
    preview: { proxy: {} },
  }
})
