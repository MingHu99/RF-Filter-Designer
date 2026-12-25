import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, '.', '')
  const backendPort = env.VITE_BACKEND_PORT || '8000'
  return {
    plugins: [react(), tailwindcss()],
    esbuild: {
      drop: ['debugger'],
    },
    build: {
      sourcemap: false,
      chunkSizeWarningLimit: 750,
      rollupOptions: {
        output: {
          manualChunks(id) {
            if (id.includes('node_modules')) {
              if (id.includes('echarts') || id.includes('zrender')) return 'vendor-echarts'
              if (id.includes('three')) return 'vendor-three'
              if (id.includes('@xyflow')) return 'vendor-xyflow'
              if (id.includes('react') || id.includes('zustand') || id.includes('lucide-react')) {
                return 'vendor-react'
              }
            }
          },
        },
      },
    },
    server: {
      host: true,
      port: 5173,
      strictPort: true,
      proxy: {
        '/api': {
          target: `http://127.0.0.1:${backendPort}`,
          changeOrigin: true,
        },
        '/ws': {
          target: `ws://127.0.0.1:${backendPort}`,
          ws: true,
        },
      },
    },
  }
})
