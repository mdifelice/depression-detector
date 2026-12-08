import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Backend routes proxied in dev (mirrors nginx.conf in production).
const backend = process.env.BACKEND_URL ?? 'http://localhost:8000'
const proxied = ['/auth', '/datasets', '/models', '/users', '/static', '/health']

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: Object.fromEntries(
      proxied.map((p) => [p, { target: backend, changeOrigin: true }]),
    ),
    watch: { usePolling: process.env.CHOKIDAR_USEPOLLING === 'true' },
  },
})
