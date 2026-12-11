import { defineConfig } from 'vite'

export default defineConfig({
  server: {
    host: '127.0.0.1',
    port: 5174,
    strictPort: true,
    proxy: { '/student-api': { target: 'http://127.0.0.1:8767', changeOrigin: true, rewrite: path => path.replace(/^\/student-api/, '') } }
  },
  base: '/',
  publicDir: 'public',
  build: {
    outDir: 'dist',
    assetsDir: 'assets'
  }
}) 
