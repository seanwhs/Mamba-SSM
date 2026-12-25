import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Relative base so MambaLab resolves correctly when served from a GitHub Pages
// subpath (website/public/app/ or /<repo>/app/) as well as from a local server.
export default defineConfig({
  base: './',
  plugins: [react()],
  build: {
    target: 'es2020',
    outDir: 'dist',
  },
})
