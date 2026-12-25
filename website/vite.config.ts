import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// GitHub Pages serves sites at https://<user>.github.io/<repo>/, so every asset
// URL must carry the repository base path. CI sets VITE_BASE=/<repo>/; local
// builds default to "/" (see website/README.md for the local subpath check).
const base = process.env.VITE_BASE ?? "/";

export default defineConfig({
  base,
  plugins: [react()],
  build: {
    target: 'es2020',
    outDir: 'dist',
    chunkSizeWarningLimit: 1200,
  },
})
