import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import App from './App'
import { RigorProvider } from './lib/rigor'
import './styles.css'

// GitHub Pages serves the site from /<repo>/ — import.meta.env.BASE_URL carries
// the configured base (set via VITE_BASE in CI, "/" locally).
createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <BrowserRouter basename={import.meta.env.BASE_URL}>
      <RigorProvider>
        <App />
      </RigorProvider>
    </BrowserRouter>
  </StrictMode>,
)
