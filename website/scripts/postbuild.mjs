// Post-build step for GitHub Pages support.
// 1. Copy dist/index.html -> dist/404.html so client-side routes (React Router
//    with BrowserRouter) resolve on a hard refresh of any deep link.
// 2. Ensure .nojekyll exists so GitHub Pages serves the dist/ tree verbatim
//    (no Jekyll processing that would ignore underscore-prefixed files).
import { copyFileSync, existsSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

const dist = join(process.cwd(), 'dist')
if (!existsSync(join(dist, 'index.html'))) {
  console.error('postbuild: dist/index.html not found — run `vite build` first.')
  process.exit(1)
}
copyFileSync(join(dist, 'index.html'), join(dist, '404.html'))
writeFileSync(join(dist, '.nojekyll'), '')
console.log('postbuild: wrote dist/404.html and dist/.nojekyll')
