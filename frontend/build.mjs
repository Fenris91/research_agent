// Builds the workspace editor bundle and copies htmx into the Python package.
//
//   npm run build     one-off, minified
//   npm run watch     rebuild on change, unminified

import { copyFile, mkdir } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import * as esbuild from 'esbuild'

const here = dirname(fileURLToPath(import.meta.url))
const out = join(here, '..', 'src', 'research_agent', 'web', 'static', 'vendor')
const watch = process.argv.includes('--watch')

await mkdir(out, { recursive: true })
await copyFile(join(here, 'node_modules/htmx.org/dist/htmx.min.js'), join(out, 'htmx.min.js'))
await copyFile(join(here, 'node_modules/htmx-ext-sse/dist/sse.min.js'), join(out, 'htmx-sse.min.js'))

const options = {
  entryPoints: [join(here, 'src/main.js')],
  outfile: join(out, 'workspace.js'),
  bundle: true,
  format: 'iife',
  target: 'es2022',
  minify: !watch,
  sourcemap: watch ? 'inline' : false,
  legalComments: 'none',
  logLevel: 'info',
}

if (watch) {
  const context = await esbuild.context(options)
  await context.watch()
} else {
  await esbuild.build(options)
}
