import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Relative base: the static build works under any host path.
export default defineConfig({ base: './', plugins: [react()] })
