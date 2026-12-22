import { defineConfig } from 'vite';

// Relative paths, so the build works at any address (GitHub Pages serves it under /sankalpa/).
export default defineConfig({ base: './', build: { chunkSizeWarningLimit: 900 } });
