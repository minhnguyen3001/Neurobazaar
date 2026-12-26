import { defineConfig } from 'vite';
import vue from '@vitejs/plugin-vue';
import vuetify from 'vite-plugin-vuetify';
import { resolve } from 'path';

export default defineConfig({
  plugins: [
    vue(),
    vuetify({ autoImport: true }),
  ],
  root: resolve(import.meta.dirname, './static/src'),
  base: '/static/',
  server: {
    host: 'localhost',
    port: 5173,
    open: false,
    watch: {
      usePolling: true,
      disableGlobbing: false,
    },
  },
  resolve: {
    alias: {
      vue: 'vue/dist/vue.esm-bundler.js',
    },
    extensions: ['.js', '.json'],
  },
  build: {
    outDir: resolve(import.meta.dirname, './static/dist'),
    assetsDir: '',
    manifest: true,
    emptyOutDir: true,
    target: 'es2015',
    // Without this the CSS is rewritten for ES2015-era browsers and grows from 0.6 MB to 2.2 MB
    cssTarget: 'esnext',
    rolldownOptions: {
      input: {
        main: resolve(import.meta.dirname, './static/src/js/main.js'),
      },
      output: {
        chunkFileNames: undefined,
      },
    },
  },
});
