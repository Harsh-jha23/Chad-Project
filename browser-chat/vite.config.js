import { defineConfig } from 'vite';

// The model files are large (~125 MB int8). We serve them as static assets from
// public/models/chad-v2 and DON'T let Vite try to inline/transform them.
//
// COOP/COEP headers below enable cross-origin isolation -> multi-threaded WASM
// (faster CPU fallback). They are NOT required: the app runs fine without them
// (WebGPU, or single-threaded WASM). If you self-host the ONNX runtime wasm,
// keep these; the default CDN wasm load also works because we don't force COEP
// to 'require-corp' on the response of cross-origin scripts at runtime.
export default defineConfig({
  base: './',
  server: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    },
  },
  preview: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    },
  },
  worker: {
    format: 'es',
  },
  optimizeDeps: {
    exclude: ['@huggingface/transformers'],
  },
  build: {
    target: 'esnext',
  },
});
