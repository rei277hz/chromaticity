import { defineConfig } from "vite";
export default defineConfig({
  // Keep production assets usable when the site is hosted in a subfolder.
  base: "./",
  server: { host: true, port: 5173 },
  // The image worker imports this after startup. Discover it up front so
  // Vite doesn't reload the page during the first render.
  optimizeDeps: { include: ["libheif-js/wasm-bundle"] },
  build: {
    target: "es2022",
  },
});
