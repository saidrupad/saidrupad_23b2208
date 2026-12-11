import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev server proxies the API and the WebSocket to the FastAPI backend (default 127.0.0.1:8000).
const backend = process.env.BACKEND_URL ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": backend,
      "/ws": { target: backend.replace(/^http/, "ws"), ws: true },
    },
  },
  build: { outDir: "dist", sourcemap: false, target: "es2022" },
});
