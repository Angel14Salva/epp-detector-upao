import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// En desarrollo, Vite reenvía las llamadas a la API (puerto 8000).
// En producción, la misma API sirve el frontend compilado (web/dist).
const API = "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    host: true,
    proxy: {
      "/health": API,
      "/detect": API,
      "/explain": API,
      "/ws": { target: API, ws: true },
    },
  },
});
