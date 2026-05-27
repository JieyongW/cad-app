import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// API base — override in dev or production via VITE_API_BASE
const API = process.env.VITE_API_BASE || "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: API, changeOrigin: true },
      "/ws":  { target: API.replace(/^http/, "ws"), ws: true, changeOrigin: true },
    },
  },
});
