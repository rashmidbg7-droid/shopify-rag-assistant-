

import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  base: "/",
  server: {
    proxy: {
      "/query": {
        target: "http://127.0.0.1:8001",
        changeOrigin: true
      },
      "/health": {
        target: "http://127.0.0.1:8001",
        changeOrigin: true
      },
      "/stats": {
        target: "http://127.0.0.1:8001",
        changeOrigin: true
      }
    }
  }
});
