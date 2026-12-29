import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vite";

export default defineConfig({
  base: "/v2/",
  plugins: [tailwindcss()],
  server: {
    proxy: { "/api": "http://127.0.0.1:8000", "^/$": "http://127.0.0.1:8000" },
  },
});
