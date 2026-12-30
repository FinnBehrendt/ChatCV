import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vite";

export default defineConfig({
  base: "/v2/",
  plugins: [tailwindcss()],
  server: {
    proxy: {
      // The original chat uses root-relative URLs even when opened from /v2/.
      "^/(?:[?]|$)": "http://127.0.0.1:8000",
      "^/(api|auth|chat|static|resume|summary|job-match)(?:/|[?]|$)":
        "http://127.0.0.1:8000",
    },
  },
});
