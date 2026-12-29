// @vitest-environment node
import { createServer } from "node:http";
import { once } from "node:events";
import { expect, test } from "vitest";
import { createServer as createViteServer } from "vite";
import config from "./vite.config";

test("the preview can open the original chat and use its backend routes", async () => {
  const backend = createServer((request, response) => {
    response.end(request.method + " " + request.url);
  });
  backend.listen(0, "127.0.0.1");
  await once(backend, "listening");
  const target = "http://127.0.0.1:" + backend.address().port;
  const proxy = Object.fromEntries(
    Object.keys(config.server.proxy).map((route) => [route, target]),
  );
  let vite;
  try {
    vite = await createViteServer({
      configFile: false,
      base: config.base,
      server: { proxy, host: "127.0.0.1", port: 0, hmr: false },
      optimizeDeps: { noDiscovery: true },
    });
    await vite.listen();
    const origin = "http://127.0.0.1:" + vite.httpServer.address().port;
    for (const [method, path] of [
      ["GET", "/"],
      ["GET", "/api/v1/profile"],
      ["GET", "/auth/status"],
      ["POST", "/auth/login"],
      ["POST", "/auth/logout"],
      ["GET", "/static/default-avatar.png"],
      ["GET", "/resume"],
      ["POST", "/chat"],
      ["DELETE", "/chat/conversation"],
      ["POST", "/summary?style=bullet"],
      ["POST", "/job-match"],
    ]) {
      const response = await fetch(origin + path, { method });
      expect(await response.text(), path).toBe(method + " " + path);
    }
    const preview = await fetch(origin + "/v2/");
    expect(await preview.text()).toContain('id="root"');
  } finally {
    await vite?.close();
    backend.close();
  }
});
