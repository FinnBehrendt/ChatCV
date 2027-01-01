import { expect, test } from "vitest";
import { consumeTurn } from "./stream";

function response(events: unknown[]) {
  const bytes = new TextEncoder().encode(events.map(e => JSON.stringify(e) + "\n").join(""));
  return new Response(new ReadableStream({
    start(controller) {
      for (const byte of bytes) controller.enqueue(Uint8Array.of(byte));
      controller.close();
    },
  }));
}

const start = { event: "start", request_id: "one" };
const progress = { event: "progress" };
const content = { event: "content", turn: { text: "München" } };

test("decodes split UTF-8 and waits for completion before restoring the chat", async () => {
  const ids: string[] = [];
  await consumeTurn(response([start, progress, progress, content, { event: "complete" }]), id => ids.push(id));
  expect(ids).toEqual(["one"]);
});

test("rejects incomplete or out-of-order turns", async () => {
  for (const events of [[start, progress, content], [start, { event: "complete" }]]) {
    await expect(consumeTurn(response(events), () => {})).rejects.toThrow();
  }
});
