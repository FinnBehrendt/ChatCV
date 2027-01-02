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

test("accepts a complete turn without progress or invented updates", async () => {
  const updates: unknown[] = [];
  await consumeTurn(
    response([start, content, { event: "complete" }]),
    id => updates.push(id),
    change => updates.push(change),
  );
  expect(updates).toEqual([]);
});

test("rejects incomplete or out-of-order turns", async () => {
  const complete = { event: "complete" };
  for (const events of [
    [start, progress, content],
    [start, complete],
    [start, content],
    [content, complete],
    [start, content, progress, complete],
    [start, content, content, complete],
  ]) {
    await expect(consumeTurn(response(events), () => {})).rejects.toThrow();
  }
});

test("only forwards allowlisted stage data from this stream", async () => {
  const updates: unknown[] = [];
  await consumeTurn(response([
    start,
    { ...progress, stage: "request", status: "active", detail: "private" },
    { ...progress, stage: "retrieval", status: "skipped" },
    { ...progress, stage: "endpoint", status: "active" },
    { ...progress, stage: "summary", status: "secret" },
    { ...progress, stage: ["answer"], status: "active" },
    { ...progress, stage: "history", status: "completed", request_id: "old" },
    content, { event: "complete" },
  ]), () => {}, change => updates.push(change));
  expect(updates).toEqual([
    { stage: "request", status: "active" },
    { stage: "retrieval", status: "skipped" },
  ]);
});
