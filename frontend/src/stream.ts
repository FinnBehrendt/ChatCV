export class RequestError extends Error {
  constructor(
    code: string,
    readonly detail?: string,
  ) {
    super(code);
  }
}

const stages = ["request", "retrieval", "answer", "summary", "history"] as const;
const statuses = ["active", "completed", "skipped", "failed", "cancelled"] as const;
export type Change = { stage: typeof stages[number]; status: typeof statuses[number] };

// A complete frame triggers the existing authoritative transcript reload.
export async function consumeTurn(
  response: Response,
  progress: (id: string) => void,
  report?: (change: Change) => void,
) {
  if (!response.body) throw new Error("Missing stream");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let requestId = "";
  let progressStarted = false;
  let pending = "";
  let phase = "start";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        if (phase === "finished" && !pending) return;
        throw new Error("Incomplete answer");
      }
      const lines = (pending + value).split("\n");
      pending = lines.pop() ?? "";
      for (const line of lines) {
        const frame = JSON.parse(line);
        if (frame.event === "error") {
          throw new RequestError(frame.code ?? String(frame.status), frame.detail);
        }
        // Progress is optional and can repeat only between start and content.
        if (frame.event === "progress" && phase === "content") {
          if (!progressStarted) {
            progressStarted = true;
            progress(requestId);
          }
          if (
            stages.includes(frame.stage) &&
            statuses.includes(frame.status) &&
            (frame.request_id === undefined || frame.request_id === requestId)
          ) {
            report?.({ stage: frame.stage, status: frame.status });
          }
          continue;
        }
        if (frame.event !== phase) throw new Error("Invalid stream");
        switch (phase) {
          case "start":
            requestId = frame.request_id;
            phase = "content";
            break;
          case "content": phase = "complete"; break;
          case "complete": phase = "finished"; break;
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}
