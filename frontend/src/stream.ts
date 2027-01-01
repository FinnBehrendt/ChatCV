export class RequestError extends Error {
  constructor(
    code: string,
    readonly detail?: string,
  ) {
    super(code);
  }
}

// A complete frame triggers the existing authoritative transcript reload.
export async function consumeTurn(response: Response, progress: (id: string) => void) {
  if (!response.body) throw new Error("Missing stream");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let requestId = "";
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
        if (frame.event === "progress" && phase === "content") continue;
        if (frame.event !== phase) throw new Error("Invalid stream");
        switch (phase) {
          case "start":
            requestId = frame.request_id;
            phase = "progress";
            break;
          case "progress":
            progress(requestId);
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
