import type { Change } from "./stream";
import { consumeTurn, RequestError } from "./stream";
import { useCallback, useEffect, useRef, useState } from "react";
import type { components } from "./api";

type Access = "loading" | "guest" | "member" | "locked";
type Schema = components["schemas"];
const privateReview: Schema["ReviewStatus"] = { mode: "stats", questions: [], full: false };
const chats = "/api/v1/conversations";
const reviewNotice = (reason: "expired" | "reset") =>
  `Conversation ${reason}. Review your question and send it again.`;

async function request<T>(
  path: string,
  method = "GET",
  body?: unknown,
  stream?: {
    signal: AbortSignal;
    progress: (id: string) => void;
    report?: (change: Change) => void;
  },
): Promise<T> {
  const response = await fetch(path, {
    method,
    cache: "no-store",
    signal: stream?.signal,
    ...(body !== undefined && {
      headers: {
        "Content-Type": "application/json",
        ...(stream && { Accept: "application/x-ndjson" }),
        ...(stream?.report && { "X-ChatCV-Progress": "stages" }),
      },
      body: JSON.stringify(body),
    }),
  });
  if (!response.ok) {
    // Rejected questions and quota responses carry visitor-facing details.
    // Schema errors use the same status with a list instead of a string.
    const detail =
      response.status === 422 || response.status === 429
        ? (await response.json().catch(() => undefined))?.detail
        : undefined;
    throw new RequestError(
      response.headers.get("X-Conversation-Status") ?? String(response.status),
      typeof detail === "string" ? detail : undefined,
    );
  }
  if (stream && response.headers.get("content-type")?.startsWith("application/x-ndjson")) {
    await consumeTurn(response, stream.progress, stream.report);
    return undefined as T;
  }
  if (response.status !== 204) return response.json();
  return undefined as T;
}

const selection = "chatcv-active";

export type Stages = Partial<Record<Change["stage"], Change["status"]>>;

type Work = {
  stages?: Stages;
  draft: string;
  project?: string;
  sending: boolean;
  controller?: AbortController;
  streamId?: string;
  pendingStream?: Promise<void>;
  sharing?: "pending" | "checking";
  notice: string;
  // Never send an orphaned draft into the oldest surviving conversation.
  detached?: boolean;
  attempt?: Schema["Question"] | Schema["Summary"];
};

function empty(): Work {
  return { draft: "", sending: false, notice: "" };
}

export function useChat(enabled: boolean, panel: boolean) {
  const [chat, setChat] = useState<Schema["Transcript"]>();
  const [history, setHistory] = useState<Schema["History"]>();
  const [work, setWork] = useState(empty);
  const { draft, project, sending, notice } = work;
  const saved = useRef(new Map<string, Work>());
  const active = useRef<string | null>(null);
  // Pending requests hold a stable work object across switches. React only
  // receives snapshots, so background completions cannot repaint another chat.
  const live = useRef({ ...work });

  const update = useCallback((target: Work, changes: Partial<Work>) => {
    Object.assign(target, changes);
    if (target === live.current) setWork({ ...target });
  }, []);

  const setNotice = useCallback((notice: string) => {
    update(live.current, { notice });
  }, [update]);

  const pendingSelection = useRef<string | undefined>(undefined);
  const select = useCallback((id: string | null, next: Work) => {
    pendingSelection.current = undefined;
    active.current = id;
    if (id) {
      sessionStorage.setItem(selection, id);
      saved.current.set(id, next);
    } else sessionStorage.removeItem(selection);
    // A background turn can still finish, but switching away retires its display.
    if (live.current !== next) live.current.stages = undefined;
    live.current = next;
    setWork({ ...next });
  }, []);

  const detach = useCallback((reason: "expired" | "reset", keepDraft: boolean, hasSiblings = false) => {
    const current = live.current;
    if (active.current) saved.current.delete(active.current);
    select(null, {
      ...empty(),
      detached: hasSiblings,
      draft: keepDraft ? current.draft : "",
      project: keepDraft ? current.project : undefined,
      notice: reviewNotice(reason),
    });
    setChat(undefined);
  }, [select]);

  const [access, setAccess] = useState<Access>("loading");
  const [blocked, setBlocked] = useState(false);
  const channel = useRef<BroadcastChannel | null>(null);
  const revision = useRef(0);
  const reads = useRef(0);

  // A notice keeps the unsent question and project. Without one, wipe them too.
  const discard = useCallback((keepDraftWith?: string) => {
    revision.current++;
    reads.current++;
    saved.current.clear();
    setHistory(undefined);
    setChat(undefined);
    setBlocked(false);
    select(null, keepDraftWith === undefined ? empty() : {
      ...empty(), draft: live.current.draft, project: live.current.project,
      notice: keepDraftWith,
    });
  }, [select]);

  const requireLogin = useCallback(() => {
    discard("Your session ended. Log in again to continue.");
    setAccess("locked");
  }, [discard]);

  const restore = useCallback(async function refresh(
    preferred?: string,
    reason: "reset" | "expired" = "reset",
  ): Promise<void> {
    if (preferred) pendingSelection.current = preferred;
    const read = ++reads.current;
    let checked: Access = "guest";
    try {
      const status = await request<{
        auth_enabled: boolean;
        authenticated: boolean;
      }>("/auth/status");
      if (read !== reads.current) return;
      if (status.auth_enabled && !status.authenticated) {
        requireLogin();
        return;
      }
      checked = status.auth_enabled ? "member" : "guest";
      const list = await request<Schema["History"]>("/api/v1/history");
      if (read !== reads.current) return;
      const owned = new Set(list.chats.map(item => item.id));
      const wanted = pendingSelection.current ?? active.current ?? sessionStorage.getItem(selection);
      const lost = active.current && !owned.has(active.current);
      const id = wanted && owned.has(wanted) ? wanted :
        lost || live.current.detached ? undefined : list.chats.at(-1)?.id;
      const data = id ? await request<Schema["Transcript"]>(chats + "/" + id) : undefined;
      if (read !== reads.current) return;
      for (const key of saved.current.keys()) {
        if (!owned.has(key)) saved.current.delete(key);
      }
      pendingSelection.current = undefined;
      if (lost && !id) {
        detach(reason, !live.current.sending, owned.size > 0);
      } else if (id && id !== active.current) {
        select(id, saved.current.get(id) ?? (active.current || live.current.detached ? empty() : live.current));
      }
      // Only a read started after a completed write can confirm its outcome.
      if (data && live.current.sharing === "checking") {
        update(live.current, { sharing: undefined });
      }
      setHistory(list);
      setAccess(checked);
      setBlocked(false);
      // A late stop may race with a committed turn whose final frame was lost.
      const current = live.current;
      const attempt = current.attempt;
      if (attempt && data?.turns.some(turn => turn.client_message_id === attempt.client_message_id)) {
        const answeredDraft = attempt.action === "question" && current.draft.trim() === attempt.text;
        update(current, { attempt: undefined, ...(answeredDraft && { draft: "" }) });
      }
      setChat(data);
    } catch (error) {
      if (read !== reads.current) return;
      if (error instanceof Error && error.message === "401") {
        requireLogin();
        return;
      }
      if (error instanceof Error && error.message === "expired") {
        detach("expired", !live.current.sending, true);
        saved.current.clear();
        if (reason !== "expired") {
          channel.current?.postMessage("expired");
          return refresh(undefined, "expired");
        }
        setAccess(checked);
        setBlocked(true);
        setHistory(undefined);
      } else {
        setBlocked(true);
        setNotice("Could not load conversation.");
      }
    }
  }, [detach, requireLogin, select, setNotice, update]);

  useEffect(() => {
    if (!enabled) return;
    void restore();
    if (typeof BroadcastChannel === "undefined") return;
    const sync = new BroadcastChannel("chatcv-conversation");
    channel.current = sync;
    sync.onmessage = ({ data }) => {
      if (data === "expired" && !active.current) detach("expired", true);
      if (data === "auth") {
        setAccess("loading");
        discard();
      }
      void restore(undefined, data === "expired" ? "expired" : "reset");
    };
    return () => {
      reads.current++;
      sync.close();
    };
  }, [enabled, restore, discard, detach]);

  function retry() {
    setNotice("");
    void restore();
  }

  async function authenticate(invite?: string) {
    try {
      if (invite === undefined) {
        await request("/auth/logout", "POST");
      } else {
        await request("/auth/login", "POST", { invite_code: invite });
      }
      // Logging in may resume a question interrupted by a lost session.
      discard(invite === undefined ? undefined : "");
      setAccess("loading");
      channel.current?.postMessage("auth");
      await restore();
    } catch (error) {
      setNotice(
        error instanceof Error && error.message === "401"
          ? "Invalid invite code."
          : "Could not update your session. Try again.",
      );
    }
  }

  // A queued lock can outlive logout and acquire a different session's cookies.
  function createChat(version: number) {
    if (version !== revision.current) return;
    return request<Schema["ConversationInfo"]>(chats, "POST");
  }

  async function start() {
    const version = revision.current;
    setBlocked(true);
    try {
      const created = await navigator.locks.request("chatcv-visitor-bootstrap",
        () => createChat(version));
      if (!created || version !== revision.current) return;
      select(created.id, empty());
      setChat({ id: created.id, turns: [], review: privateReview });
      channel.current?.postMessage("turn");
      await restore(created.id);
    } catch (error) {
      if (version !== revision.current) return;
      if (error instanceof Error && error.message === "401") return requireLogin();
      if (error instanceof Error && error.message === "expired") {
        detach("expired", true, true);
        channel.current?.postMessage("expired");
        await restore(undefined, "expired");
        return;
      }
      setBlocked(false);
      setNotice("Could not start a chat. Check available capacity and try again.");
    }
  }

  async function stop() {
    const target = live.current;
    const { controller, streamId, attempt } = target;
    if (!controller || !streamId || !attempt) return;
    const deadline = AbortSignal.timeout(2000);
    try {
      const response = await fetch(chats + "/" + attempt.conversation_id + "/streams/" + streamId, {
        method: "DELETE",
        signal: deadline,
      });
      if (!response.ok) throw new Error("Stop failed");
      // DELETE may overtake the final frames. Only the stream knows whether
      // the turn committed or was cancelled. Keep the existing stop deadline.
      if (target.stages?.request === "active" && !deadline.aborted) {
        await Promise.race([
          target.pendingStream?.catch(() => undefined),
          new Promise(resolve => deadline.addEventListener("abort", resolve, { once: true })),
        ]);
      }
    } catch {
      update(target, { notice: "Could not confirm cancellation. Check chat history." });
    } finally {
      if (target.controller === controller && target.stages?.request === "active") {
        update(target, { stages: undefined });
      }
      controller.abort();
      if (target === live.current && target.attempt === attempt) await restore();
    }
  }

  async function send(action: "question" | "summary" = "question") {
    if (
      blocked ||
      live.current.sharing ||
      live.current.sending ||
      (action === "question" && !draft.trim()) ||
      access === "loading" ||
      access === "locked"
    )
      return;
    if (!navigator.locks) {
      setNotice("Session setup requires Web Locks over HTTPS or localhost.");
      return;
    }
    const version = revision.current;
    const target = live.current;
    const controller = new AbortController();
    update(target, { sending: true, controller, stages: panel ? {} : undefined });
    setNotice("");
    try {
      const id =
        chat?.id ??
        (await navigator.locks.request("chatcv-visitor-bootstrap", async () => {
          if (version !== revision.current) return;
          if (!target.detached) {
            const current = await request<Schema["ConversationInfo"][]>(chats);
            if (current.length) return current[0].id;
          }
          return (await createChat(version))?.id;
        }));
      if (controller.signal.aborted || !id || version !== revision.current || target !== live.current) return;
      if (!active.current) select(id, target);
      reads.current++;
      if (!chat) {
        setHistory(list => list && !list.chats.some(item => item.id === id)
          ? { ...list, chats: [{ id, title: "Empty chat" }, ...list.chats] }
          : list);
      }
      setChat((previous) => previous ?? { id, turns: [], review: privateReview });
      // An implicit bootstrap target has never shown a sharing notice.
      const ids = {
        client_message_id: crypto.randomUUID(),
        conversation_id: id,
        expected_full: chat?.review.full ?? false,
      };
      const question: Schema["Question"] | Schema["Summary"] =
        action === "summary"
          ? { ...ids, action, style: "bullet" }
          : { ...ids, action, project_id: project, text: draft.trim() };
      const previous = target.attempt;
      if (
        previous?.conversation_id === id &&
        ((previous.action === "summary" && question.action === "summary" &&
          previous.style === question.style) ||
          (previous.action === "question" && question.action === "question" &&
            previous.text === question.text && previous.project_id === project))
      ) {
        question.client_message_id = previous.client_message_id;
      }
      target.attempt = question;
      try {
        target.pendingStream = request<void>("/api/v1/messages", "POST", question, {
          signal: controller.signal,
          progress: (streamId) => update(target, { streamId }),
          report: panel ? ({ stage, status }) => {
            if (target.controller === controller && target.stages && !controller.signal.aborted) {
              const stages = { ...target.stages, [stage]: status };
              const ended = stage === "request" && status !== "active";
              // Never infer the outcome of an unfinished step from the request.
              update(target, {
                stages: ended && Object.values(stages).includes("active") ? undefined : stages,
              });
            }
          } : undefined,
        });
        await target.pendingStream;
      } catch (error) {
        // The server may have committed the previous attempt before the connection failed.
        if (!(error instanceof RequestError && error.message === "duplicate")) throw error;
        // The rejected retry cannot describe the original turn's progress.
        update(target, { stages: undefined });
      }
      if (version !== revision.current || saved.current.get(id) !== target) return;
      target.attempt = undefined;
      if (action === "question") target.draft = "";
      channel.current?.postMessage("turn");
      await restore();
    } catch (error) {
      if (version !== revision.current || controller.signal.aborted) return;
      if (error instanceof RequestError && error.message === "aborted") return;
      if (error instanceof Error && error.message === "review_changed") {
        update(target, {
          sharing: "checking",
          notice: "Sharing changed. Check the sharing status before sending again.",
        });
        await restore();
        return;
      }
      if (live.current !== target) {
        if (error instanceof Error && error.message === "401") requireLogin();
        else if (error instanceof Error && ["404", "409", "expired"].includes(error.message)) {
          void restore();
        }
        else update(target, { notice: "Could not answer. Review your question and try again." });
        return;
      }
      if (error instanceof Error && error.message === "401") {
        requireLogin();
        return;
      }
      if (error instanceof Error && error.message === "expired") {
        detach("expired", true, true);
        // An expired turn can still leave an expired visitor cookie.
        // Consume its cleanup response before allowing another bootstrap.
        setBlocked(true);
        await restore();
        channel.current?.postMessage("expired");
        return;
      }
      if (error instanceof Error && ["404", "409"].includes(error.message)) {
        detach("reset", true, true);
        await restore();
        return;
      }
      if (error instanceof Error && error.message === "busy") void restore();
      if (error instanceof Error && error.message === "capacity") {
        setNotice(
          "Conversation capacity is temporarily full. Try again later.",
        );
        return;
      }
      setNotice(
        error instanceof Error && error.message === "busy"
          ? "Conversation is busy. Wait for the current answer and try again."
          : ((error instanceof RequestError && error.detail) ||
              "Could not answer. Review your question and try again."),
      );
    } finally {
      if (version === revision.current && target.controller === controller) {
        // An interrupted stream cannot attest to the final outcome.
        update(target, {
          sending: false, streamId: undefined, controller: undefined, pendingStream: undefined,
          stages: target.stages?.request === "active" ? undefined : target.stages,
        });
      }
    }
  }

  async function share(enabled: boolean, client_message_id?: string) {
    const target = live.current;
    if (!chat || target.sharing) return;
    const version = revision.current;
    update(target, { sharing: "pending", notice: "" });
    try {
      await request(chats + "/" + chat.id + "/review", "PUT", { enabled, client_message_id });
    } catch (error) {
      if (version !== revision.current) return;
      if (error instanceof Error && error.message === "401") return requireLogin();
      // A lost response can hide a committed change. Re-read even on failure.
      update(target, { notice: "Could not confirm sharing. Check the sharing status." });
    }
    if (version !== revision.current) return;
    update(target, { sharing: "checking" });
    channel.current?.postMessage("turn");
    await restore();
  }

  async function clear(id: string) {
    const version = revision.current;
    try {
      await request(chats + "/" + id, "DELETE");
    } catch (error) {
      if (version !== revision.current) return;
      const code = error instanceof Error ? error.message : "";
      if (code === "401") {
        requireLogin();
        return;
      }
      // The server already dropped this conversation, so clearing succeeded.
      if (!["404", "expired"].includes(code)) {
        setNotice("Could not clear the conversation. Try again.");
        return;
      }
    }
    if (version !== revision.current) return;
    saved.current.delete(id);
    if (active.current === id) {
      select(null, empty());
      setChat(undefined);
    }
    channel.current?.postMessage("turn");
    await restore();
  }

  return {
    blocked,
    retry,
    access,
    authenticate,
    chat,
    draft,
    history,
    start,
    share, sharing: Boolean(work.sharing),
    switchChat: restore,
    setDraft: (draft: string) => update(live.current, { draft }),
    project,
    setProject: (project?: string) => update(live.current, { project }),
    send,
    sending,
    stages: work.stages,
    generating: Boolean(work.streamId),
    stop,
    clear,
    notice,
  };
}
