import { useCallback, useEffect, useRef, useState } from "react";
import type { components } from "./api";

type Access = "loading" | "guest" | "member" | "locked";
type Schema = components["schemas"];
const chats = "/api/v1/conversations";
const reviewNotice = (reason: "expired" | "reset") =>
  `Conversation ${reason}. Review your question and send it again.`;

class RequestError extends Error {
  constructor(
    code: string,
    readonly detail?: string,
  ) {
    super(code);
  }
}

async function request<T>(
  path: string,
  method = "GET",
  body?: unknown,
): Promise<T> {
  const response = await fetch(path, {
    method,
    cache: "no-store",
    ...(body !== undefined && {
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  });
  if (!response.ok) {
    // Only a rejected question carries a reason written for visitors.
    // Schema errors use the same status with a list instead of a string.
    const detail =
      response.status === 422
        ? (await response.json().catch(() => undefined))?.detail
        : undefined;
    throw new RequestError(
      response.headers.get("X-Conversation-Status") ?? String(response.status),
      typeof detail === "string" ? detail : undefined,
    );
  }
  if (response.status !== 204) return response.json();
  return undefined as T;
}

const selection = "chatcv-active";

type Work = {
  draft: string;
  project?: string;
  sending: boolean;
  notice: string;
  attempt?: Schema["Question"] | Schema["Summary"];
};

function empty(): Work {
  return { draft: "", sending: false, notice: "" };
}

export function useChat(enabled: boolean) {
  const [chat, setChat] = useState<Schema["Transcript"]>();
  const [history, setHistory] = useState<Schema["History"]>();
  const [work, setWork] = useState(empty);
  const { draft, project, sending, notice } = work;
  const saved = useRef(new Map<string, Work>());
  const active = useRef<string | null>(null);
  const live = useRef(work);

  const update = useCallback((target: Work, changes: Partial<Work>) => {
    Object.assign(target, changes);
    if (target === live.current) setWork({ ...target });
  }, []);

  const setNotice = useCallback((notice: string) => {
    update(live.current, { notice });
  }, [update]);

  const select = useCallback((id: string | null, next: Work) => {
    active.current = id;
    if (id) {
      sessionStorage.setItem(selection, id);
      saved.current.set(id, next);
    } else sessionStorage.removeItem(selection);
    live.current = next;
    setWork({ ...next });
  }, []);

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

  const restore = useCallback(async (preferred?: string) => {
    const read = ++reads.current;
    let checked: Access = "guest";
    try {
      const status = await request<{
        auth_enabled: boolean;
        authenticated: boolean;
      }>("/auth/status");
      if (read !== reads.current) return;
      if (status.auth_enabled && !status.authenticated) {
        discard();
        setAccess("locked");
        return;
      }
      checked = status.auth_enabled ? "member" : "guest";
      const list = await request<Schema["History"]>("/api/v1/history");
      if (read !== reads.current) return;
      const owned = new Set(list.chats.map(item => item.id));
      const wanted = preferred ?? active.current ?? sessionStorage.getItem(selection);
      const lost = active.current && !owned.has(active.current);
      const id = wanted && owned.has(wanted) ? wanted :
        lost ? undefined : list.chats.at(-1)?.id;
      const data = id ? await request<Schema["Transcript"]>(chats + "/" + id) : undefined;
      if (read !== reads.current) return;
      for (const key of saved.current.keys()) {
        if (!owned.has(key)) saved.current.delete(key);
      }
      if (lost) {
        discard(reviewNotice("reset"));
      } else if (id && id !== active.current) {
        select(id, saved.current.get(id) ?? (active.current ? empty() : live.current));
      }
      setHistory(list);
      setAccess(checked);
      setBlocked(false);
      setChat(data);
    } catch (error) {
      if (read !== reads.current) return;
      if (error instanceof Error && error.message === "401") {
        requireLogin();
        return;
      }
      if (error instanceof Error && error.message === "expired") {
        setAccess(checked);
        discard(reviewNotice("expired"));
        channel.current?.postMessage("expired");
      } else {
        setBlocked(true);
        setNotice("Could not load conversation.");
      }
    }
  }, [discard, requireLogin, select, setNotice]);

  useEffect(() => {
    if (!enabled) return;
    void restore();
    if (typeof BroadcastChannel === "undefined") return;
    const sync = new BroadcastChannel("chatcv-conversation");
    channel.current = sync;
    sync.onmessage = ({ data }) => {
      if (data === "expired" || data === "reset") discard(reviewNotice(data));
      if (data === "auth") {
        setAccess("loading");
        discard();
      }
      void restore();
    };
    return () => {
      reads.current++;
      sync.close();
    };
  }, [enabled, restore, discard]);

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

  async function start() {
    const version = revision.current;
    setBlocked(true);
    try {
      const created = await navigator.locks.request("chatcv-visitor-bootstrap",
        () => request<Schema["ConversationInfo"]>(chats, "POST"));
      if (version !== revision.current) return;
      channel.current?.postMessage("turn");
      await restore(created.id);
    } catch (error) {
      if (version !== revision.current) return;
      if (error instanceof Error && error.message === "401") return requireLogin();
      setBlocked(false);
      setNotice("Could not start a chat. Check available capacity and try again.");
    }
  }

  async function send(action: "question" | "summary" = "question") {
    if (
      blocked ||
      sending ||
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
    update(target, { sending: true });
    setNotice("");
    try {
      const id =
        chat?.id ??
        (await navigator.locks.request("chatcv-visitor-bootstrap", async () => {
          if (version !== revision.current) return;
          return (
            (await request<Schema["ConversationInfo"][]>(chats))[0]?.id ??
            (await request<Schema["ConversationInfo"]>(chats, "POST")).id
          );
        }));
      if (!id || version !== revision.current) return;
      if (!active.current) select(id, target);
      reads.current++;
      setChat((previous) => previous ?? { id, turns: [] });
      const ids = { client_message_id: crypto.randomUUID(), conversation_id: id };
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
        await request<Schema["Turn"]>("/api/v1/messages", "POST", question);
      } catch (error) {
        // The server may have committed the previous attempt before the connection failed.
        if (!(error instanceof Error && error.message === "duplicate"))
          throw error;
      }
      if (version !== revision.current || saved.current.get(id) !== target) return;
      target.attempt = undefined;
      if (action === "question") target.draft = "";
      channel.current?.postMessage("turn");
      await restore();
    } catch (error) {
      if (version !== revision.current || live.current !== target) return;
      if (error instanceof Error && error.message === "401") {
        requireLogin();
        return;
      }
      if (error instanceof Error && error.message === "expired") {
        discard(reviewNotice("expired"));
        channel.current?.postMessage("expired");
        return;
      }
      if (error instanceof Error && ["404", "409"].includes(error.message)) {
        discard(reviewNotice("reset"));
        return;
      }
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
      if (version === revision.current) update(target, { sending: false });
    }
  }

  async function clear() {
    if (!chat) return;
    try {
      await request(chats + "/" + chat.id, "DELETE");
    } catch (error) {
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
    discard();
    channel.current?.postMessage("reset");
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
    switchChat: restore,
    setDraft: (draft: string) => update(live.current, { draft }),
    project,
    setProject: (project?: string) => update(live.current, { project }),
    send,
    sending,
    clear,
    notice,
  };
}
