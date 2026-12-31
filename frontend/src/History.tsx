import { useRef, useState } from "react";
import { ChevronDown, MessagesSquare, Plus, X, Check, Trash2 } from "lucide-react";
import type { components } from "./api";

type Props = {
  history: components["schemas"]["History"];
  active?: string;
  blocked: boolean;
  remove: (id: string) => void;
  start: () => void;
  switchChat: (id: string) => void;
};

export function History({ history, active, blocked, start, switchChat, remove }: Props) {
  const panel = useRef<HTMLDialogElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const confirm = useRef<HTMLDialogElement>(null);
  const [pending, setPending] = useState<components["schemas"]["Preview"]>();
  const title = history.chats.find(item => item.id === active)?.title;
  function show() {
    const dialog = panel.current;
    const rect = trigger.current?.getBoundingClientRect();
    if (!dialog || !rect) return;
    dialog.style.right = Math.max(12, innerWidth - rect.right) + "px";
    dialog.style.top = Math.min(rect.bottom + 8, innerHeight * 0.35) + "px";
    dialog.showModal();
    setOpen(true);
  }
  return (
    <div className="history flex min-w-0 gap-2">
      <button ref={trigger} aria-label="Chat history" aria-haspopup="dialog"
        aria-expanded={open} onClick={show}>
        <MessagesSquare size={17} aria-hidden />
        <span className="truncate">{title ?? "History"}</span>
        <ChevronDown size={16} aria-hidden />
      </button>
      <button aria-label="New chat" title="New chat" disabled={blocked}
        onClick={start}><Plus size={18} aria-hidden /></button>
      <dialog ref={panel} aria-label="Chat history" onClose={() => setOpen(false)}
        onClick={event => {
          if (event.target === panel.current) panel.current?.close();
        }}>
        <div className="flex items-center justify-between p-3">
          <strong>Chat history</strong>
          <button aria-label="Close history" onClick={() => panel.current?.close()}>
            <X size={18} aria-hidden />
          </button>
        </div>
        <ul>
          {history.chats.map(({ id, title }) => (
            <li key={id} className="flex items-center">
              <button aria-current={id === active} onClick={() => {
                panel.current?.close();
                switchChat(id);
              }}>
                <span className="truncate">{title}</span>
                {id === active && <Check size={18} aria-hidden />}
              </button>
              <button aria-label={"Delete " + title} onClick={() => {
                setPending({ id, title });
                confirm.current?.showModal();
              }}>
                <Trash2 size={16} aria-hidden />
              </button>
            </li>
          ))}
        </ul>
        <p className="p-4 text-xs">
          {history.persistent ? "Saved on this server." : "In memory until server restart."}
          {" "}Last {history.max_turns} turns per chat. Expires after {history.idle_minutes} minutes
          of inactivity or {history.retention_hours} hours from creation.
          {history.session_hours != null && ` Login expires after ${history.session_hours} hours.`}
          {" "}Losing browser cookies
          can end access. Logging out deletes your chats.
        </p>
      </dialog>
      <dialog ref={confirm} aria-label="Delete conversation" className="confirm p-5">
        <strong>Delete “{pending?.title}”?</strong>
        <p className="my-3 text-sm">This permanently removes the chat and its messages from your history.</p>
        <div className="flex flex-wrap justify-end gap-2">
          <button onClick={() => confirm.current?.close()}>Cancel</button>
          <button onClick={() => {
            confirm.current?.close();
            panel.current?.close();
            if (pending) remove(pending.id);
          }}>Delete chat</button>
        </div>
      </dialog>
    </div>
  );
}
