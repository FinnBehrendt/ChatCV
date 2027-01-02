import { useRef, useState } from "react";
import type { components } from "./api";
import { Architecture } from "./Architecture";
import { History } from "./History";
import { useChat } from "./useChat";
import { Transcript } from "./Transcript";
import Markdown from "react-markdown";
import {
  ArrowUpRight,
  MessageSquareText,
  ArrowUp,
  X,
  Folder,
  UserRound,
  Moon,
  Sun,
} from "lucide-react";

type Data = components["schemas"]["PublicProfile"];

function safeLink(href: string) {
  if (!href.startsWith("https://") || !URL.canParse(href)) return;
  const url = new URL(href);
  if (!url.username && !url.password) return url.href;
}

function Copy({ text }: { text: string }) {
  return (
    <Markdown
      skipHtml
      allowedElements={["p", "strong", "em", "a", "code", "br", "ul", "li"]}
      urlTransform={safeLink}
      components={{
        a: ({ href, children }) =>
          href ? <a href={href}>{children}</a> : <>{children}</>,
      }}
    >
      {text}
    </Markdown>
  );
}

export function Profile({ profile }: { profile: Data }) {
  const [dark, setDark] = useState(
    () => window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? false,
  );
  const [detail, setDetail] = useState<Exclude<Data["actions"][number], "chat"> | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const enabled = profile.actions.includes("chat");
  const {
    blocked,
    retry,
    access,
    authenticate,
    chat,
    draft,
    setDraft,
    project,
    setProject,
    sending, generating, stop,
    send,
    share, sharing, history, start, switchChat, clear,
    notice,
    stages,
  } = useChat(enabled, profile.architecture_panel);
  const canSummarize = enabled && profile.actions.includes("summary") &&
    (access === "member" || access === "guest");
  const initials = profile.name
    .split(/\s+/)
    .slice(0, 2)
    .map((word) => word[0])
    .join("");
  return (
    <div
      className="page flex min-h-dvh flex-col"
      data-accent={profile.accent}
      style={{ colorScheme: dark ? "dark" : "light" }}
    >
      <header className="flex items-center justify-between gap-4">
        <strong className="flex items-center gap-2 text-lg tracking-tight">
          <MessageSquareText aria-hidden />
          ChatCV
        </strong>
        <nav className="flex flex-wrap items-center justify-end gap-x-5">
          {profile.links.map(({ label, url }) => (
            <a key={url} href={url}>
              {label}
              <ArrowUpRight size={16} aria-hidden />
            </a>
          ))}
          {enabled && access === "member" && (
            <button className="px-3" onClick={() => authenticate()}>
              Log out
            </button>
          )}
          <button
            aria-label="Dark mode"
            aria-pressed={dark}
            onClick={() => setDark(!dark)}
          >
            {dark ? <Sun size={18} /> : <Moon size={18} />}
          </button>
        </nav>
      </header>
      <main className="m-auto w-full max-w-2xl px-5 py-10 text-center">
        {history && (
          <History history={history} active={chat?.id} blocked={blocked}
            start={start} switchChat={switchChat} remove={clear} />
        )}
        {history?.review_mode === "full" && (
          <aside className="review">
            {chat?.review.full ? (
              <>
                Sharing is on. The operator can read saved questions, answers and summaries, including future messages in this chat.
                <button disabled={sharing} onClick={() => share(false)}>Withdraw chat</button>
              </>
            ) : chat?.review.mode === "full" && !chat.turns.length ? (
              <>
                Optional: let the operator read all saved questions, answers and summaries in this chat, including future messages. You can withdraw access here.
                <button disabled={sharing || sending || blocked} onClick={() => share(true)}>Share this chat</button>
              </>
            ) : (
              <>To share questions and answers with the operator, choose New chat and opt in before sending. You can continue without sharing.</>
            )}
          </aside>
        )}
        {chat?.turns.length || sending ? (
          <>
            <div className="mini flex items-center gap-3">
              <span className="avatar" aria-hidden>
                {initials.toLowerCase()}
              </span>
              <h1>{profile.name}</h1>
            </div>
            <Transcript turns={chat?.turns ?? []} projects={profile.project_options}
              review={chat?.review} share={share} sharing={sharing || blocked} />
          </>
        ) : (
          <>
            <div className="avatar mx-auto" aria-hidden>
              {profile.photo ? (
                <img src={profile.photo} alt="" />
              ) : (
                initials.toLowerCase()
              )}
            </div>
            <h1>{profile.name}</h1>
            <p className="role mt-2 font-medium">{profile.role}</p>
            <div className="copy mx-auto my-5 max-w-[48ch]">
              <Copy text={profile.bio} />
            </div>
            <ul className="flex flex-wrap justify-center gap-2">
              {profile.topics.map((topic) => (
                <li className="topic" key={topic}>
                  {topic}
                </li>
              ))}
            </ul>
          </>
        )}
        {enabled && (
          <>
            {access === "locked" ? (
              <form
                className="assistant"
                onSubmit={(event) => {
                  event.preventDefault();
                  const data = new FormData(event.currentTarget);
                  void authenticate(String(data.get("invite")));
                  event.currentTarget.reset();
                }}
              >
                <input
                  className="min-w-0 flex-1"
                  aria-label="Invite code"
                  type="password"
                  name="invite"
                  placeholder="Invite code"
                  required
                />
                <button>Log in</button>
              </form>
            ) : (
              <>
                {project && (
                  <button
                    className="topic mt-5"
                    aria-label={`Remove ${profile.project_options[project]}`}
                    onClick={() => {
                      setProject(undefined);
                      input.current?.focus();
                    }}
                  >
                    {profile.project_options[project]}{" "}
                    <X size={16} aria-hidden />
                  </button>
                )}
                <form
                  className="assistant"
                  onSubmit={(event) => {
                    event.preventDefault();
                    void send();
                  }}
                >
                  <input
                    ref={input}
                    className="min-w-0 flex-1"
                    aria-label="Ask the AI assistant"
                    placeholder="Ask the AI assistant…"
                    autoComplete="off"
                    readOnly={sending}
                    value={draft}
                    onChange={(event) => setDraft(event.target.value)}
                  />
                  <button
                    className="send"
                    aria-label="Send"
                    disabled={
                      blocked || sharing ||
                      access === "loading" ||
                      sending ||
                      !draft.trim()
                    }
                  >
                    <ArrowUp aria-hidden />
                  </button>
                </form>
              </>
            )}
            {sending && (
              <div className="flex items-center justify-center gap-3">
                <p role="status">{generating ? "Generating answer…" : "Starting…"}</p>
                {generating && <button type="button" className="underline" onClick={stop}>Stop answer</button>}
              </div>
            )}
            {notice && <p role="alert">{notice}</p>}
            {blocked && <button onClick={retry}>Retry</button>}
          </>
        )}
        <div className="mt-4 flex flex-wrap justify-center gap-2">
          {profile.actions.map(
            (action) =>
              action !== "chat" && (action !== "summary" || canSummarize) && (
                <button
                  key={action}
                  aria-expanded={detail === action}
                  aria-controls="details"
                  onClick={() => setDetail(detail === action ? null : action)}
                >
                  {action === "overview" ? (
                    <UserRound size={16} aria-hidden />
                  ) : action === "projects" ? (
                    <Folder size={16} aria-hidden />
                  ) : null}
                  {action[0].toUpperCase() + action.slice(1)}
                </button>
              ),
          )}
        </div>
        <div id="details" aria-live="polite" className="copy mt-4">
          {(detail === "overview" || detail === "projects") && <Copy text={profile[detail] ?? ""} />}
          {detail === "skills" && <ul>{profile.topics.map(topic => <li key={topic}>{topic}</li>)}</ul>}
          {canSummarize && detail !== "summary" && /\b(summarize|summarise|summary)\b/i.test(draft) && (
            <button onClick={() => setDetail("summary")}>
              Summarize the full profile instead?
            </button>
          )}
          {detail === "summary" && canSummarize && (
            <>
              <p>Generate a professional summary of the full profile from the candidate’s documents?</p>
              <button disabled={blocked || sharing || sending} onClick={() => {
                setDetail(null);
                void send("summary");
              }}>Generate summary</button>
              <button onClick={() => setDetail(null)}>Cancel</button>
            </>
          )}
          {enabled &&
            detail === "projects" &&
            Object.entries(profile.project_options).map(([id, name]) => (
              <button
                className="mt-2 mx-1"
                key={id}
                onClick={() => {
                  setProject(id);
                  setDetail(null);
                  input.current?.focus();
                }}
              >
                Ask about {name}
              </button>
            ))}
        </div>
        {profile.architecture_panel && <Architecture stages={stages} />}
      </main>
      <footer className="flex justify-between gap-3">
        <span>ChatCV · Profile preview</span>
        <span>
          {profile.actions.includes("chat")
            ? "AI answers can be incomplete"
            : "Chat unavailable"}
        </span>
      </footer>
    </div>
  );
}
