import { useState } from "react";
import type { components } from "./api";
import Markdown from "react-markdown";
import {
  ArrowUpRight,
  MessageSquareText,
  Sparkles,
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
  const [detail, setDetail] = useState<"overview" | "projects" | null>(null);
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
        {profile.actions.includes("chat") && (
          <a className="assistant" href="/">
            <Sparkles size={20} aria-hidden />
            <span>Ask the AI assistant</span>
            <span className="send">
              <ArrowUpRight aria-hidden />
            </span>
          </a>
        )}
        <div className="mt-4 flex flex-wrap justify-center gap-2">
          {profile.actions.map(
            (action) =>
              action !== "chat" && (
                <button
                  key={action}
                  aria-expanded={detail === action}
                  aria-controls="details"
                  onClick={() => setDetail(detail === action ? null : action)}
                >
                  {action === "overview" ? (
                    <UserRound size={16} aria-hidden />
                  ) : (
                    <Folder size={16} aria-hidden />
                  )}
                  {action === "overview" ? "Overview" : "Projects"}
                </button>
              ),
          )}
        </div>
        <div id="details" aria-live="polite" className="copy mt-4">
          {detail && <Copy text={profile[detail] ?? ""} />}
        </div>
      </main>
      <footer className="flex justify-between gap-3">
        <span>ChatCV · Profile preview</span>
        <span>
          {profile.actions.includes("chat")
            ? "Chat opens on the main page"
            : "Chat unavailable"}
        </span>
      </footer>
    </div>
  );
}
