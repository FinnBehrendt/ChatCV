import Markdown from "react-markdown";
import type { components } from "./api";

type Profile = components["schemas"]["PublicProfile"];

export function Transcript({
  turns,
  projects, review, share, sharing,
}: {
  turns: components["schemas"]["Turn"][];
  review?: components["schemas"]["ReviewStatus"];
  share?: (enabled: boolean, client: string) => void;
  sharing?: boolean;
  projects: Profile["project_options"];
}) {
  return (
    <section aria-label="Conversation" aria-live="polite" className="text-left">
      {turns.map((turn) => (
        <article className="my-6" key={turn.request_id}>
          <div className="question">
            {turn.project_id && <strong>{projects[turn.project_id]}</strong>}
            <p>{turn.question}</p>
            {review?.mode === "questions" && turn.type === "answer" && turn.client_message_id && share && (
              <div className="review">
                Allow the operator to read just this question. You can withdraw here.
                {review.questions.includes(turn.client_message_id)
                  ? <button disabled={sharing} onClick={() => share(false, turn.client_message_id!)}>Withdraw question</button>
                  : <button disabled={sharing} onClick={() => share(true, turn.client_message_id!)}>Share question</button>}
              </div>
            )}
          </div>
          <strong>AI assistant</strong>
          {turn.type === "summary" ? (
            <div className="mt-1">
              <Markdown
                skipHtml
                unwrapDisallowed
                allowedElements={["p", "strong", "em", "code", "ul", "li"]}
                components={{
                  ul: ({ children }) => (
                    <ul className="list-disc space-y-1 pl-5">{children}</ul>
                  ),
                }}
              >
                {turn.text}
              </Markdown>
            </div>
          ) : (
            <p className="mt-1 whitespace-pre-wrap">{turn.text}</p>
          )}
          {turn.sources.length > 0 && (
            <details>
              <summary>Retrieved sources</summary>
              <p>
                These documents informed the answer. Check individual claims.
              </p>
              <ul>
                {turn.sources.map(({ label, url }) => (
                  <li key={label}>
                    {url === "/resume" ? <a href="/resume">{label}</a> : label}
                  </li>
                ))}
              </ul>
            </details>
          )}
        </article>
      ))}
    </section>
  );
}
