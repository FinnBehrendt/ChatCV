import type { components } from "./api";

type Profile = components["schemas"]["PublicProfile"];

export function Transcript({
  turns,
  projects,
}: {
  turns: components["schemas"]["Turn"][];
  projects: Profile["project_options"];
}) {
  return (
    <section aria-label="Conversation" aria-live="polite" className="text-left">
      {turns.map((turn) => (
        <article className="my-6" key={turn.request_id}>
          <div className="question">
            {turn.project_id && <strong>{projects[turn.project_id]}</strong>}
            <p>{turn.question}</p>
          </div>
          <strong>AI assistant</strong>
          <p className="mt-1 whitespace-pre-wrap">{turn.text}</p>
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
