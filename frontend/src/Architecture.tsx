import { useState } from "react";
import type { Stages } from "./useChat";
import type { Change } from "./stream";

const names = {
  request: "Request",
  retrieval: "Retrieval · Chroma search",
  answer: "Answer generation and validation",
  summary: "Full document summary and validation",
  history: "Save turn",
} satisfies Record<Change["stage"], string>;

const labels = {
  active: "In progress",
  completed: "Completed",
  skipped: "Skipped",
  failed: "Failed",
  cancelled: "Cancelled",
} satisfies Record<Change["status"], string>;

function Report({ stages }: { stages: Stages }) {
  return (
    <section aria-label="Your request" className="mb-4 border-b border-[var(--rule)]">
      <strong>Your request · Server updates</strong>
      <ol aria-live="polite" className="path" aria-label="Reported stages">
        {(Object.keys(stages) as Change["stage"][]).map(stage => (
          <li key={stage}>
            {names[stage]}
            <strong className="ml-auto text-[var(--tone)]">
              {labels[stages[stage]!]}
            </strong>
          </li>
        ))}
      </ol>
    </section>
  );
}

const examples = {
  question: {
    title: "Ask a question",
    steps: [
      "Send a question with recent conversation context.",
      "Search Chroma for relevant candidate passages (RAG).",
      "Generate and validate an answer using those passages.",
      "Save the turn in this conversation.",
    ],
  },
  skills: {
    title: "Open Skills",
    steps: [
      "Select Skills on the profile.",
      "Read the curated topics already loaded in your browser.",
      "Display the skill card without inference or a saved turn.",
    ],
  },
  summary: {
    title: "Summarize the profile",
    steps: [
      "Confirm that you want a full profile summary.",
      "Use candidate documents directly, skipping vector search.",
      "Generate and validate the summary.",
      "Save the summary in this conversation.",
    ],
  },
};

export function Architecture({ stages }: { stages?: Stages }) {
  const [example, setExample] = useState<keyof typeof examples>("question");
  const steps = examples[example].steps;
  return (
    <details className="architecture mx-auto max-w-xl text-left text-sm">
      <summary>How it works</summary>
      {stages?.request && <Report stages={stages} />}
      <label className="flex flex-wrap items-center justify-between gap-2">
        Illustrative example
        <select value={example} onChange={event => setExample(event.target.value as keyof typeof examples)}>
          {Object.entries(examples).map(([key, flow]) => (
            <option key={key} value={key}>{flow.title}</option>
          ))}
        </select>
      </label>
      <ol className="path" aria-label="Example steps">
        {steps.map(step => <li key={step}>{step}</li>)}
      </ol>
      <div className="copy border-t border-[var(--rule)] pt-3">
        <p><strong>Document index.</strong> Chroma stores searchable representations of candidate documents.</p>
        <p><strong>Chat history.</strong> Saved turns provide context for follow-up questions.</p>
        <p><strong>Optional monitoring (MLflow).</strong> Depending on settings, selected requests may be recorded for review.</p>
        <p><strong>Evaluation.</strong> Offline tests check answer quality. An optional judge may score a monitored answer later.</p>
        <a className="inline-block py-3" href="https://github.com/FinnBehrendt/ChatCV#how-it-works">Architecture guide ↗</a>
      </div>
    </details>
  );
}
