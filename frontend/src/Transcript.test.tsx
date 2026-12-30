import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, test } from "vitest";
import { Transcript } from "./Transcript";

afterEach(cleanup);

test("summary bullets render as a list without activating generated links or images", () => {
  render(
    <Transcript
      projects={{}}
      turns={[
        {
          type: "summary",
          request_id: "summary-1",
          question: "Generate a professional summary",
          text: "- **Builds maps** with Python.\n- Maintains [Transit](https://example.org).\n- Tests routes.\n- Designs tools. ![pixel](https://example.org/x)",
          sources: [],
        },
        {
          type: "answer",
          request_id: "question-1",
          question: "What tools?",
          text: "- Python",
          sources: [],
        },
      ]}
    />,
  );
  expect(screen.getAllByRole("listitem")).toHaveLength(4);
  screen.getByText("Builds maps");
  screen.getByText("Maintains Transit.");
  screen.getByText("- Python");
  expect(screen.queryByRole("link")).toBeNull();
  expect(screen.queryByRole("img")).toBeNull();
});
