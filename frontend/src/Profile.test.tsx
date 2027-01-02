import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, test } from "vitest";
import type { components } from "./api";
import { Profile } from "./Profile";

afterEach(cleanup);

test("the optional architecture examples leave the draft alone", () => {
  const view = render(<Profile profile={sample} />);
  expect(screen.queryByText("How it works")).toBeNull();
  view.rerender(<Profile profile={{ ...sample, architecture_panel: true }} />);
  const field = screen.getByRole("textbox") as HTMLInputElement;
  fireEvent.change(field, { target: { value: "draft" } });
  const toggle = screen.getByText("How it works");
  expect(toggle.closest("details")?.open).toBe(false);
  fireEvent.click(toggle);
  const flows = screen.getByRole("combobox", { name: "Illustrative example" });
  screen.getByText(/Search Chroma/);
  fireEvent.change(flows, { target: { value: "skills" } });
  screen.getByText(/without inference/);
  fireEvent.change(flows, { target: { value: "summary" } });
  screen.getByText(/Confirm/);
  fireEvent.click(toggle);
  expect(field.value).toBe("draft");
});

test("the theme switch overrides the default appearance", () => {
  render(<Profile profile={sample} />);
  const toggle = screen.getByRole("button", { name: "Dark mode" });
  fireEvent.click(toggle);
  expect(toggle.getAttribute("aria-pressed")).toBe("true");
});

test("only enabled details open without a chat connection", () => {
  render(
    <Profile
      profile={{ ...sample, actions: ["overview"], overview: "Local guide" }}
    />,
  );
  expect(screen.queryByRole("textbox")).toBeNull();
  expect(screen.queryByText("Projects")).toBeNull();
  const toggle = screen.getByRole("button", { name: "Overview" });
  fireEvent.click(toggle);
  screen.getByText("Local guide");
  fireEvent.click(toggle);
  expect(screen.queryByText("Local guide")).toBeNull();
});

test("Markdown permits HTTPS links but no embeds, HTML or unsafe destinations", () => {
  const bio =
    "[Map](https://example.org) [bad](javascript:alert) [local](/resume) ![pixel](https://example.org/x) <b>raw</b>";
  render(<Profile profile={{ ...sample, bio, links: [], actions: [] }} />);
  expect(screen.getAllByRole("link").map((a) => a.textContent)).toEqual([
    "Map",
  ]);
  expect(screen.queryByRole("img")).toBeNull();
  expect(screen.queryByText(/<b>/)).toBeNull();
});

const sample: components["schemas"]["PublicProfile"] = {
  architecture_panel: false,
  name: "Lake Example",
  role: "Cartographer",
  bio: "I map **rivers**.",
  topics: ["GIS"],
  links: [{ label: "Atlas", url: "https://example.org/maps" }],
  accent: "jade",
  actions: ["chat"],
  project_options: {},
};

test("visitors can explore the profile and ask the assistant inline", () => {
  render(<Profile profile={sample} />);
  screen.getByRole("heading", { name: sample.name });
  screen.getByText("GIS");
  expect(screen.getByText("rivers").tagName).toBe("STRONG");
  expect(screen.getByRole("link", { name: /Atlas/ }).getAttribute("href")).toBe(
    "https://example.org/maps",
  );
  screen.getByRole("textbox", { name: "Ask the AI assistant" });
});

test("a project can be attached and removed without changing the draft", () => {
  render(
    <Profile
      profile={{
        ...sample,
        actions: ["chat", "projects"],
        projects: "Transit monitor",
        project_options: { route: "Route Watch" },
      }}
    />,
  );
  const field = screen.getByRole("textbox", { name: "Ask the AI assistant" });
  fireEvent.change(field, { target: { value: "What did it do?" } });
  fireEvent.click(screen.getByRole("button", { name: "Projects" }));
  fireEvent.click(
    screen.getByRole("button", { name: "Ask about Route Watch" }),
  );
  fireEvent.click(screen.getByRole("button", { name: "Remove Route Watch" }));
  expect(
    screen.queryByRole("button", { name: "Remove Route Watch" }),
  ).toBeNull();
  expect((field as HTMLInputElement).value).toBe("What did it do?");
});
