import { createRoot } from "react-dom/client";
import type { paths } from "./api";
import { Profile } from "./Profile";
import "./style.css";

type ResponseBody =
  paths["/api/v1/profile"]["get"]["responses"][200]["content"]["application/json"];
const root = createRoot(document.getElementById("root")!);
root.render(<p role="status">Loading profile…</p>);

fetch("/api/v1/profile")
  .then(async (response): Promise<ResponseBody> => {
    if (!response.ok) throw new Error("Profile unavailable");
    return response.json();
  })
  .then((profile) => {
    document.title = profile.name + " · ChatCV";
    root.render(<Profile profile={profile} />);
  })
  .catch(() =>
    root.render(
      <main role="alert">
        <p>Couldn’t load the profile.</p>
        <button onClick={() => location.reload()}>Try again</button>
      </main>,
    ),
  );
