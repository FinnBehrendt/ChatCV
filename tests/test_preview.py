"""Exercise the built preview through FastAPI without contacting external hosts."""

import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import Route, expect, sync_playwright

import main
from app.auth import auth
from app.config import load_config


@pytest.mark.browser
@pytest.mark.parametrize("width", [360, 1280])
@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_profile_keyboard(width, scheme, monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setattr(auth, "INVITE_CODES", {})
    monkeypatch.setattr(main, "config", load_config())
    client = TestClient(main.app)
    assert client.get("/v2").status_code == 200

    def serve(route: Route):
        request = route.request
        assert request.method == "GET"
        path = request.url.removeprefix("http://testserver")
        assert path.startswith("/v2") or path in {
            "/api/v1/profile",
            "/api/v1/history",
            "/auth/status",
        }
        response = client.get(path)
        route.fulfill(
            status=response.status_code,
            body=response.content,
            content_type=response.headers["content-type"],
        )

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(
            viewport={"width": width, "height": 800}, color_scheme=scheme
        )
        page.route("**/*", serve)
        page.goto("http://testserver/v2")
        expect(page.get_by_role("heading", name="John Doe")).to_be_visible()
        expect(page.get_by_role("button", name="Chat history")).to_be_visible()
        for name in [
            "Portfolio",
            "Dark mode",
            "Chat history",
            "New chat",
            "Ask the AI assistant",
            "Overview",
            "Projects",
        ]:
            page.keyboard.press("Tab")
            focus = page.locator(":focus")
            expect(focus).to_have_accessible_name(name)
            if name == "Dark mode":
                expect(focus).to_have_attribute(
                    "aria-pressed", str(scheme == "dark").lower()
                )
                page.keyboard.press("Space")
                expect(focus).to_have_attribute(
                    "aria-pressed", str(scheme != "dark").lower()
                )
            if name == "Chat history":
                page.keyboard.press("Enter")
                expect(page.get_by_role("dialog")).to_be_visible()
                expect(focus).to_have_accessible_name("Close history")
                page.keyboard.press("Escape")
                expect(focus).to_have_accessible_name("Chat history")
            if name == "Projects":
                page.keyboard.press("Enter")
                expect(page.get_by_text("Route Watch", exact=True)).to_be_visible()
                page.keyboard.press("Tab")
                expect(focus).to_have_accessible_name("Skills")
                page.keyboard.press("Tab")
                expect(focus).to_have_accessible_name("Summary")
                page.keyboard.press("Tab")
                expect(focus).to_have_accessible_name("Ask about Route Watch")
                page.keyboard.press("Enter")
                expect(focus).to_have_accessible_name("Ask the AI assistant")
                expect(
                    page.get_by_role("button", name="Remove Route Watch")
                ).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        browser.close()
