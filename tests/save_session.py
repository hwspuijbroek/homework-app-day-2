"""
Log in once, so every check can run against the deployed app.

The Databricks App sits behind the workspace login: a full OAuth flow with PKCE
that ends on a sign-in page. A personal access token does not get through it —
verified, it redirects to the same page — so the checks have only ever run
against a local copy. That is a real gap, because local and deployed differ in
runtime, in environment, and in how far behind the deployment is.

This opens a real browser, waits for you to sign in, and writes the resulting
session to a file. Nothing here asks for or stores a password: the browser
handles the login, and what lands on disk is the same session cookie your
browser already holds.

    python tests/save_session.py

Run it on a machine with a screen. Afterwards:

    APP_URL=https://…databricksapps.com \\
    DATABRICKS_SESSION=~/.weerapp-session.json ./check.sh

The file expires when the workspace session does; re-run this when a check
starts reporting a redirect to the login page.
"""

import json
import os
import sys

from playwright.sync_api import sync_playwright

# No default. The URL contains a workspace id, and baking one specific workspace
# into a repo other people can read is both a small leak and a trap: somebody
# else would silently save a session for an app that is not theirs.
APP_URL = os.environ.get("APP_URL")
SESSION_FILE = os.path.expanduser(
    os.environ.get("DATABRICKS_SESSION", "~/.weerapp-session.json"))


def has_display():
    """A headed browser needs somewhere to draw. A devcontainer has nowhere."""
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) \
        or sys.platform == "darwin"


def explain_no_display():
    print("Geen scherm beschikbaar — een browser kan hier niets tonen, dus inloggen")
    print("gaat zo niet. Twee wegen die wel werken:\n")
    print("  1. Plak de cookie uit je eigen browser (snelst, geen installatie):")
    print("     - open de app in je browser en log in")
    print("     - open de ontwikkelaarsconsole (F12) en plak daar:")
    print("           copy(document.cookie)")
    print("       (of kopieer de regel uit het cookie-overzicht; beide vormen werken)")
    print("     - draai daarna hier:")
    print("           python3 tests/save_session.py --cookie '<geplakte tekst>'\n")
    print("  2. Draai dit script op je eigen machine, waar wel een scherm is,")
    print("     en kopieer het resulterende bestand hierheen.\n")
    return 2


def save_from_cookie(raw):
    """
    Turn a `document.cookie` string into the same file Playwright would write.

    Not a lesser path: `document.cookie` holds exactly the session cookies the
    app checks, and this is the only route that works from a container without
    a display — which is where this project actually lives.
    """
    host = APP_URL.split("//", 1)[-1].split("/", 1)[0]
    cookies = []

    # Two shapes reach this: `document.cookie` gives "a=1; b=2", while copying a
    # row out of the browser's cookie inspector gives tab-separated columns.
    if "\t" in raw:
        for line in raw.strip().splitlines():
            columns = line.split("\t")
            if len(columns) >= 2 and columns[0].strip():
                cookies.append((columns[0].strip(), columns[1].strip()))
    else:
        for part in raw.split(";"):
            if "=" in part:
                name, value = part.strip().split("=", 1)
                cookies.append((name, value))

    # The `url` form, not domain+path: a `__Host-` cookie is only valid without a
    # domain attribute, and Databricks Apps uses exactly that prefix.
    cookies = [{
        "name": name, "value": value, "url": f"https://{host}/",
        "expires": -1, "httpOnly": True, "secure": True, "sameSite": "Lax",
    } for name, value in cookies]
    if not cookies:
        print("Geen cookies herkend in wat je meegaf.")
        return 1

    with open(SESSION_FILE, "w") as handle:
        json.dump({"cookies": cookies, "origins": []}, handle)
    os.chmod(SESSION_FILE, 0o600)

    print(f"{len(cookies)} cookies opgeslagen in {SESSION_FILE} (alleen voor jou leesbaar).")
    print("\nControleren of het werkt:")
    print(f"    APP_URL={APP_URL} DATABRICKS_SESSION={SESSION_FILE} \\")
    print("      python3 tests/golden_questions.py")
    return 0


def main():
    if not APP_URL:
        print("Zet eerst APP_URL, bijvoorbeeld:")
        print("    export APP_URL=$(databricks apps get <naam> -o json | "
              "python3 -c 'import json,sys; print(json.load(sys.stdin)[\"url\"])')")
        return 2

    if len(sys.argv) > 2 and sys.argv[1] == "--cookie":
        return save_from_cookie(sys.argv[2])
    if not has_display():
        return explain_no_display()

    print(f"Openen: {APP_URL}")
    print("Log in in het venster dat opent. Zodra de app zichtbaar is, sluit je het venster.\n")

    with sync_playwright() as p:
        # Headed on purpose: this is the one step that needs a person.
        browser = p.chromium.launch(headless=False)
        context = browser.new_context()
        page = context.new_page()
        page.goto(APP_URL + "/", wait_until="domcontentloaded", timeout=120000)

        # Wait until the app itself is on screen rather than the login page.
        try:
            page.wait_for_selector("#locationInput", timeout=300000)
            print("Ingelogd — de app is geladen.")
        except Exception:
            print("Geen app gezien binnen vijf minuten. Sessie wordt niet opgeslagen.")
            browser.close()
            return 1

        context.storage_state(path=SESSION_FILE)
        browser.close()

    os.chmod(SESSION_FILE, 0o600)
    print(f"\nSessie opgeslagen in {SESSION_FILE} (alleen voor jou leesbaar).")
    print("De controles gebruiken hem vanaf nu automatisch:\n")
    print(f"    APP_URL={APP_URL} DATABRICKS_SESSION={SESSION_FILE} ./check.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
