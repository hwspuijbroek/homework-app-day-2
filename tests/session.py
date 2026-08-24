"""
The saved workspace session, shared by every check.

A Databricks App is behind the workspace login, so a check that wants to run
against the deployed thing needs the same session a browser holds. `tests/
save_session.py` writes one; this reads it, in the two shapes the checks need:
cookies for `urllib`, and a storage-state path for Playwright.

Without the file everything falls back to the local app, which is what running
`./check.sh` bare has always done.
"""

import json
import os

# Same default as save_session.py writes to, so the checks find it without
# anyone having to remember an environment variable.
SESSION_FILE = os.path.expanduser(
    os.environ.get("DATABRICKS_SESSION", "~/.weerapp-session.json"))


def storage_state():
    """Path to the saved session, or None when there is none or it has expired."""
    if not (SESSION_FILE and os.path.exists(SESSION_FILE)):
        return None
    if expired():
        return None
    return SESSION_FILE


def expired():
    """
    Has the saved session run out?

    Worth its own check because the failure is otherwise unrecognisable: an
    expired cookie does not produce an error, it produces the sign-in page — so
    a check reports "no JSON returned" or "the app has no location field", and
    the real cause is that nobody has logged in for three days.
    """
    import time

    try:
        with open(SESSION_FILE) as handle:
            cookies = json.load(handle).get("cookies", [])
    except (OSError, ValueError):
        return False
    stamps = [c.get("expires", 0) for c in cookies if (c.get("expires") or 0) > 0]
    return bool(stamps) and max(stamps) < time.time()


def cookies_for_playwright():
    """
    The cookies in the shape `context.add_cookies()` takes.

    Not `storage_state`: that form wants `domain` + `path`, while a `__Host-`
    cookie — which is what Databricks Apps issues — is only valid without a
    domain attribute. Handed to `storage_state` it is silently ignored and the
    browser lands on the sign-in page, which is exactly what happened.
    """
    path = storage_state()
    if not path:
        return []
    try:
        with open(path) as handle:
            return json.load(handle).get("cookies", [])
    except (OSError, ValueError):
        return []


def cookie_header(url):
    """
    A `Cookie:` header for `urllib`, or None.

    Only cookies whose domain matches the target: a session file holds cookies
    for the workspace as well as the app, and sending the workspace's to the app
    is both pointless and careless.
    """
    path = storage_state()
    if not path:
        return None
    try:
        with open(path) as handle:
            state = json.load(handle)
    except (OSError, ValueError):
        return None

    host = url.split("//", 1)[-1].split("/", 1)[0]

    def belongs(cookie):
        # Cookies are stored either with a domain or, for the `__Host-` prefix
        # that Databricks Apps uses, as a url.
        domain = cookie.get("domain")
        if domain:
            return host.endswith(domain.lstrip("."))
        return host in cookie.get("url", "")

    pairs = [f"{c['name']}={c['value']}"
             for c in state.get("cookies", []) if belongs(c)]
    return "; ".join(pairs) or None


def describe():
    """One line for the check output, so it is never a mystery which app was tested."""
    if storage_state():
        return f"met opgeslagen sessie ({SESSION_FILE})"
    if SESSION_FILE and os.path.exists(SESSION_FILE) and expired():
        return (f"sessie VERLOPEN ({SESSION_FILE}) — maak een nieuwe met "
                "python3 tests/save_session.py --cookie '…'")
    return "zonder sessie (alleen een app zonder login is bereikbaar)"
