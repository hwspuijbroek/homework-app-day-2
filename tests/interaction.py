"""
The things a unit test cannot see.

An unclickable button, a focus ring clipped away by a mask, a stale render that
arrives after the user has moved on — none of these are visible from Python.
They are also exactly where this app's defects have lived: in the seam between
two pieces that are each correct on their own.

    python tests/interaction.py
    APP_URL=https://… python tests/interaction.py

Driven by the same Playwright harness as tests/readability.py. Not part of
`pytest`, which stays hermetic.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from playwright.sync_api import sync_playwright

from session import cookies_for_playwright, describe, storage_state

URL = os.environ.get("APP_URL", "http://localhost:8000") + "/"


def _new_page(browser, **kwargs):
    """
    A page that carries the workspace session when one was saved.

    Without it only an app without a login is reachable, which meant these
    checks had only ever run against a local copy — while the thing being
    shipped runs elsewhere, under a different server, and is usually a few
    commits behind.
    """
    context = browser.new_context(**kwargs)
    if storage_state():
        # add_cookies, not storage_state: that form requires domain+path, while
        # a `__Host-` cookie — which is what a Databricks App issues — is only
        # valid without a domain. Handed to storage_state it is dropped without
        # a word and the browser lands on the sign-in page.
        context.add_cookies(cookies_for_playwright())
    return context.new_page()


def open_app(page):
    """
    Load the page and wait for the *app*, not for the internet.

    `wait_until="load"` waits for every subresource, and this page pulls
    Tailwind, Font Awesome and Leaflet from three CDNs plus map tiles from a
    fourth. One slow tile server and the check fails with a thirty-second
    timeout that says nothing about the app. What matters is that the app is
    interactive, which the location field appearing proves.
    """
    try:
        page.goto(URL, wait_until="domcontentloaded", timeout=20000)
    except Exception as first:
        # Who is stuck: the server, or this browser? Ask the server directly,
        # with Playwright out of the way. Measured once at 17.7s for a route
        # that only sends a static file — so the request was queued, not slow.
        # The app runs one gunicorn worker with eight threads (production too),
        # and the page's own calls to Buienradar, Lakebase and the LLM can hold
        # all eight while a fresh navigation waits behind them. Three theories
        # were argued from a bare timeout before this line existed; all wrong.
        import time
        import urllib.request
        start = time.monotonic()
        try:
            urllib.request.urlopen(URL, timeout=25).read(200)
            waited = time.monotonic() - start
            verdict = (f"server antwoordt pas na {waited:.1f}s — verzoeken staan in de rij"
                       if waited > 1 else
                       f"server antwoordt in {waited:.2f}s — de browser hing, niet de app")
        except Exception as e:
            verdict = f"server antwoordt ook niet ({e})"
        print(f"          paginalading mislukt: {str(first).splitlines()[0]}")
        print(f"          {verdict} — nog een poging")
        page.goto(URL, wait_until="domcontentloaded", timeout=30000)
    page.wait_for_selector("#locationInput", timeout=30000)
    page.wait_for_timeout(1500)


problems = []


def check(condition, message):
    print(f"  {'ok  ' if condition else 'FOUT'}  {message}")
    if not condition:
        problems.append(message)


def pick(page, place):
    """Choose a place through the real picker, the way a user does."""
    page.click("#locationInput")
    page.fill("#locationInput", "")
    page.type("#locationInput", place, delay=30)
    page.wait_for_selector(".suggestion", timeout=15000)
    page.wait_for_timeout(400)
    page.keyboard.press("ArrowDown")
    page.keyboard.press("Enter")


def geolocate_button_is_clickable(page, width):
    """
    The panel used to sit on top of the geolocate button between 721 and 755px:
    both carry z-1000 and the panel is later in the DOM, so it swallowed the
    click and "gebruik mijn locatie" quietly did nothing.
    """
    page.set_viewport_size({"width": width, "height": 900})
    open_app(page)
    hit = page.evaluate("""() => {
      const b = document.getElementById('geolocateBtn').getBoundingClientRect();
      const el = document.elementFromPoint(b.x + b.width / 2, b.y + b.height / 2);
      return el ? el.closest('#geolocateBtn') !== null : false;
    }""")
    return hit


def first_suggestion_is_clickable(page, width):
    """
    On mobile the layer toggle moves to top:5rem and painted over the first
    suggestion — the row people click most.
    """
    page.set_viewport_size({"width": width, "height": 900})
    failures = []
    page.on("requestfailed", lambda r: failures.append(f"{r.url[-60:]} {r.failure}"))
    page.on("response", lambda r: failures.append(f"{r.url[-60:]} HTTP {r.status}")
            if r.status >= 400 else None)
    open_app(page)
    page.click("#locationInput")
    page.type("#locationInput", "Amersfoort", delay=30)
    try:
        page.wait_for_selector(".suggestion", timeout=15000)
    except Exception:
        # A raw Playwright traceback says "selector not found" and nothing about
        # why, which cost three runs. Say what the page actually contained.
        state = page.evaluate("""() => {
          const l = document.getElementById('suggestions');
          return {lijst: l ? l.className : 'ontbreekt', kinderen: l ? l.children.length : 0,
                  invoer: (document.getElementById('locationInput') || {}).value};
        }""")
        print(f"          geen suggestie op {width}px: {state}")
        if failures:
            print(f"          mislukte verzoeken: {failures[:3]}")
        return False
    page.wait_for_timeout(400)
    hit = page.evaluate("""() => {
      const s = document.querySelector('.suggestion').getBoundingClientRect();
      const el = document.elementFromPoint(s.x + s.width / 2, s.y + s.height / 2);
      return el ? el.closest('.suggestion') !== null : false;
    }""")
    return hit


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch()

        # One page for every check, resized rather than replaced. Ten separate
        # contexts against one gunicorn worker with eight threads — the same
        # setting production runs — left keep-alive connections holding threads,
        # and whichever check ran eighth hung for thirty seconds. Which check
        # that was depended on the order, so it looked like a different bug each
        # time. A real visitor has one browser too.
        page = _new_page(browser, viewport={"width": 1440, "height": 900})

        print("\nBreedtes waar het paneel de knoppen kan afdekken")
        for width in (719, 730, 747, 760, 767, 769, 900):
            check(geolocate_button_is_clickable(page, width),
                  f"{width}px — locatieknop is klikbaar")

        print("\nDe eerste suggestie mag door niets worden afgedekt")
        for width in (390, 730, 900):
            check(first_suggestion_is_clickable(page, width),
                  f"{width}px — eerste suggestie is klikbaar")

        page.set_viewport_size({"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        open_app(page)

        print("\nUurstrook: bereikbaar en zichtbaar met het toetsenbord")
        pick(page, "Amersfoort")
        page.wait_for_timeout(6000)

        focusable = page.evaluate("""() => {
          const s = document.querySelector('.hour-strip');
          if (!s) return null;
          s.focus();
          return document.activeElement === s;
        }""")
        check(focusable is True, "de strook kan focus krijgen")

        # A focusable element with no visible indicator is a WCAG 2.4.7 failure —
        # and the mask on this strip clips an outline drawn outside the box.
        ring = page.evaluate("""() => {
          const s = document.querySelector('.hour-strip');
          if (!s) return null;
          s.focus();
          const cs = getComputedStyle(s);
          return {shadow: cs.boxShadow, outline: cs.outlineStyle};
        }""")
        check(bool(ring) and (ring["shadow"] not in ('none', '') or ring["outline"] != 'none'),
              f"de focus is zichtbaar (niet weggeknipt door de mask): {ring}")

        scrolls = page.evaluate("""() => {
          const s = document.querySelector('.hour-strip');
          if (!s || s.scrollWidth <= s.clientWidth) return null;
          const before = s.scrollLeft;
          s.scrollLeft = before + 80;
          const moved = s.scrollLeft > before;
          s.scrollLeft = before;
          return moved;
        }""")
        check(scrolls is not False, "de strook is te scrollen")

        condition = page.evaluate("""() => {
          const hidden = document.querySelectorAll('.hour-strip .visually-hidden');
          return {aantal: hidden.length, eerste: hidden[0] ? hidden[0].textContent.trim() : null};
        }""")
        check(condition["aantal"] > 0 and (condition["eerste"] or "") != "",
              f"de weersconditie wordt aan een schermlezer verteld: {condition['eerste']!r}")

        print("\nSnel wisselen van locatie mag geen oude gegevens tonen")
        pick(page, "Groningen")
        page.wait_for_timeout(150)          # deliberately mid-flight
        pick(page, "Maastricht")
        page.wait_for_timeout(9000)

        state = page.evaluate("""() => {
          const heading = [...document.querySelectorAll('#forecastStrip p')]
              .map(p => p.textContent).find(t => t.includes('Verwachting voor')) || '';
          const card = document.getElementById('activityCard');
          return {heading, activiteiten: card ? card.innerText.slice(0, 400) : ''};
        }""")
        check("Maastricht" in state["heading"] and "Groningen" not in state["heading"],
              f"de verwachting hoort bij de gekozen plaats: {state['heading']!r}")
        # Groningen's venues are ~300km away; if any of them survived the switch
        # the activity card is describing the previous town.
        check("Groninger" not in state["activiteiten"],
              "de uitjes horen bij de gekozen plaats")


        print("\nUitjes-markers: bereikbaar en op hun eigen plek")
        pick(page, "Maastricht")
        page.wait_for_timeout(9000)

        # Weather-independent by construction: which four venues appear depends on
        # today's forecast, so nothing here counts markers or assumes collisions.
        markers = page.evaluate("""() => {
          const els = [...document.querySelectorAll('.poi-marker')];
          return els.map(el => {
            const r = el.getBoundingClientRect();
            const top = document.elementsFromPoint(r.x + r.width / 2, r.y + r.height / 2);
            return {
              lat: parseFloat(el.dataset.lat), lon: parseFloat(el.dataset.lon),
              reachable: !!(top[0] && top[0].closest(".poi-marker") === el),
            };
          });
        }""")
        check(len(markers) > 0, f"er staan uitjes-markers op de kaart ({len(markers)})")
        check(all(m["lat"] and m["lon"] for m in markers),
              "elke marker draagt zijn echte coordinaten")

        print("\nDe rij is de weg naar de kaart")
        # This is the fix for the overlap: not moving markers apart — which would
        # need a spread wider than the real distances between them, i.e. a lie
        # about position — but making the row reach the marker underneath.
        hover = page.evaluate("""() => {
          const row = document.querySelector(".venue");
          if (!row) return null;
          row.dispatchEvent(new MouseEvent("mouseover", {bubbles: true}));
          return {
            active: document.querySelectorAll(".poi-marker--active").length,
            popup: document.querySelectorAll(".leaflet-popup").length,
          };
        }""")
        check(bool(hover) and hover["active"] == 1,
              f"hoveren over een rij licht precies een marker op ({hover})")
        check(bool(hover) and hover["popup"] >= 1,
              "en opent zijn popup, ook als de marker onder een andere ligt")

        reachable_by_row = page.evaluate("""() => {
          const rows = [...document.querySelectorAll(".venue")];
          return rows.every(row => {
            row.dispatchEvent(new MouseEvent("mouseover", {bubbles: true}));
            return document.querySelectorAll(".poi-marker--active").length === 1;
          });
        }""")
        check(reachable_by_row is True,
              "elke suggestie is via zijn rij bereikbaar, ook de onderliggende")

        print("\nEen nieuwe plaats laat geen markers van de vorige achter")
        # Compare coordinates, don't count. Counting asserted "zero markers 400ms
        # after the switch", which the deployed app failed by being *fast*: it
        # had already drawn Groningen's four. The thing that must never happen is
        # a marker from the previous town surviving, and only its coordinates can
        # tell you that — Maastricht sits at 50.8°N, Groningen at 53.2°.
        before = {(m["lat"], m["lon"]) for m in markers}
        pick(page, "Groningen")
        page.wait_for_timeout(400)
        after = page.evaluate(
            '[...document.querySelectorAll(".poi-marker")]'
            '.map(e => [parseFloat(e.dataset.lat), parseFloat(e.dataset.lon)])')
        survivors = [c for c in after if (c[0], c[1]) in before]
        check(not survivors,
              f"geen enkele marker van de vorige plaats overleeft de wissel "
              f"({len(survivors)} van {len(after)})")

        if errors:
            check(False, f"JavaScript-fouten: {errors[:3]}")
        else:
            check(True, "geen JavaScript-fouten")

        page.context.close()
        browser.close()

    print(f"\n{len(problems)} problemen")
    return len(problems)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
