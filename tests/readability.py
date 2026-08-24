"""
Is every word on screen actually readable?

Written after a review found 56 elements below the WCAG AA contrast threshold —
9px text at 1.93:1 where 4.5:1 is required — in an app I had already called
finished twice. The screenshots showed it; I looked at them and did not see it.
A measurement takes ten lines and does not get tired.

    python tests/readability.py
    APP_URL=https://… python tests/readability.py

Not part of `pytest`: it drives a real browser against a running app.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from playwright.sync_api import sync_playwright

from session import cookies_for_playwright, describe, storage_state
JS = """() => {
  const lum = (r,g,b) => { const f=c=>{c/=255; return c<=0.03928?c/12.92:Math.pow((c+0.055)/1.055,2.4);};
    return 0.2126*f(r)+0.7152*f(g)+0.0722*f(b); };
  const parse = s => (s.match(/[\\d.]+/g)||[0,0,0]).map(Number);
  // Walk up for the first opaque-ish background.
  const bgOf = el => { let n = el;
    while (n && n !== document.documentElement) {
      const c = parse(getComputedStyle(n).backgroundColor);
      const a = c.length > 3 ? c[3] : 1;
      if (a > 0.5) return c.slice(0,3);
      n = n.parentElement;
    }
    return [15,23,42]; };
  const rows = [];
  document.getElementById('panelBody').querySelectorAll('*').forEach(el => {
    const t = el.textContent.trim();
    if (!t || el.children.length) return;
    if (/^[\p{Extended_Pictographic}\uFE0F\s]+$/u.test(t)) return;  // emoji colour themselves
    // Screen-reader-only text is clipped to a 1px box on purpose. A contrast
    // ratio for something nobody can see is not a finding, it is noise — and
    // noise is how a real one gets ignored. The signal is precise: a clip rect
    // plus a 1px box is the standard visually-hidden recipe, not an accident.
    const box = el.getBoundingClientRect();
    const clipped = getComputedStyle(el).clip !== 'auto' || getComputedStyle(el).clipPath !== 'none';
    if (clipped && box.width <= 2 && box.height <= 2) return;
    const cs = getComputedStyle(el);
    const fg = parse(cs.color).slice(0,3), bg = bgOf(el);
    const L1 = lum(...fg), L2 = lum(...bg);
    const ratio = (Math.max(L1,L2)+0.05)/(Math.min(L1,L2)+0.05);
    const px = parseFloat(cs.fontSize);
    const bold = parseInt(cs.fontWeight) >= 700;
    const large = px >= 24 || (px >= 18.66 && bold);
    const need = large ? 3 : 4.5;
    if (ratio < need) rows.push({txt: t.slice(0,34), px, ratio: +ratio.toFixed(2), need,
                                 color: cs.color});
  });
  const seen = new Set(), uniq = [];
  rows.sort((a,b)=>a.ratio-b.ratio).forEach(r => {
    const k = r.color + r.px; if (seen.has(k)) return; seen.add(k); uniq.push(r);
  });
  return {totalFailing: rows.length, examples: uniq.slice(0,12)};
}"""

def _new_page(browser, **kwargs):
    """
    A page that carries the workspace session when one was saved.

    Without it only an app without a login is reachable, which is why these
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


with sync_playwright() as p:
    b = p.chromium.launch()
    page = _new_page(b, viewport={"width": 1920, "height": 1080})
    # domcontentloaded, not load: the page pulls Tailwind, Font Awesome and
    # Leaflet from three CDNs plus map tiles from a fourth, and "load" waits for
    # all of them. What this check needs is an interactive app, which the
    # location field proves.
    page.goto(os.environ.get("APP_URL", "http://localhost:8000") + "/", wait_until="domcontentloaded")
    page.wait_for_selector("#locationInput", timeout=30000); page.wait_for_timeout(2000)
    page.click("#locationInput"); page.type("#locationInput", "Sprang-Capelle", delay=40)
    page.wait_for_selector(".suggestion", timeout=15000); page.wait_for_timeout(400)
    page.keyboard.press("ArrowDown"); page.keyboard.press("Enter"); page.wait_for_timeout(7000)
    r = page.evaluate(JS)
    failing = r["totalFailing"]
    print(f"Elementen onder de WCAG AA-drempel: {failing}\n")
    print(f"{'ratio':>6} {'nodig':>6} {'px':>5}  kleur                 tekst")
    for e in r["examples"]:
        print(f"{e['ratio']:>6} {e['need']:>6} {e['px']:>5.0f}  {e['color']:<21} {e['txt']}")
    b.close()

sys.exit(1 if failing else 0)
