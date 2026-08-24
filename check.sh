#!/usr/bin/env bash
#
# Everything that has to pass before a deploy.
#
# This exists because of a pattern, not a policy. Every defect a user found in
# this app lived in the seam between two individually correct pieces: the
# keyword router returned `activity` and the classifier could not; the vector
# index was built and never queried; the day was parsed and then overwritten.
# The unit suite passed through all three, because unit tests look at pieces.
#
# The three checks below look at seams, and they were each run by hand — which
# is another way of saying they were run when I remembered to.
#
#   ./check.sh              against a locally running app
#   APP_URL=https://… ./check.sh
#
# Exits non-zero on the first failure, so it can gate a deploy.

set -euo pipefail

cd "$(dirname "$0")"
APP_URL="${APP_URL:-http://localhost:8000}"

step() { printf '\n\033[1m── %s\033[0m\n' "$1"; }

if [[ -n "${DATABRICKS_SESSION:-}" && -f "${DATABRICKS_SESSION/#\~/$HOME}" ]]; then
    printf 'Live controles draaien tegen \033[1m%s\033[0m met de opgeslagen sessie.\n' "$APP_URL"
else
    printf 'Live controles draaien tegen \033[1m%s\033[0m.\n' "$APP_URL"
    printf 'Voor de gedeployde app: python3 tests/save_session.py, daarna DATABRICKS_SESSION=… ./check.sh\n'
fi

step "Unit tests (hermetisch: geen database, geen model, geen LLM)"
python3 -m pytest -q

# Before the live checks, because it needs only the database and it is the one
# thing nothing looked at until a person spotted a theme park that shut in 2007.
step "Corpus: deugen de uitjes zelf?"
python3 tests/corpus_quality.py

# Before the live checks, because it needs no server and no session — and
# because it covers the code every live check is blind to. check.sh runs
# everything against an app whose classifier is working, so the deterministic
# router was never exercised by the gate at all. That is how it came to be
# missing the off_topic wall: five of the gate's own questions failed with the
# model off, invisibly.
step "Zonder model: houdt de bewaking stand?"
python3 tests/degraded_gate.py

# Needs only the database and the venue model, so it runs before anything live.
# Not a pass/fail on quality — it reports two numbers and fails only under a
# floor, because a measurement nobody can act on is decoration.
step "Zoekkwaliteit: vindt het vectorzoeken het juiste soort plek?"
# Not piped to `tail`: that would make the exit code tail's, and a floor breach
# would pass silently. The same mistake once hid a failing check in deploy.sh.
if eval_out=$(python3 tests/retrieval_eval.py); then
    printf '%s\n' "$eval_out" | tail -5
else
    printf '%s\n' "$eval_out"
    exit 1
fi

step "Inline JavaScript"
python3 - <<'PY'
import re, subprocess, sys, tempfile, pathlib
html = pathlib.Path("templates/index.html").read_text()
blocks = re.findall(r"<script>(.*?)</script>", html, re.S)
if not blocks:
    sys.exit("geen inline script gevonden")
with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
    f.write(blocks[-1])
    path = f.name
subprocess.run(["node", "--check", path], check=True)
print("ok")
PY

# Everything below needs the app up. Skipped rather than failed when it is not,
# so the hermetic half stays useful on a laptop with no database.
#
# Note what that means: with no app running this script exits 0 having checked
# only the hermetic half. `deploy.sh` then proceeds. That is deliberate — a
# laptop without a database should still be able to run the tests — but it is
# not "nothing can get through unchecked".
if ! curl -sf -o /dev/null --max-time 5 "$APP_URL/" 2>/dev/null; then
    printf '\n\033[33mApp niet bereikbaar op %s — de live controles worden overgeslagen.\033[0m\n' "$APP_URL"
    printf 'Start hem met: ./run-local.sh (zoals in Databricks) of python3 app.py\n'
    exit 0
fi

step "Routering: nemen echte vragen de juiste route?"
APP_URL="$APP_URL" python3 tests/golden_questions.py

step "Trouw: zegt het antwoord alleen wat de feiten zeiden?"
APP_URL="$APP_URL" python3 tests/answer_faithfulness.py

step "Leesbaarheid: haalt elke tekst de WCAG AA-drempel?"
APP_URL="$APP_URL" python3 tests/readability.py

step "Interactie: klikbaar, bereikbaar, en geen oude gegevens"
APP_URL="$APP_URL" python3 tests/interaction.py

printf '\n\033[32mAlles goed.\033[0m\n'
