#!/usr/bin/env bash
#
# Deploy, but only through the gate.
#
# `check.sh` existed before this did, and that was the whole problem: running it
# was a separate act of will, so it got skipped exactly when the pressure to
# ship was highest — which is when the seams break. Every defect a user found in
# this app lived in a seam. Wiring the checks in front of the deploy is a
# two-line change that makes skipping them a deliberate act rather than an
# oversight.
#
#   ./deploy.sh                     run the checks, then deploy
#   ./deploy.sh --skip-checks       deploy anyway (say why in the commit)
#
# The checks run against the *local* app, because that is what is about to be
# uploaded. Deploying without a local app running is possible — check.sh skips
# its live half and says so — but then only the hermetic tests have vouched for
# the code, and this script says that out loud.

set -euo pipefail

cd "$(dirname "$0")"

APP_NAME="${APP_NAME:-support-ticket-app}"
PROFILE="${DATABRICKS_PROFILE:-free-edition}"

# Derived from whoever is logged in, not hard-coded. The path used to carry a
# personal email address, which is fine in a private checkout and is a thing you
# hand to strangers the moment the repo goes public. Override WORKSPACE_PATH to
# deploy somewhere else.
if [[ -z "${WORKSPACE_PATH:-}" ]]; then
    ME=$(databricks current-user me --profile "$PROFILE" -o json 2>/dev/null \
         | python3 -c "import json,sys; print(json.load(sys.stdin).get('userName',''))" 2>/dev/null)
    if [[ -z "$ME" ]]; then
        printf '\033[31mKan niet bepalen wie er is ingelogd.\033[0m\n'
        printf 'Log in met: databricks auth login --profile %s\n' "$PROFILE"
        printf 'Of zet WORKSPACE_PATH zelf.\n'
        exit 1
    fi
    WORKSPACE_PATH="/Workspace/Users/${ME}/$(basename "$PWD")"
fi

skip_checks=false
[[ "${1:-}" == "--skip-checks" ]] && skip_checks=true

step() { printf '\n\033[1m══ %s\033[0m\n' "$1"; }

if $skip_checks; then
    printf '\033[33mControles overgeslagen op verzoek. Alleen doen als je weet waarom.\033[0m\n'
else
    step "Controles"
    if ! ./check.sh; then
        printf '\n\033[31mControles gefaald — er wordt niet gedeployed.\033[0m\n'
        printf 'Repareer het, of gebruik ./deploy.sh --skip-checks als je een reden hebt.\n'
        exit 1
    fi
fi

step "Uploaden naar de workspace"
databricks sync . "$WORKSPACE_PATH" --full --profile "$PROFILE"

# Databricks refuses to deploy while the app is stopped or a previous deployment
# is still settling, and both happen routinely on Free Edition. Wait rather than
# fail: an operator who has to re-run a deploy by hand will eventually re-run it
# without the checks.
step "Wachten tot de app deploybaar is"
for _ in $(seq 1 60); do
    state=$(databricks apps get "$APP_NAME" --profile "$PROFILE" -o json 2>/dev/null \
        | python3 -c "
import json, sys
d = json.load(sys.stdin)
active = (d.get('active_deployment') or {}).get('status', {}).get('state')
pending = (d.get('pending_deployment') or {}).get('status', {}).get('state')
compute = d.get('compute_status', {}).get('state')
busy = 'IN_PROGRESS' in (active or '', pending or '')
print('WACHT' if busy or compute != 'ACTIVE' else 'KLAAR', compute or '?', active or '-')
" 2>/dev/null || echo "WACHT ? ?")

    printf '   %s\n' "$state"
    [[ "$state" == KLAAR* ]] && break

    # A stopped compute never becomes ready on its own.
    if [[ "$state" == *STOPPED* || "$state" == *UNAVAILABLE* ]]; then
        databricks apps start "$APP_NAME" --profile "$PROFILE" >/dev/null 2>&1 || true
    fi
    sleep 20
done

step "Deployen"
# The CLI polls the deployment until it finishes, and that poll can lose its
# connection ("unexpected EOF") while the deployment itself carries on and
# succeeds. Taking the exit code at face value then reports a failed deploy for
# code that is live — and skips the checks that would have verified it, which is
# the wrong way round to be wrong. So ask the workspace what actually happened.
if ! databricks apps deploy "$APP_NAME" \
        --source-code-path "$WORKSPACE_PATH" \
        --profile "$PROFILE"; then
    printf '\n\033[33mDe deploy-opdracht brak af. Navragen wat er echt gebeurd is…\033[0m\n'
    for _ in $(seq 1 30); do
        actual=$(databricks apps get "$APP_NAME" --profile "$PROFILE" -o json 2>/dev/null | python3 -c "
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    print('ONBEKEND'); raise SystemExit
print(((d.get('active_deployment') or {}).get('status') or {}).get('state') or 'GEEN')
" 2>/dev/null || echo ONBEKEND)
        printf '   %s\n' "$actual"
        [[ "$actual" == "SUCCEEDED" ]] && break
        [[ "$actual" == "FAILED" ]] && { printf '\033[31mDeploy echt mislukt.\033[0m\n'; exit 1; }
        sleep 20
    done
    if [[ "$actual" != "SUCCEEDED" ]]; then
        printf '\033[31mGeen geslaagde deploy kunnen vaststellen (%s).\033[0m\n' "$actual"
        exit 1
    fi
    printf '\033[32mDe deploy was tóch geslaagd; de verbinding viel weg tijdens het wachten.\033[0m\n'
fi

printf '\n\033[32mGedeployed.\033[0m\n'
APP_INFO=$(databricks apps get "$APP_NAME" --profile "$PROFILE" -o json 2>/dev/null || true)
printf '%s' "$APP_INFO" | python3 -c "
import json, sys
d = json.load(sys.stdin)
print('   app :', d.get('app_status', {}).get('state'))
print('   url :', d.get('url'))
" || true

# The checks before the deploy run against a local copy, and local is not what
# ships: no auth proxy, a different server, and — the one that actually bit —
# latency near zero. A stale-marker bug that was invisible locally showed four
# markers from the previous town against the deployed app. So run the live
# checks again, here, where the difference exists.
DEPLOYED_URL=$(printf '%s' "$APP_INFO" | python3 -c "
import json, sys
print(json.load(sys.stdin).get('url') or '')" 2>/dev/null || true)
SESSION_FILE="${DATABRICKS_SESSION:-$HOME/.weerapp-session.json}"

if [[ -z "$DEPLOYED_URL" ]]; then
    printf '\n\033[33mGeen URL gevonden — de gedeployde app is niet nagelopen.\033[0m\n'
elif [[ ! -f "$SESSION_FILE" ]]; then
    printf '\n\033[33mGeen opgeslagen sessie — de gedeployde app is niet nagelopen.\033[0m\n'
    printf 'Draai: python3 tests/save_session.py\n'
else
    step "Nalopen van de gedeployde app"
    export APP_URL="$DEPLOYED_URL" DATABRICKS_SESSION="$SESSION_FILE"
    after=0
    # Full output when a check fails, a summary when it passes. Piping every
    # check through `tail -3` cut off the one line that named what broke, so the
    # gate reported "1 problemen" and then hid it — which is worse than not
    # checking, because it looks like it was checked.
    for suite in golden_questions answer_faithfulness readability interaction; do
        if out=$(python3 "tests/$suite.py" 2>&1); then
            printf '%s\n' "$out" | tail -3
        else
            printf '%s\n' "$out"
            after=1
        fi
    done
    if [[ $after -ne 0 ]]; then
        printf '\n\033[31mDe gedeployde app faalt op iets dat lokaal goed ging.\033[0m\n'
        printf 'De deploy staat er al — repareer en deploy opnieuw.\n'
        exit 1
    fi
    printf '\n\033[32mOok gedeployd goed.\033[0m\n'
fi
