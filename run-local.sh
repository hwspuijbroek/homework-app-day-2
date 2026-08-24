#!/usr/bin/env bash
#
# Run the app the way Databricks runs it.
#
# `python3 app.py` starts Werkzeug's development server: one thread, debug on,
# an auto-reloader that restarts mid-request, and a different error path. Every
# check in check.sh was written against that, while the thing being shipped runs
# under gunicorn with eight threads and no debugger — so "works locally" was
# never quite a statement about production.
#
# This reads the command and the environment straight out of app.yaml, so the
# two cannot drift: change the deployment and this changes with it.
#
#   ./run-local.sh              foreground
#   ./run-local.sh --background start detached, print the log path

set -euo pipefail
cd "$(dirname "$0")"

eval "$(python3 - <<'PY'
import shlex, yaml
config = yaml.safe_load(open("app.yaml"))
for entry in config.get("env", []):
    print(f"export {entry['name']}={shlex.quote(str(entry['value']))}")
print("APP_COMMAND=" + shlex.quote(" ".join(config["command"])))
PY
)"

printf '\033[1mDraait zoals in Databricks:\033[0m %s\n' "$APP_COMMAND"

if [[ "${1:-}" == "--background" ]]; then
    log="$(mktemp -t weerapp-XXXX.log)"
    setsid nohup $APP_COMMAND > "$log" 2>&1 < /dev/null &
    disown
    printf 'log: %s\n' "$log"
else
    exec $APP_COMMAND
fi
