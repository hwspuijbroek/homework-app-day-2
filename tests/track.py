"""
Remember what a check measured, so "did that help?" has an answer.

The evaluation scripts print a number and forget it. That is fine for a deploy
gate, which only needs a boolean — but it means the question "did rewriting the
venue text help?" can only be answered from memory, and memory is exactly what
this project keeps catching itself getting wrong.

MLflow is used for the half that fills the gap and no more: params and metrics
per run, so two runs can be compared. Deliberately *not* used for the checks
themselves — `answer_faithfulness.py` compares an answer to the fact bundle the
app returned, number by number, which is a deterministic check that an LLM judge
would only make probabilistic.

Silent and optional by design: if mlflow is not installed or the tracking URI is
not set, `record()` does nothing and the check runs exactly as before. A gate
that fails because telemetry is unavailable would be worse than no telemetry.

    MLFLOW_TRACKING_URI=databricks MLFLOW_EXPERIMENT=/Users/…/weerapp-eval \\
        python3 tests/retrieval_eval.py
"""

import hashlib
import os
import subprocess


def _git_sha():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return "unknown"


def _prompt_fingerprint():
    """
    Which prompts were live for this measurement.

    A hash rather than a prompt registry: the comments *around* those prompts in
    llm.py are the most valuable thing in the file — why the place name is a user
    message, why history is withheld from compose — and a registry template
    loses them. Git already versions the text; this ties a number to a version.
    """
    try:
        import llm
        return {
            "classify_prompt": hashlib.sha256(llm.CLASSIFY_SYSTEM.encode()).hexdigest()[:12],
            "compose_prompt": hashlib.sha256(llm.COMPOSE_SYSTEM.encode()).hexdigest()[:12],
        }
    except Exception:
        return {}


def record(run_name, params=None, metrics=None):
    """
    Log one measurement, or do nothing at all.

    Returns True when it was recorded, so a caller can say so — and False
    without complaint when it was not, which is the normal case locally.
    """
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return False
    try:
        import mlflow
    except ImportError:
        return False

    try:
        experiment = os.environ.get("MLFLOW_EXPERIMENT")
        if experiment:
            mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({
                "git_sha": _git_sha(),
                **_prompt_fingerprint(),
                **{k: str(v) for k, v in (params or {}).items()},
            })
            mlflow.log_metrics({k: float(v) for k, v in (metrics or {}).items()})
        return True
    except Exception as e:
        # Never fail a check over telemetry.
        print(f"  (meting niet vastgelegd: {e})")
        return False
