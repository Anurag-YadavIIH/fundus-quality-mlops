"""Release one image to Lambda, try it, make it live, and roll back if it fails.

    python scripts/release.py IMAGE MODEL_VERSION

GitHub Actions runs this after signing in. Each step is printed with its time, as evidence.
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.append("tests")
from conftest import draw_retina, jpeg

from fundusq.client import form

NAME, REGION = "fundus-quality", "ap-south-1"
TRIES = 12  # the first start is slow
# A drill sends a release straight to "live", to show that the rollback works.
DRILL = os.environ.get("DRILL") == "true"


def say(text: str) -> None:
    now = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    print(f"{now} {text}", flush=True)


def aws(*args: str) -> Any:
    command = ["aws", "lambda", *args, "--region", REGION, "--output", "json"]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr.strip())
    return json.loads(done.stdout) if done.stdout.strip() else None


def ask(url: str, path: str, photo: bytes | None = None) -> tuple[int, dict[str, Any]]:
    """One signed request. The keys are the short-lived ones of this job."""
    keys = {name: os.environ[f"AWS_{name}"] for name in ("ACCESS_KEY_ID", "SECRET_ACCESS_KEY")}
    with tempfile.TemporaryDirectory() as folder:
        # A settings file, so that the keys do not show in the list of running programs.
        settings = Path(folder) / "curl"
        settings.write_text(
            f'user = "{keys["ACCESS_KEY_ID"]}:{keys["SECRET_ACCESS_KEY"]}"\n'
            f'header = "x-amz-security-token: {os.environ["AWS_SESSION_TOKEN"]}"\n'
        )
        command = ["curl", "-sS", "--max-time", "60", "-K", str(settings)]
        command += ["--aws-sigv4", f"aws:amz:{REGION}:lambda", "-w", "\n%{http_code}"]
        if photo is not None:
            # As plain bytes. curl does not hash a form (-F), and AWS checks the hash.
            body, kind = form(photo)
            (Path(folder) / "body").write_bytes(body)
            command += ["-H", f"Content-Type: {kind}", "--data-binary", f"@{folder}/body"]
        done = subprocess.run([*command, url.rstrip("/") + path], capture_output=True, text=True)
    body, _, code = done.stdout.rpartition("\n")
    try:
        return int(code or 0), json.loads(body)
    except ValueError:
        return int(code or 0), {"text": body[:200] or done.stderr[:200]}


def problem(alias: str, model_version: str) -> str | None:
    """None if this address answers as it should."""
    url = aws("get-function-url-config", "--function-name", NAME, "--qualifier", alias)
    url = url["FunctionUrl"]
    for _ in range(TRIES):
        code, health = ask(url, "/health")
        if code == 200:
            break
        time.sleep(5)
    if code != 200 or health.get("model_version") != model_version:
        return f"health check: {code} {health}"
    code, answer = ask(url, "/grade", jpeg(draw_retina(1, 2400, 1600)))
    if code != 200 or answer.get("model_version") != model_version:
        return f"a drawn retina: {code} {answer}"
    code, answer = ask(url, "/grade", jpeg(np.full((600, 800, 3), 200, np.uint8)))
    if code != 422:
        return f"a picture that is not a retina: {code} {answer}"
    return None


def point(alias: str, version: str) -> None:
    aws("update-alias", "--function-name", NAME, "--name", alias, "--function-version", version)


def main() -> None:
    image, model_version = sys.argv[1:]
    before = aws("get-alias", "--function-name", NAME, "--name", "live")["FunctionVersion"]
    say(f"live is release {before}")
    aws("update-function-code", "--function-name", NAME, "--image-uri", image)
    subprocess.run(
        [
            "aws",
            "lambda",
            "wait",
            "function-updated-v2",
            "--function-name",
            NAME,
            "--region",
            REGION,
        ],
        check=True,
    )
    new = aws("publish-version", "--function-name", NAME)["Version"]
    wait = ["aws", "lambda", "wait", "published-version-active", "--region", REGION]
    subprocess.run([*wait, "--function-name", NAME, "--qualifier", new], check=True)
    say(f"published release {new}, model version {model_version}. Nobody uses it yet")

    if DRILL:
        say("DRILL: the trial is skipped, to test the rollback")
    else:
        point("next", new)
        if wrong := problem("next", model_version):
            say(f"BLOCKED before going live. {wrong}")
            sys.exit(1)
        say(f"release {new} passed its trial")

    point("live", new)
    say(f"release {new} is live")
    try:
        wrong = problem("live", model_version)
    except Exception as error:  # a check that cannot finish is a failed check
        wrong = f"{type(error).__name__}: {error}"
    if wrong:
        say(f"the live check failed. {wrong}")
        point("live", before)
        say(f"ROLLED BACK to release {before}")
        sys.exit(1)
    say(f"release {new} passed the live check")


if __name__ == "__main__":
    main()
