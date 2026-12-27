"""Send a photo to the service. Light, so that a script needs no training package."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
import uuid
from typing import Any


def form(photo: bytes) -> tuple[bytes, str]:
    """The body and its content type. The name of the original is never sent."""
    edge = uuid.uuid4().hex
    head = (
        f"--{edge}\r\n"
        'Content-Disposition: form-data; name="photo"; filename="photo.jpg"\r\n'
        "Content-Type: image/jpeg\r\n\r\n"
    )
    body = head.encode() + photo + f"\r\n--{edge}--\r\n".encode()
    return body, f"multipart/form-data; boundary={edge}"


def send(url: str, photo: bytes) -> dict[str, Any]:
    """One photo as a web form would send it."""
    body, kind = form(photo)
    request = urllib.request.Request(f"{url}/grade", body, {"Content-Type": kind})
    try:
        with urllib.request.urlopen(request) as reply:
            answer: dict[str, Any] = json.loads(reply.read())
    except urllib.error.HTTPError as error:
        if error.code != 422:  # refused photos are counted. Anything else is a fault.
            raise
        answer = json.loads(error.read())
    return answer
