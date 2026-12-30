"""Atomic training artifacts with bounded Windows sharing-conflict retries."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import uuid


def retry_io(operation, *, attempts=8, sleep=None):
    sleep = sleep or time.sleep
    for attempt in range(attempts):
        try:
            return operation()
        except OSError as error:
            transient = isinstance(error, PermissionError) or getattr(error, 'winerror', None) in (5, 32, 33)
            if not transient or attempt + 1 >= attempts:
                raise
            sleep(min(.04 * 2 ** attempt, 1.))


def atomic_replace(source, destination):
    return retry_io(lambda: os.replace(source, destination))


def atomic_write(path, writer):
    """Keep the previous artifact until a complete temporary file replaces it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    try:
        retry_io(lambda: writer(temporary))
        with temporary.open('r+b') as stream:
            os.fsync(stream.fileno())
        atomic_replace(temporary, path)
    finally:
        try:
            retry_io(lambda: temporary.unlink(missing_ok=True))
        except OSError:
            pass


def atomic_write_json(path, value):
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    atomic_write(path, lambda temporary: temporary.write_text(content, encoding='utf-8'))
