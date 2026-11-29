"""Model weights on disk: where they live and how they get there.

`download_model` is picky's (server/sam.py) minus the gated-repo token: fetch
to a temp file and `os.replace()` it into place, so a crashed download never
leaves a truncated file that an existence check would trust.
"""

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path


def download_model(url: str, dest: Path, on_progress=None, expected_sha256: str | None = None) -> None:
    """Fetch `url` to `dest` atomically.

    `on_progress(bytes_done, bytes_total)` is called once per chunk, only while
    bytes move; `bytes_total` is None without a Content-Length.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".tmp")
    digest = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as resp:
            length = resp.headers.get("Content-Length")
            total = int(length) if length and length.isdigit() else None
            done = 0
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if on_progress:
                    on_progress(done, total)
        got = digest.hexdigest()
        if expected_sha256 and got.lower() != expected_sha256.lower():
            raise RuntimeError(
                f"checksum mismatch for {dest.name}: expected {expected_sha256}, got {got}"
            )
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    print(f"splicebox: downloaded {dest.name} ({dest.stat().st_size} bytes, "
          f"sha256 {got})")
