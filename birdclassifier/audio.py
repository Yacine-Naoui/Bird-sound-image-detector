"""Fetch and play bird recordings from xeno-canto.

Public API is intentionally small:
    search_recordings(name)  -> list[Recording]
    download(recording)      -> Path
    Player.play(path)        -> None
    Player.stop()            -> None
"""
from __future__ import annotations

import json
import logging
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "birdclassifier" / "audio"
XENO_CANTO_API = "https://xeno-canto.org/api/2/recordings"
USER_AGENT = "birdclassifier/1.0 (+https://github.com/)"
QUALITY_ORDER = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}


@dataclass
class Recording:
    id: str
    species: str
    url: str
    quality: str
    length: str
    recordist: str


def _clean_name(name: str) -> str:
    """`014.Indigo_Bunting` -> `Indigo Bunting`."""
    name = name.split(".", 1)[-1] if "." in name else name
    name = re.sub(r"[^a-zA-Z\s]", " ", name)
    return " ".join(name.split())


def _request_json(url: str, timeout: float) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def search_recordings(species_name: str, *, timeout: float = 10.0, limit: int = 20) -> list[Recording]:
    """Query xeno-canto for recordings of a species (common name or scientific)."""
    query = _clean_name(species_name)
    if not query:
        return []
    url = f"{XENO_CANTO_API}?query={urllib.parse.quote(query)}"
    log.info("xeno-canto query: %s", query)
    data = _request_json(url, timeout)

    out: list[Recording] = []
    for r in data.get("recordings", []):
        file_url = r.get("file") or ""
        if not file_url:
            continue
        if file_url.startswith("//"):
            file_url = "https:" + file_url
        out.append(
            Recording(
                id=str(r.get("id", "")),
                species=f"{r.get('gen', '')} {r.get('sp', '')}".strip(),
                url=file_url,
                quality=str(r.get("q", "?")).upper(),
                length=str(r.get("length", "?")),
                recordist=str(r.get("rec", "")),
            )
        )
    out.sort(key=lambda x: QUALITY_ORDER.get(x.quality, 99))
    return out[:limit]


def download(rec: Recording, cache_dir: Path | str = DEFAULT_CACHE_DIR, *, timeout: float = 30.0) -> Path:
    """Download a recording to the cache, returning the local path. Re-uses cached file."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"xc_{rec.id}.mp3"
    if path.exists() and path.stat().st_size > 0:
        return path

    log.info("Downloading recording %s", rec.id)
    req = urllib.request.Request(rec.url, headers={"User-Agent": USER_AGENT})
    tmp = path.with_suffix(".mp3.part")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as f:
            while chunk := resp.read(65536):
                f.write(chunk)
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return path


class Player:
    """Thin pygame.mixer wrapper. Lazy-imports pygame so it's only required when used."""

    _initialized = False

    @classmethod
    def _ensure(cls) -> None:
        if cls._initialized:
            return
        try:
            import pygame  # noqa: F401
        except ImportError as e:
            raise RuntimeError("pygame is required for audio playback. Install with: pip install pygame") from e
        import pygame
        pygame.mixer.init()
        cls._initialized = True

    @classmethod
    def play(cls, path: Path | str) -> None:
        cls._ensure()
        import pygame
        pygame.mixer.music.stop()
        pygame.mixer.music.load(str(path))
        pygame.mixer.music.play()

    @classmethod
    def stop(cls) -> None:
        if not cls._initialized:
            return
        import pygame
        pygame.mixer.music.stop()

    @classmethod
    def is_playing(cls) -> bool:
        if not cls._initialized:
            return False
        import pygame
        return bool(pygame.mixer.music.get_busy())


def fetch_and_cache_best(species_name: str, cache_dir: Path | str = DEFAULT_CACHE_DIR) -> tuple[Path, Recording] | None:
    """Convenience: search, pick the best recording, download it. Returns None if nothing found."""
    recs = search_recordings(species_name)
    if not recs:
        return None
    return download(recs[0], cache_dir=cache_dir), recs[0]
