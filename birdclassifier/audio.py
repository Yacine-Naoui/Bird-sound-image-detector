"""Fetch and play bird recordings from xeno-canto (API v3).

Public API is intentionally small:
    search_recordings(name)  -> list[Recording]
    download(recording)      -> Path
    Player.play(path)        -> None
    Player.stop()            -> None

The xeno-canto v3 API requires a free personal API key. Set it via:

    export XENO_CANTO_API_KEY=<your key from https://xeno-canto.org/account>

A `MissingAPIKeyError` is raised on the first network call if it is unset.
"""
from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "birdclassifier" / "audio"
XENO_CANTO_API = "https://xeno-canto.org/api/3/recordings"
API_KEY_ENV = "XENO_CANTO_API_KEY"
USER_AGENT = "birdclassifier/1.0 (+https://github.com/Yacine-Naoui/Bird-sound-image-detector)"
QUALITY_ORDER = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}


def _load_dotenv() -> None:
    """Tiny no-dep .env loader. Sets keys not already in os.environ.

    Looks in (1) the current working directory and (2) the repo root
    (parent of this package). First file found wins. Lines starting with
    `#` are comments; values may be wrapped in single or double quotes.
    """
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
        except OSError as e:
            log.warning("Could not read %s: %s", path, e)
        break  # only first found


_load_dotenv()


class MissingAPIKeyError(RuntimeError):
    """Raised when XENO_CANTO_API_KEY is not set (and not in .env)."""


def _get_api_key() -> str:
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key:
        raise MissingAPIKeyError(
            f"xeno-canto v3 requires an API key.\n"
            f"  1. Create a free account: https://xeno-canto.org/account\n"
            f"  2. Copy your API key from that page\n"
            f"  3. Add it to a .env file at the repo root:\n"
            f"        {API_KEY_ENV}=<your key>\n"
            f"     (or export it in your shell, then restart the app)"
        )
    return key


@dataclass
class Recording:
    id: str
    species: str
    url: str
    quality: str
    length: str
    recordist: str


def _clean_name(name: str) -> str:
    """`014.Indigo_Bunting` -> `Indigo Bunting` (preserves case)."""
    name = name.split(".", 1)[-1] if "." in name else name
    name = re.sub(r"[^a-zA-Z\s]", " ", name)
    return " ".join(name.split())


def _query_variants(name: str):
    """Yield xeno-canto `en:` query variants for a CUB-style class name.

    CUB uses underscores for both spaces and hyphens (`Red_winged_Blackbird`),
    but xeno-canto requires the canonical spelling (`Red-winged Blackbird`).
    Heuristic: lowercase middle tokens are the second half of a hyphenated
    compound and should be joined to the previous token with a hyphen.
    """
    parts = _clean_name(name).split()
    if not parts:
        return

    # Variant 1: smart hyphenation (lowercase middle tokens → hyphenated)
    smart: list[str] = []
    for tok in parts:
        if smart and tok and tok[0].islower():
            smart[-1] = smart[-1] + "-" + tok
        else:
            smart.append(tok)
    yield 'en:"' + " ".join(smart) + '"'

    # Variant 2: plain spaces (fallback for names without hyphens)
    plain = " ".join(parts)
    if plain != " ".join(smart):
        yield f'en:"{plain}"'


def _request_json(url: str, timeout: float) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def search_recordings(species_name: str, *, timeout: float = 10.0, limit: int = 20) -> list[Recording]:
    """Query xeno-canto for recordings of a species (CUB-style or common name).

    Tries hyphenated and non-hyphenated `en:` query variants and returns the
    first one that yields recordings. Raises MissingAPIKeyError if the
    XENO_CANTO_API_KEY environment variable is unset.
    """
    api_key = _get_api_key()  # fail fast if no key
    for query in _query_variants(species_name):
        params = {"query": query, "key": api_key, "per_page": "50"}
        url = f"{XENO_CANTO_API}?{urllib.parse.urlencode(params)}"
        log.info("xeno-canto query: %s", query)
        try:
            data = _request_json(url, timeout)
        except urllib.error.HTTPError as e:
            try:
                body = json.loads(e.read().decode("utf-8"))
                msg = body.get("message") or body.get("error") or str(e)
            except Exception:
                msg = str(e)
            raise RuntimeError(f"xeno-canto API error: {msg}") from e

        if isinstance(data.get("error"), (str, dict)):
            err = data.get("message") or data.get("error")
            raise RuntimeError(f"xeno-canto API error: {err}")

        recordings = data.get("recordings") or []
        if not recordings:
            continue  # try the next query variant

        out: list[Recording] = []
        for r in recordings:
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
    return []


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
