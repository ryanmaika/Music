import argparse
import base64
import json
import os
import random
import re
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import requests
from atproto import Client, models
from google import genai
from google.genai import types

# ==========================================
# CONFIGURATION & ENV
# ==========================================
WIB = timezone(timedelta(hours=7))
STATE_FILE = Path("data/state.json")

BSKY_HANDLE = os.environ.get("BSKY_HANDLE", "")
BSKY_PASSWORD = os.environ.get("BSKY_PASSWORD", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
SPOTIFY_CLIENT_ID = os.environ.get("SPOTIFY_CLIENT_ID", "")
SPOTIFY_CLIENT_SECRET = os.environ.get("SPOTIFY_CLIENT_SECRET", "")

# Gemini fallback model chain (fast & reliable)
GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]

# Top 50 Global Artists watchlist for hourly new-release checks
WATCHLIST_ARTISTS = [
    "Bruno Mars", "The Weeknd", "Taylor Swift", "Billie Eilish", "Sabrina Carpenter",
    "SZA", "Kendrick Lamar", "Drake", "Lady Gaga", "Ariana Grande",
    "Justin Bieber", "Rihanna", "Bad Bunny", "Dua Lipa", "Chappell Roan",
    "Olivia Rodrigo", "Doja Cat", "Post Malone", "Ed Sheeran", "Coldplay",
    "Beyoncé", "Travis Scott", "Future", "Metro Boomin", "Tyler, The Creator",
    "Frank Ocean", "Daniel Caesar", "Tyla", "Charli xcx", "Gracie Abrams",
    "Benson Boone", "Teddy Swims", "Hozier", "Lana Del Rey", "Kanye West",
    "Eminem", "Playboi Carti", "21 Savage", "J. Cole", "Khalid",
    "Sia", "Adele", "Harry Styles", "Shakira", "Karol G",
    "Jimin", "Jung Kook", "BLACKPINK", "ROSÉ", "NewJeans" "Ryan Maika",
]

# How many random artists to check per hourly run
ARTISTS_PER_RUN = 15

# Maximum age of a song (in days) for new_release mode
MAX_RELEASE_AGE_DAYS = 90


# ==========================================
# STATE MANAGEMENT (ANTI-DUPLICATE)
# ==========================================
def load_state() -> dict:
    if not STATE_FILE.exists():
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        return {
            "last_chart_date": "",
            "daily_chart": [],
            "posted_releases": [],
            "bedah_lagu_done": [],
            "bedah_artis_done": [],
        }
    with open(STATE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    # Keep history compact so state.json stays lightweight
    state["posted_releases"] = state["posted_releases"][-300:]
    state["bedah_lagu_done"] = state["bedah_lagu_done"][-200:]
    state["bedah_artis_done"] = state["bedah_artis_done"][-200:]
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


# ==========================================
# SPOTIFY & ITUNES API HELPERS
# ==========================================
def get_spotify_token() -> str | None:
    if not SPOTIFY_CLIENT_ID or not SPOTIFY_CLIENT_SECRET:
        return None
    auth_str = f"{SPOTIFY_CLIENT_ID}:{SPOTIFY_CLIENT_SECRET}"
    b64_auth = base64.b64encode(auth_str.encode()).decode()
    try:
        r = requests.post(
            "https://accounts.spotify.com/api/token",
            headers={"Authorization": f"Basic {b64_auth}"},
            data={"grant_type": "client_credentials"},
            timeout=10,
        )
        r.raise_for_status()
        return r.json().get("access_token")
    except Exception as e:
        print(f"[WARN] Failed to fetch Spotify token: {e}")
        return None


def search_spotify_track(query: str, token: str | None) -> dict | None:
    if not token:
        return None
    try:
        r = requests.get(
            "https://api.spotify.com/v1/search",
            headers={"Authorization": f"Bearer {token}"},
            params={"q": query, "type": "track", "limit": 1},
            timeout=10,
        )
        r.raise_for_status()
        items = r.json().get("tracks", {}).get("items", [])
        if not items:
            return None
        t = items[0]
        images = t.get("album", {}).get("images", [])
        return {
            "id": t["id"],
            "title": t["name"],
            "artist": t["artists"][0]["name"],
            "artist_id": t["artists"][0]["id"],
            "album": t["album"]["name"],
            "release_date": t["album"].get("release_date", ""),
            "cover_url": images[0]["url"] if images else None,
            "spotify_url": t.get("external_urls", {}).get("spotify", ""),
        }
    except Exception as e:
        print(f"[WARN] Spotify track search failed: {e}")
        return None


def get_spotify_artist_image(artist_name: str, token: str | None) -> tuple[str | None, str]:
    if not token:
        return None, ""
    try:
        r = requests.get(
            "https://api.spotify.com/v1/search",
            headers={"Authorization": f"Bearer {token}"},
            params={"q": artist_name, "type": "artist", "limit": 1},
            timeout=10,
        )
        r.raise_for_status()
        items = r.json().get("artists", {}).get("items", [])
        if not items:
            return None, ""
        a = items[0]
        images = a.get("images", [])
        return (images[0]["url"] if images else None), a.get("external_urls", {}).get("spotify", "")
    except Exception as e:
        print(f"[WARN] Spotify artist search failed: {e}")
        return None, ""


def fetch_itunes_top_songs(country: str = "us", limit: int = 10) -> list[dict]:
    """Fetch daily Top 10 songs for free without an API key."""
    url = f"https://itunes.apple.com/{country}/rss/topsongs/limit={limit}/json"
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        entries = r.json().get("feed", {}).get("entry", [])
        results = []
        for idx, e in enumerate(entries, start=1):
            title = e.get("im:name", {}).get("label", "")
            artist = e.get("im:artist", {}).get("label", "")
            images = e.get("im:image", [])
            cover_url = images[-1].get("label", "").replace("170x170", "600x600") if images else None
            link = e.get("id", {}).get("label", "")
            results.append({
                "rank": idx,
                "id": f"{artist.lower().strip()} - {title.lower().strip()}",
                "title": title,
                "artist": artist,
                "cover_url": cover_url,
                "apple_url": link,
            })
        return results
    except Exception as e:
        print(f"[ERROR] Failed to fetch iTunes Top Songs ({country}): {e}")
        return []


def find_latest_release(state: dict, token: str | None) -> dict | None:
    """Check a random sample of artists for releases within MAX_RELEASE_AGE_DAYS."""
    today = datetime.now(WIB).date()
    posted = set(state.get("posted_releases", []))

    sample_artists = random.sample(WATCHLIST_ARTISTS, min(ARTISTS_PER_RUN, len(WATCHLIST_ARTISTS)))
    print(f"[INFO] Checking {len(sample_artists)} random artists for releases (last {MAX_RELEASE_AGE_DAYS} days)...")

    for artist in sample_artists:
        try:
            r = requests.get(
                "https://itunes.apple.com/search",
                params={"term": artist, "entity": "song", "limit": 5, "country": "us"},
                timeout=6,
            )
            r.raise_for_status()
            results = r.json().get("results", [])
        except Exception:
            continue

        results.sort(key=lambda x: x.get("releaseDate", ""), reverse=True)
        for item in results:
            rel_str = item.get("releaseDate", "")[:10]
            track_id = str(item.get("trackId", ""))
            if not rel_str or not track_id or track_id in posted:
                continue
            try:
                rel_date = datetime.strptime(rel_str, "%Y-%m-%d").date()
            except ValueError:
                continue

            if (today - rel_date).days <= MAX_RELEASE_AGE_DAYS:
                title = item.get("trackName", "")
                art = item.get("artistName", artist)
                sp_info = search_spotify_track(f"{title} {art}", token)
                cover_url = (
                    sp_info["cover_url"]
                    if sp_info and sp_info.get("cover_url")
                    else item.get("artworkUrl100", "").replace("100x100", "600x600")
                )
                return {
                    "id": track_id,
                    "title": title,
                    "artist": art,
                    "album": item.get("collectionName", ""),
                    "genre": item.get("primaryGenreName", "Pop"),
                    "release_date": rel_str,
                    "cover_url": cover_url,
                    "spotify_url": sp_info["spotify_url"] if sp_info else "",
                    "apple_url": item.get("trackViewUrl", ""),
                }
        time.sleep(0.1)
    return None


# ==========================================
# GOOGLE GEMINI API (WITH SEARCH GROUNDING)
# ==========================================
def generate_text(prompt: str, use_search: bool = False) -> str:
    client = genai.Client(api_key=GEMINI_API_KEY)
    config_kwargs = {"temperature": 0.7}
    if use_search:
        config_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]

    last_err = None
    for model_name in GEMINI_MODELS:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                if resp and resp.text:
                    return resp.text.strip()
            except Exception as e:
                last_err = e
                print(f"[WARN] {model_name} (attempt {attempt+1}) failed: {e}")
                time.sleep(1)
    raise RuntimeError(f"All Gemini models failed: {last_err}")
