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
    "Jimin", "Jung Kook", "BLACKPINK", "ROSÉ", "NewJeans",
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
        print("[INFO] Spotify credentials not set, skipping Spotify token.")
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
        print("[OK] Spotify token fetched.")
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
        print(f"[OK] Fetched {len(results)} songs from iTunes Top Songs ({country}).")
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
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is empty or missing.")
    client = genai.Client(api_key=GEMINI_API_KEY)
    config_kwargs = {"temperature": 0.7}
    if use_search:
        config_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]

    last_err = None
    for model_name in GEMINI_MODELS:
        for attempt in range(2):
            try:
                print(f"[INFO] Calling Gemini model: {model_name} (attempt {attempt+1})...")
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                if resp and resp.text:
                    print(f"[OK] Gemini responded ({len(resp.text)} chars).")
                    return resp.text.strip()
            except Exception as e:
                last_err = e
                print(f"[WARN] {model_name} (attempt {attempt+1}) failed: {e}")
                time.sleep(1)
    raise RuntimeError(f"All Gemini models failed: {last_err}")


# ==========================================
# BLUESKY THREAD SPLITTER & PUBLISHER
# ==========================================
def split_into_chunks(text: str, max_len: int = 285) -> list[str]:
    """Split long text into Bluesky-safe chunks without breaking words."""
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"^#{1,3}\s*", "", text, flags=re.MULTILINE)

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""

    for p in paragraphs:
        if len(current) + len(p) + 2 <= max_len:
            current = f"{current}\n\n{p}".strip() if current else p
        else:
            if current:
                chunks.append(current)
                current = ""
            words = p.split()
            for w in words:
                if len(current) + len(w) + 1 <= max_len:
                    current = f"{current} {w}".strip() if current else w
                else:
                    if current:
                        chunks.append(current)
                    current = w
    if current:
        chunks.append(current)
    return chunks


def download_image_bytes(url: str | None) -> bytes | None:
    if not url:
        return None
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        if len(r.content) > 950_000:
            print("[WARN] Image size > 950KB, skipping image embed.")
            return None
        return r.content
    except Exception as e:
        print(f"[WARN] Failed to download image: {e}")
        return None


def post_thread_to_bluesky(text: str, image_url: str | None = None, image_alt: str = "Music artwork") -> None:
    if not BSKY_HANDLE or not BSKY_PASSWORD:
        raise ValueError("BSKY_HANDLE or BSKY_PASSWORD is empty or missing.")
    print(f"[INFO] Logging into Bluesky as {BSKY_HANDLE}...")
    client = Client()
    client.login(BSKY_HANDLE, BSKY_PASSWORD)
    print("[OK] Bluesky login successful.")

    chunks = split_into_chunks(text, max_len=285)
    if not chunks:
        raise ValueError("Generated post text is empty.")

    embed = None
    img_bytes = download_image_bytes(image_url)
    if img_bytes:
        upload = client.upload_blob(img_bytes)
        embed = models.AppBskyEmbedImages.Main(
            images=[models.AppBskyEmbedImages.Image(alt=image_alt[:300], image=upload.blob)]
        )

    root_ref = None
    parent_ref = None

    for idx, chunk in enumerate(chunks):
        post_kwargs = {"text": chunk}
        if idx == 0 and embed:
            post_kwargs["embed"] = embed
        if root_ref and parent_ref:
            post_kwargs["reply_to"] = models.AppBskyFeedPost.ReplyRef(
                parent=parent_ref,
                root=root_ref,
            )

        res = client.send_post(**post_kwargs)
        ref = models.create_strong_ref(res)
        if idx == 0:
            root_ref = ref
        parent_ref = ref
        print(f"[OK] Posted chunk {idx+1}/{len(chunks)}")
        time.sleep(0.5)


# ==========================================
# 4 CORE BOT MODES (FAST & CONCISE ENGLISH)
# ==========================================
def run_new_release(state: dict, token: str | None) -> None:
    rel = find_latest_release(state, token)
    if not rel:
        print("[INFO] No unposted new releases found in this sample.")
        return

    link = rel["spotify_url"] or rel["apple_url"]
    prompt = f"""
You are a friendly, engaging music curator on social media.
Write a short, easy-to-understand post in natural English about this new music release:
- Title: {rel['title']}
- Artist: {rel['artist']}
- Album/Single: {rel['album']}
- Genre: {rel['genre']}
- Release date: {rel['release_date']}
- Listen link: {link}

REQUIRED rules:
- Write entirely in simple, natural, easy-to-read English.
- Maximum 250 words (concise and engaging for Bluesky).
- Use a few fitting music emojis.
- End with a short call-to-action to listen and include the exact link above.
- Do NOT use markdown formatting (** or #).
""".strip()

    text = generate_text(prompt, use_search=False)
    post_thread_to_bluesky(text, rel["cover_url"], f"Cover art for {rel['title']} by {rel['artist']}")
    state["posted_releases"].append(rel["id"])
    save_state(state)


def run_top_chart(state: dict, token: str | None) -> None:
    chart = fetch_itunes_top_songs(country="us", limit=10)
    if not chart:
        print("[ERROR] Failed to fetch today's top chart.")
        return

    today_str = datetime.now(WIB).strftime("%B %d, %Y")
    chart_lines = "\n".join([f"{c['rank']}. {c['title']} - {c['artist']}" for c in chart])

    prompt = f"""
You are a friendly music curator on social media.
Write a daily Top 10 Music Chart post for {today_str} based on this official chart data:
{chart_lines}

REQUIRED rules:
- Write entirely in simple, natural, easy-to-read English.
- Maximum 550 words (keep it crisp and scannable).
- Clearly list all songs from #1 to #10 with brief, fun commentary on a few highlights.
- End by asking readers which song they think will hold the #1 spot tomorrow.
- Do NOT use markdown formatting (** or #).
""".strip()

    text = generate_text(prompt, use_search=False)
    top_cover = chart[0].get("cover_url")
    post_thread_to_bluesky(text, top_cover, f"Cover art for today's #1 song: {chart[0]['title']}")

    state["last_chart_date"] = datetime.now(WIB).strftime("%Y-%m-%d")
    state["daily_chart"] = chart
    save_state(state)


def run_bedah_lagu(state: dict, token: str | None) -> None:
    chart = state.get("daily_chart", [])
    if not chart:
        print("[INFO] No Top 10 data in state.json yet, fetching fallback chart...")
        chart = fetch_itunes_top_songs(country="us", limit=10)
        state["daily_chart"] = chart

    done = set(state.get("bedah_lagu_done", []))
    target = next((c for c in chart if c["id"] not in done), None)
    if not target:
        print("[INFO] All Top 10 songs have been covered. Resetting history.")
        state["bedah_lagu_done"] = []
        target = chart[0]

    sp_info = search_spotify_track(f"{target['title']} {target['artist']}", token)
    cover_url = (sp_info["cover_url"] if sp_info and sp_info.get("cover_url") else target.get("cover_url"))
    link = (sp_info["spotify_url"] if sp_info and sp_info.get("spotify_url") else target.get("apple_url", ""))

    prompt = f"""
You are a music journalist. Write an accurate, easy-to-read Song Breakdown based on verified facts from music sites/official credits for:
- Title: {target['title']}
- Artist: {target['artist']}

Include facts verified via Google Search:
1. Songwriter(s) & producer(s) (if publicly available)
2. Genre and overall sound/vibe
3. Release year / album & the story or meaning behind the song
4. Listen link at the end: {link}

REQUIRED rules:
- Write entirely in simple, natural, easy-to-read English.
- Maximum 550 words (keep it crisp and engaging for Bluesky).
- Do not make up facts; if a specific credit (like producer) isn't found, just stick to verified details.
- Do NOT use markdown formatting (** or #).
""".strip()

    text = generate_text(prompt, use_search=True)
    post_thread_to_bluesky(text, cover_url, f"Cover art for {target['title']} by {target['artist']}")

    state["bedah_lagu_done"].append(target["id"])
    save_state(state)


def run_bedah_artis(state: dict, token: str | None) -> None:
    chart = state.get("daily_chart", [])
    if not chart:
        print("[INFO] No Top 10 data in state.json yet, fetching fallback chart...")
        chart = fetch_itunes_top_songs(country="us", limit=10)
        state["daily_chart"] = chart

    done = set(state.get("bedah_artis_done", []))
    target = next((c for c in chart if c["artist"].lower().strip() not in done), None)
    if not target:
        print("[INFO] All Top 10 artists have been covered. Resetting history.")
        state["bedah_artis_done"] = []
        target = chart[0]

    artist_name = target["artist"]
    photo_url, spotify_url = get_spotify_artist_image(artist_name, token)
    if not photo_url:
        photo_url = target.get("cover_url")

    prompt = f"""
You are a music journalist. Write an accurate, easy-to-read Artist Spotlight based on verified facts from online music articles for:
- Stage name: {artist_name}

Include facts verified via Google Search:
1. Real name & hometown/country
2. Background & how their career started
3. Major achievements or signature musical style
4. Their song currently on the chart: {target['title']}
5. Spotify link (if available): {spotify_url}

REQUIRED rules:
- Write entirely in simple, natural, easy-to-read English.
- Maximum 550 words (keep it crisp and engaging for Bluesky).
- Do not invent biographical facts.
- Do NOT use markdown formatting (** or #).
""".strip()

    text = generate_text(prompt, use_search=True)
    post_thread_to_bluesky(text, photo_url, f"Photo of {artist_name}")

    state["bedah_artis_done"].append(artist_name.lower().strip())
    save_state(state)


def main():
    parser = argparse.ArgumentParser(description="Music Bluesky Bot")
    parser.add_argument(
        "mode",
        choices=["new_release", "top_chart", "bedah_lagu", "bedah_artis"],
        help="Select which bot mode to run",
    )
    args = parser.parse_args()

    print(f"[START] bot.py started in mode: {args.mode}")
    state = load_state()
    token = get_spotify_token()

    if args.mode == "new_release":
        run_new_release(state, token)
    elif args.mode == "top_chart":
        run_top_chart(state, token)
    elif args.mode == "bedah_lagu":
        run_bedah_lagu(state, token)
    elif args.mode == "bedah_artis":
        run_bedah_artis(state, token)
    print(f"[DONE] bot.py finished mode: {args.mode}")


if __name__ == "__main__":
    main()
