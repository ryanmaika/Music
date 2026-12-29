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
# KONFIGURASI & ENV
# ==========================================
WIB = timezone(timedelta(hours=7))
STATE_FILE = Path("data/state.json")

BSKY_HANDLE = os.environ.get("BSKY_HANDLE", "")
BSKY_PASSWORD = os.environ.get("BSKY_PASSWORD", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
SPOTIFY_CLIENT_ID = os.environ.get("SPOTIFY_CLIENT_ID", "")
SPOTIFY_CLIENT_SECRET = os.environ.get("SPOTIFY_CLIENT_SECRET", "")

# Tambahan Env untuk Facebook Page & Threads
FB_PAGE_ID = os.environ.get("FB_PAGE_ID", "")
FB_ACCESS_TOKEN = os.environ.get("FB_ACCESS_TOKEN", "")
THREADS_USER_ID = os.environ.get("THREADS_USER_ID", "")
THREADS_ACCESS_TOKEN = os.environ.get("THREADS_ACCESS_TOKEN", "")

# Prioritas region & batas rilisan harian
PRIORITY_MARKET = "US"
MAX_NEW_RELEASES_PER_DAY = 5
MAX_RELEASES_PER_RUN = 1

# Batas aman Spotify Web API Search saat ini
SPOTIFY_SEARCH_LIMIT = 10

# Konfigurasi Filter Anti-AI
AI_MAX_RELEASES_IN_30_DAYS = 6  # Jika >= 6 rilisan dalam 30 hari, dianggap AI-farm/bot
AI_KEYWORDS_PATTERN = re.compile(
    r"(\bai\b|\ba\.i\.\b|artificial\s+intelligence|ai[-\s]?generated|ai\s+music|"
    r"ai\s+singer|virtual\s+singer|suno\s*ai|udio\s*ai|\bsuno\b|\budio\b|"
    r"neural\s+music|synthesized\s+voice|bot\s+music|vocaloid)",
    re.IGNORECASE,
)

# Model Groq aktif untuk new_release, top_chart, dan fallback
GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]

# Rantai model Gemini untuk bedah_lagu & bedah_artis (dengan Google Search)
GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]

# Keyword genre/tema acak untuk memilih lagu atau penyanyi bebas dari Spotify API
DISCOVERY_SEEDS = [
    "pop", "rock", "r&b", "hip-hop", "indie", "alternative",
    "jazz", "soul", "k-pop", "electronic", "folk", "acoustic",
    "a", "e", "i", "o", "love", "night", "time", "star",
]


# ==========================================
# MANAJEMEN STATE (ANTI-DUPLIKAT & LIMIT)
# ==========================================
def load_state() -> dict:
    if not STATE_FILE.exists():
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        return {
            "last_chart_date": "",
            "daily_release_date": "",
            "daily_release_count": 0,
            "weekly_chart": [],
            "posted_releases": [],
            "bedah_lagu_done": [],
            "bedah_artis_done": [],
            "ai_artist_blacklist": [],
        }
    with open(STATE_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("daily_release_date", "")
    data.setdefault("daily_release_count", 0)
    data.setdefault("weekly_chart", [])
    data.setdefault("ai_artist_blacklist", [])
    return data


def save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    state["posted_releases"] = state["posted_releases"][-500:]
    state["bedah_lagu_done"] = state["bedah_lagu_done"][-300:]
    state["bedah_artis_done"] = state["bedah_artis_done"][-300:]
    state["ai_artist_blacklist"] = state.get("ai_artist_blacklist", [])[-1000:]
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


# ==========================================
# FILTER ANTI-AI (HEURISTIK SPOTIFY API)
# ==========================================
def _mark_ai_blacklist(state: dict | None, artist_id: str) -> None:
    if state is None or not artist_id:
        return
    bl = state.setdefault("ai_artist_blacklist", [])
    if artist_id not in bl:
        bl.append(artist_id)


def is_suspected_ai_artist(
    artist_id: str,
    artist_name: str,
    token: str,
    state: dict | None = None,
    album_id: str | None = None,
    title: str = "",
    artist_data: dict | None = None,
) -> bool:
    """
    Mendeteksi indikasi artis/lagu AI menggunakan metadata Spotify API:
    1. Cache blacklist lokal di state.json
    2. Keyword AI pada nama artis & judul lagu
    3. Keyword AI pada label & copyrights album (/v1/albums/{id})
    4. Pola spam rilisan massal dalam 30 hari terakhir (/v1/artists/{id}/albums)
    """
    if state and artist_id in state.get("ai_artist_blacklist", []):
        print(f"[SKIP-AI] Artis '{artist_name}' ({artist_id}) ada di blacklist AI.")
        return True

    # 1. Cek keyword pada nama artis & judul lagu
    if AI_KEYWORDS_PATTERN.search(artist_name or "") or AI_KEYWORDS_PATTERN.search(title or ""):
        print(f"[SKIP-AI] Terdeteksi keyword AI pada nama/judul: '{artist_name}' - '{title}'")
        _mark_ai_blacklist(state, artist_id)
        return True

    headers = {"Authorization": f"Bearer {token}"}

    # 2. Cek metadata label & copyrights album jika album_id tersedia
    if album_id:
        try:
            r_alb = requests.get(
                f"https://api.spotify.com/v1/albums/{album_id}",
                headers=headers,
                timeout=10,
            )
            if r_alb.ok:
                alb_info = r_alb.json()
                label = alb_info.get("label", "")
                copyrights = " ".join(c.get("text", "") for c in alb_info.get("copyrights", []))
                if AI_KEYWORDS_PATTERN.search(label) or AI_KEYWORDS_PATTERN.search(copyrights):
                    print(
                        f"[SKIP-AI] Terdeteksi keyword AI pada label/copyright album '{title}': "
                        f"label='{label}'"
                    )
                    _mark_ai_blacklist(state, artist_id)
                    return True
        except Exception as e:
            print(f"[WARN] Gagal cek metadata album anti-AI ({album_id}): {e}")

    # 3. Cek pola spam rilisan (AI-farm) di 30 hari terakhir
    if artist_id:
        try:
            r_rel = requests.get(
                f"https://api.spotify.com/v1/artists/{artist_id}/albums",
                headers=headers,
                params={"include_groups": "single,album", "limit": 20},
                timeout=10,
            )
            if r_rel.ok:
                albums = r_rel.json().get("items", [])
                cutoff = (datetime.now(WIB) - timedelta(days=30)).strftime("%Y-%m-%d")
                recent_count = sum(
                    1
                    for a in albums
                    if len(a.get("release_date", "")) == 10 and a.get("release_date", "") >= cutoff
                )
                if recent_count >= AI_MAX_RELEASES_IN_30_DAYS:
                    print(
                        f"[SKIP-AI] Artis '{artist_name}' merilis {recent_count} rilisan dalam "
                        f"30 hari terakhir (indikasi AI-farm)."
                    )
                    _mark_ai_blacklist(state, artist_id)
                    return True
        except Exception as e:
            print(f"[WARN] Gagal cek riwayat rilisan anti-AI ({artist_id}): {e}")

    return False


# ==========================================
# HELPER SPOTIFY API
# ==========================================
def get_spotify_token() -> str:
    if not SPOTIFY_CLIENT_ID or not SPOTIFY_CLIENT_SECRET:
        raise ValueError("SPOTIFY_CLIENT_ID atau SPOTIFY_CLIENT_SECRET belum di-set.")
    auth_str = f"{SPOTIFY_CLIENT_ID}:{SPOTIFY_CLIENT_SECRET}"
    b64_auth = base64.b64encode(auth_str.encode()).decode()
    r = requests.post(
        "https://accounts.spotify.com/api/token",
        headers={"Authorization": f"Basic {b64_auth}"},
        data={"grant_type": "client_credentials"},
        timeout=10,
    )
    r.raise_for_status()
    print("[OK] Token Spotify berhasil diambil.")
    return r.json()["access_token"]


def find_today_releases(
    state: dict,
    token: str,
    limit_needed: int,
    country: str = PRIORITY_MARKET,
) -> list[dict]:
    """
    Mengambil rilisan baru di Spotify (prioritas US) via /v1/search tag:new
    dengan limit=10 dan beberapa halaman offset, lalu memfilter release_date hari ini
    serta melewati artis/lagu terindikasi AI.
    """
    today_str = datetime.now(WIB).strftime("%Y-%m-%d")
    posted = set(state.get("posted_releases", []))
    found: dict[str, dict] = {}
    headers = {"Authorization": f"Bearer {token}"}

    for offset in (0, 10, 20, 30, 40):
        if len(found) >= limit_needed:
            break
        try:
            r = requests.get(
                "https://api.spotify.com/v1/search",
                headers=headers,
                params={
                    "q": "tag:new",
                    "type": "album",
                    "market": country,
                    "limit": SPOTIFY_SEARCH_LIMIT,
                    "offset": offset,
                },
                timeout=10,
            )
            if not r.ok:
                print(
                    f"[WARN] Gagal fetch search tag:new (offset={offset}): "
                    f"{r.status_code} - {r.text}"
                )
                break

            items = r.json().get("albums", {}).get("items", [])
            if not items:
                break

            for alb in items:
                album_id = alb.get("id", "")
                rel_date = alb.get("release_date", "")
                if (
                    rel_date != today_str
                    or not album_id
                    or album_id in posted
                    or album_id in found
                ):
                    continue

                # Cek filter anti-AI untuk setiap artis di rilisan ini
                artists = alb.get("artists", [])
                title = alb.get("name", "")
                if any(
                    is_suspected_ai_artist(
                        a.get("id", ""),
                        a.get("name", ""),
                        token,
                        state=state,
                        album_id=album_id,
                        title=title,
                    )
                    for a in artists
                ):
                    continue

                images = alb.get("images", [])
                found[album_id] = {
                    "id": album_id,
                    "title": title,
                    "artist": ", ".join(a["name"] for a in artists),
                    "album_type": alb.get("album_type", "single"),
                    "release_date": rel_date,
                    "total_tracks": alb.get("total_tracks", 1),
                    "cover_url": images[0]["url"] if images else None,
                    "spotify_url": alb.get("external_urls", {}).get("spotify", ""),
                }
                if len(found) >= limit_needed:
                    break
        except Exception as e:
            print(f"[WARN] Error fetch search tag:new (offset={offset}): {e}")
            break

    releases = list(found.values())[:limit_needed]
    print(
        f"[INFO] Ditemukan {len(found)} rilisan baru human ({country}) hari ini ({today_str}); "
        f"akan diproses: {len(releases)}."
    )
    return releases


def fetch_random_spotify_track(state: dict, token: str) -> dict | None:
    """Memilih satu lagu secara bebas dari Spotify API yang bukan AI dan belum pernah dibedah."""
    done = set(state.get("bedah_lagu_done", []))
    headers = {"Authorization": f"Bearer {token}"}

    for _ in range(5):
        seed = random.choice(DISCOVERY_SEEDS)
        offset = random.randint(0, 50)
        try:
            r = requests.get(
                "https://api.spotify.com/v1/search",
                headers=headers,
                params={
                    "q": seed,
                    "type": "track",
                    "limit": SPOTIFY_SEARCH_LIMIT,
                    "offset": offset,
                    "market": PRIORITY_MARKET,
                },
                timeout=10,
            )
            if not r.ok:
                print(
                    f"[WARN] Gagal search lagu acak (q={seed}, offset={offset}): "
                    f"{r.status_code} - {r.text}"
                )
                continue

            items = r.json().get("tracks", {}).get("items", [])
            random.shuffle(items)
            for t in items:
                if t["id"] in done:
                    continue

                artists = t.get("artists", [])
                album_id = t.get("album", {}).get("id", "")
                if any(
                    is_suspected_ai_artist(
                        a.get("id", ""),
                        a.get("name", ""),
                        token,
                        state=state,
                        album_id=album_id,
                        title=t["name"],
                    )
                    for a in artists
                ):
                    continue

                images = t.get("album", {}).get("images", [])
                return {
                    "id": t["id"],
                    "title": t["name"],
                    "artist": artists[0]["name"],
                    "album": t["album"]["name"],
                    "release_date": t["album"].get("release_date", ""),
                    "popularity": t.get("popularity", 0),
                    "cover_url": images[0]["url"] if images else None,
                    "spotify_url": t.get("external_urls", {}).get("spotify", ""),
                }
        except Exception as e:
            print(f"[WARN] Error search lagu acak di Spotify: {e}")
    return None


def fetch_random_spotify_artist(state: dict, token: str) -> dict | None:
    """Memilih satu penyanyi manusia secara bebas dari Spotify API yang punya foto dan belum pernah dibedah."""
    done = set(state.get("bedah_artis_done", []))
    headers = {"Authorization": f"Bearer {token}"}

    for attempt in range(5):
        seed = random.choice(DISCOVERY_SEEDS)
        offset = random.randint(0, 20)
        try:
            r = requests.get(
                "https://api.spotify.com/v1/search",
                headers=headers,
                params={
                    "q": seed,
                    "type": "artist",
                    "limit": SPOTIFY_SEARCH_LIMIT,
                    "offset": offset,
                    "market": PRIORITY_MARKET,
                },
                timeout=10,
            )
            if not r.ok:
                print(
                    f"[WARN] Gagal search artis acak (q={seed}, offset={offset}): "
                    f"{r.status_code} - {r.text}"
                )
                continue

            items = r.json().get("artists", {}).get("items", [])
            if not items:
                print(f"[INFO] Hasil search kosong (q={seed}, offset={offset}), coba seed lain...")
                continue

            random.shuffle(items)
            for a in items:
                if not a or a.get("id") in done:
                    continue
                images = a.get("images", [])
                if not images:
                    continue

                if is_suspected_ai_artist(
                    a["id"],
                    a["name"],
                    token,
                    state=state,
                    artist_data=a,
                ):
                    continue

                return {
                    "id": a["id"],
                    "name": a["name"],
                    "genres": a.get("genres", []),
                    "followers": a.get("followers", {}).get("total", 0),
                    "popularity": a.get("popularity", 0),
                    "photo_url": images[0]["url"],
                    "spotify_url": a.get("external_urls", {}).get("spotify", ""),
                }
            print(
                f"[INFO] Semua artis di halaman ini sudah pernah dibedah / tanpa foto / AI "
                f"(percobaan {attempt + 1})."
            )
        except Exception as e:
            print(f"[WARN] Error search artis acak di Spotify: {e}")
    return None


def fetch_spotify_top_10(token: str, state: dict | None = None) -> list[dict]:
    """
    Mengambil kandidat lagu populer dari Spotify API (market US) menggunakan limit=10
    dan beberapa halaman offset, lalu mengurutkannya berdasarkan skor popularity tertinggi
    dengan melewati artis/lagu terindikasi AI.
    """
    collected: dict[str, dict] = {}
    current_year = datetime.now(WIB).year
    headers = {"Authorization": f"Bearer {token}"}

    for query in [f"year:{current_year}", "top", "hits"]:
        for offset in (0, 10):
            try:
                r = requests.get(
                    "https://api.spotify.com/v1/search",
                    headers=headers,
                    params={
                        "q": query,
                        "type": "track",
                        "limit": SPOTIFY_SEARCH_LIMIT,
                        "offset": offset,
                        "market": PRIORITY_MARKET,
                    },
                    timeout=10,
                )
                if not r.ok:
                    print(
                        f"[WARN] Gagal fetch kandidat chart ({query}, offset={offset}): "
                        f"{r.status_code} - {r.text}"
                    )
                    break

                items = r.json().get("tracks", {}).get("items", [])
                if not items:
                    break

                for t in items:
                    tid = t["id"]
                    if tid not in collected:
                        images = t.get("album", {}).get("images", [])
                        collected[tid] = {
                            "id": tid,
                            "title": t["name"],
                            "artist": t["artists"][0]["name"],
                            "artist_id": t["artists"][0]["id"],
                            "album": t["album"]["name"],
                            "album_id": t["album"].get("id", ""),
                            "popularity": t.get("popularity", 0),
                            "cover_url": images[0]["url"] if images else None,
                            "spotify_url": t.get("external_urls", {}).get("spotify", ""),
                        }
            except Exception as e:
                print(
                    f"[WARN] Error fetch kandidat chart Spotify ({query}, offset={offset}): {e}"
                )
                break

    if not collected:
        return []

    sorted_candidates = sorted(
        collected.values(),
        key=lambda x: x["popularity"],
        reverse=True,
    )

    sorted_tracks = []
    for c in sorted_candidates:
        if is_suspected_ai_artist(
            c["artist_id"],
            c["artist"],
            token,
            state=state,
            album_id=c["album_id"],
            title=c["title"],
        ):
            continue
        sorted_tracks.append(
            {
                "id": c["id"],
                "title": c["title"],
                "artist": c["artist"],
                "album": c["album"],
                "popularity": c["popularity"],
                "cover_url": c["cover_url"],
                "spotify_url": c["spotify_url"],
            }
        )
        if len(sorted_tracks) >= 10:
            break

    for idx, t in enumerate(sorted_tracks, start=1):
        t["rank"] = idx

    print(
        f"[OK] Berhasil menyusun Top {len(sorted_tracks)} human dari {len(collected)} lagu Spotify ({PRIORITY_MARKET})."
    )
    return sorted_tracks


# ==========================================
# GROQ API (UNTUK new_release, top_chart & FALLBACK)
# ==========================================
def generate_text_groq(prompt: str) -> str:
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY kosong atau belum di-set.")
    last_err = None
    for model in GROQ_MODELS:
        print(f"[INFO] Memanggil model Groq: {model}...")
        try:
            r = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.7,
                },
                timeout=30,
            )
            if r.ok:
                text = r.json()["choices"][0]["message"]["content"]
                print(f"[OK] Groq ({model}) merespons ({len(text)} karakter).")
                return text.strip()
            last_err = f"Error Groq API {r.status_code} ({model}): {r.text}"
        except Exception as e:
            last_err = f"Error koneksi/parsing Groq ({model}): {e}"
        print(f"[WARN] {last_err}")
    raise RuntimeError(last_err)

# ==========================================
# GOOGLE GEMINI API (UNTUK bedah_lagu & bedah_artis)
# ==========================================
# ==========================================
# GOOGLE GEMINI API (UNTUK bedah_lagu & bedah_artis)
# ==========================================
def generate_text(prompt: str, use_search: bool = False) -> str:
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY kosong atau belum di-set.")
    client = genai.Client(api_key=GEMINI_API_KEY)

    def _call(with_search: bool) -> str:
        config_kwargs = {"temperature": 0.7}
        if with_search:
            config_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]

        last_err = None
        for model_name in GEMINI_MODELS:
            for attempt in range(2):
                try:
                    print(
                        f"[INFO] Memanggil model Gemini: {model_name} "
                        f"(search={with_search}, percobaan {attempt + 1})..."
                    )
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(**config_kwargs),
                    )
                    if resp and resp.text:
                        print(
                            f"[OK] Gemini ({model_name}) merespons ({len(resp.text)} karakter)."
                        )
                        return resp.text.strip()
                except Exception as e:
                    last_err = e
                    err_str = str(e)
                    if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                        if "exceeded your current quota" in err_str.lower():
                            print(f"[WARN] {model_name} kuota habis (429), langsung lanjut...")
                            break
                        if attempt == 0:
                            print(
                                f"[WARN] {model_name} kena 429 (percobaan {attempt + 1}), tunggu 20 detik..."
                            )
                            time.sleep(20)
                        else:
                            print(
                                f"[WARN] {model_name} masih kena 429 (percobaan {attempt + 1})."
                            )
                    else:
                        print(f"[WARN] {model_name} gagal: {err_str}")
                        break
        raise RuntimeError(f"Semua model Gemini gagal/limit habis: {last_err}")

    try:
        return _call(use_search)
    except RuntimeError as e:
        if use_search and ("429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)):
            print(
                "[WARN] Search Grounding kena 429 (kemungkinan Free Tier). "
                "Mencoba ulang Gemini tanpa Google Search..."
            )
            return _call(False)
        raise


# ==========================================
# HELPER: GIMMICK PEMBUKA & BATAS 900 KATA
# ==========================================
def enforce_segment_header_and_limit(text: str, header: str, max_words: int = 900) -> str:
    """Memastikan gimmick pembuka bahasa Inggris ada di awal dan total kata maksimal 900."""
    text = text.strip()
    first_part = text[:45].lower()
    if "song breakdown" not in first_part and "artist spotlight" not in first_part:
        text = f"{header}\n\n{text}"

    words = text.split()
    if len(words) > max_words:
        text = " ".join(words[:max_words]).rstrip(".,;:") + "..."
    return text


# ==========================================
# HELPER PEMECAH TEKS & PUBLISHER MULTI-PLATFORM
# ==========================================
def clean_markdown(text: str) -> str:
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"^#{1,3}\s*", "", text, flags=re.MULTILINE)
    return text.strip()


def split_into_chunks(text: str, max_len: int = 290) -> list[str]:
    """Memecah teks panjang menjadi beberapa post tanpa memotong kata."""
    text = clean_markdown(text)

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
            print("[WARN] Ukuran gambar > 950KB, skip embed gambar.")
            return None
        return r.content
    except Exception as e:
        print(f"[WARN] Gagal mengunduh gambar: {e}")
        return None


def post_thread_to_bluesky(
    text: str,
    image_url: str | None = None,
    image_alt: str = "Music artwork",
) -> None:
    if not BSKY_HANDLE or not BSKY_PASSWORD:
        print("[WARN] BSKY_HANDLE atau BSKY_PASSWORD kosong. Skip Bluesky.")
        return
    print(f"[INFO] Login ke Bluesky sebagai {BSKY_HANDLE}...")
    client = Client()
    client.login(BSKY_HANDLE, BSKY_PASSWORD)
    print("[OK] Login Bluesky berhasil.")

    chunks = split_into_chunks(text, max_len=290)
    if not chunks:
        raise ValueError("Teks postingan kosong.")

    embed = None
    img_bytes = download_image_bytes(image_url)
    if img_bytes:
        upload = client.upload_blob(img_bytes)
        embed = models.AppBskyEmbedImages.Main(
            images=[
                models.AppBskyEmbedImages.Image(
                    alt=image_alt[:300],
                    image=upload.blob,
                )
            ]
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
        print(f"[OK] [Bluesky] Berhasil posting bagian {idx + 1}/{len(chunks)}")
        time.sleep(0.5)


def post_to_facebook(text: str, image_url: str | None = None) -> None:
    """Posting ke Facebook Page (1 post utuh karena FB mendukung caption panjang)."""
    if not FB_PAGE_ID or not FB_ACCESS_TOKEN:
        print("[WARN] FB_PAGE_ID atau FB_ACCESS_TOKEN belum di-set. Skip Facebook Page.")
        return

    message = clean_markdown(text)
    if not message:
        return

    try:
        if image_url:
            url = f"https://graph.facebook.com/v27.0/{FB_PAGE_ID}/photos"
            payload = {
                "url": image_url,
                "caption": message,
                "access_token": FB_ACCESS_TOKEN,
            }
        else:
            url = f"https://graph.facebook.com/v27.0/{FB_PAGE_ID}/feed"
            payload = {
                "message": message,
                "access_token": FB_ACCESS_TOKEN,
            }

        res = requests.post(url, data=payload, timeout=30)
        data = res.json()
        if res.ok and "id" in data:
            print(f"[OK] [Facebook] Berhasil posting! ID: {data['id']}")
        else:
            print(f"[WARN] [Facebook] Gagal posting: {data}")
    except Exception as e:
        print(f"[WARN] [Facebook] Error saat posting: {e}")


def post_to_threads(text: str, image_url: str | None = None) -> None:
    """Posting ke Threads (otomatis dibuat thread jika teks > 485 karakter)."""
    if not THREADS_USER_ID or not THREADS_ACCESS_TOKEN:
        print("[WARN] THREADS_USER_ID atau THREADS_ACCESS_TOKEN belum di-set. Skip Threads.")
        return

    chunks = split_into_chunks(text, max_len=485)
    if not chunks:
        return

    base_url = f"https://graph.threads.net/v1.0/{THREADS_USER_ID}"
    previous_id = None

    for idx, chunk in enumerate(chunks):
        try:
            container_payload = {
                "text": chunk,
                "access_token": THREADS_ACCESS_TOKEN,
            }
            if idx == 0 and image_url:
                container_payload["media_type"] = "IMAGE"
                container_payload["image_url"] = image_url
            else:
                container_payload["media_type"] = "TEXT"

            if previous_id:
                container_payload["reply_to_id"] = previous_id

            res_create = requests.post(
                f"{base_url}/threads", data=container_payload, timeout=30
            )
            data_create = res_create.json()
            if "id" not in data_create:
                print(
                    f"[WARN] [Threads] Gagal buat container bagian {idx + 1}: {data_create}"
                )
                break

            creation_id = data_create["id"]
            # Beri jeda agar server Meta selesai memproses container/gambar
            time.sleep(5)

            res_pub = requests.post(
                f"{base_url}/threads_publish",
                data={
                    "creation_id": creation_id,
                    "access_token": THREADS_ACCESS_TOKEN,
                },
                timeout=30,
            )
            data_pub = res_pub.json()
            if "id" in data_pub:
                previous_id = data_pub["id"]
                print(
                    f"[OK] [Threads] Berhasil posting bagian {idx + 1}/{len(chunks)}! ID: {previous_id}"
                )
            else:
                print(
                    f"[WARN] [Threads] Gagal publish bagian {idx + 1}: {data_pub}"
                )
                break

            if idx < len(chunks) - 1:
                time.sleep(3)
        except Exception as e:
            print(f"[WARN] [Threads] Error saat posting bagian {idx + 1}: {e}")
            break


def publish_to_all_platforms(
    text: str,
    image_url: str | None = None,
    image_alt: str = "Music artwork",
) -> None:
    """Satu pintu untuk posting ke Bluesky, Facebook Page, dan Threads."""
    # 1. Bluesky
    try:
        post_thread_to_bluesky(text, image_url, image_alt)
    except Exception as e:
        print(f"[WARN] [Bluesky] Error: {e}")

    # 2. Facebook Page
    post_to_facebook(text, image_url)

    # 3. Threads
    post_to_threads(text, image_url)


# ==========================================
# 4 MODE UTAMA BOT (OUTPUT: ENGLISH)
# ==========================================
def run_new_release(state: dict, token: str) -> None:
    """1. Rilisan lagu terbaru hari ini (Groq API, prioritas US, maks 3/hari)."""
    today_str = datetime.now(WIB).strftime("%Y-%m-%d")
    if state.get("daily_release_date") != today_str:
        state["daily_release_date"] = today_str
        state["daily_release_count"] = 0

    remaining = MAX_NEW_RELEASES_PER_DAY - state.get("daily_release_count", 0)
    if remaining <= 0:
        print(
            f"[SKIP] Batas maksimal {MAX_NEW_RELEASES_PER_DAY} rilisan hari ini "
            f"({today_str}) sudah tercapai."
        )
        return

    per_run_limit = min(remaining, MAX_RELEASES_PER_RUN)
    releases = find_today_releases(
        state,
        token,
        limit_needed=per_run_limit,
        country=PRIORITY_MARKET,
    )
    if not releases:
        print("[SKIP] Tidak ada rilisan baru hari ini.")
        save_state(state)
        return

    for rel in releases:
        prompt = f"""
You are a friendly music curator on social media.
Write a clean, easy-to-read post in simple English about this brand-new release from Spotify:
- Artist: {rel['artist']}
- Title: {rel['title']}
- Type: {rel['album_type']} ({rel['total_tracks']} track(s))
- Release Date: {rel['release_date']}
- Spotify Link: {rel['spotify_url']}

Rules:
- Start the very first line with: 🆕 NEW RELEASE: {rel['title']} — {rel['artist']}
- Always include the artist name, song/album title, release type, and release date clearly.
- Write in simple, natural, easy-to-understand English.
- Do NOT invent background stories, producers, or facts not listed above.
- Use a few fitting music emojis.
- Do NOT use markdown formatting (** or #).
- End with the exact Spotify link above.
""".strip()

        text = generate_text_groq(prompt)
        publish_to_all_platforms(
            text,
            rel["cover_url"],
            f"Cover art for {rel['title']} by {rel['artist']}",
        )
        state["posted_releases"].append(rel["id"])
        state["daily_release_count"] += 1
        save_state(state)
        time.sleep(5)


def run_bedah_lagu(state: dict, token: str) -> None:
    """2. Bedah lagu acak dari Spotify (output English, maks 900 kata, pakai cover)."""
    target = fetch_random_spotify_track(state, token)
    if not target:
        print("[ERROR] Gagal memilih lagu acak dari Spotify.")
        save_state(state)
        return

    prompt = f"""
You are a music writer creating a short, easy-to-read Song Breakdown.
Song selected from Spotify:
- Artist: {target['artist']}
- Title: {target['title']}
- Album: {target['album']}
- Release Date: {target['release_date']}
- Spotify Link: {target['spotify_url']}

Rules:
- Start the very first line EXACTLY with: 🎧 SONG BREAKDOWN: {target['title']} — {target['artist']}
- Write in simple, natural, easy-to-understand English (avoid complex words or jargon).
- Maximum 850 words. Keep it short, clear, and straight to the point.
- Cover briefly: the story/meaning behind the song, verified songwriting/production credits, and the vibe of the music.
- Do NOT make up facts; only include verified information.
- Do NOT use markdown formatting (** or #).
- End with the exact Spotify link above.
""".strip()

    try:
        text = generate_text(prompt, use_search=True)
    except Exception as e:
        print(f"[WARN] Gemini gagal ({e}), beralih ke Groq...")
        text = generate_text_groq(prompt)

    text = enforce_segment_header_and_limit(
        text,
        f"🎧 SONG BREAKDOWN: {target['title']} — {target['artist']}",
        max_words=900,
    )
    publish_to_all_platforms(
        text,
        target["cover_url"],
        f"Cover art for {target['title']} by {target['artist']}",
    )

    state["bedah_lagu_done"].append(target["id"])
    save_state(state)


def run_bedah_artis(state: dict, token: str) -> None:
    """3. Bedah penyanyi acak dari Spotify (output English, maks 900 kata, pakai foto)."""
    artist = fetch_random_spotify_artist(state, token)
    if not artist:
        print("[ERROR] Gagal memilih penyanyi acak dari Spotify.")
        save_state(state)
        return

    genres_str = ", ".join(artist["genres"]) if artist["genres"] else "Not listed"
    prompt = f"""
You are a music writer creating a short, easy-to-read Artist Spotlight.
Artist selected from Spotify:
- Name: {artist['name']}
- Genres on Spotify: {genres_str}
- Spotify Followers: {artist['followers']:,}
- Spotify Link: {artist['spotify_url']}

Rules:
- Start the very first line EXACTLY with: 🎤 ARTIST SPOTLIGHT: {artist['name']}
- Write in simple, natural, easy-to-understand English (avoid complex words or jargon).
- Maximum 850 words. Keep it short, clear, and straight to the point.
- Cover briefly: short bio (hometown/full name if known), career breakthrough, signature style/achievements, and publicly known background.
- Do NOT make up biographical or personal facts.
- Do NOT use markdown formatting (** or #).
- End with the exact Spotify link above.
""".strip()

    try:
        text = generate_text(prompt, use_search=True)
    except Exception as e:
        print(f"[WARN] Gemini gagal ({e}), beralih ke Groq...")
        text = generate_text_groq(prompt)

    text = enforce_segment_header_and_limit(
        text,
        f"🎤 ARTIST SPOTLIGHT: {artist['name']}",
        max_words=900,
    )
    publish_to_all_platforms(text, artist["photo_url"], f"Photo of {artist['name']}")

    state["bedah_artis_done"].append(artist["id"])
    save_state(state)


def run_top_chart(state: dict, token: str) -> None:
    """4. Tangga lagu 1-10 dari Spotify API (output English, Minggu jam 21.00 WIB)."""
    chart = fetch_spotify_top_10(token, state=state)
    if not chart:
        print("[ERROR] Gagal mengambil data tangga lagu dari Spotify API.")
        save_state(state)
        return

    today_str = datetime.now(WIB).strftime("%B %d, %Y")
    chart_lines = "\n".join(
        [
            f"{c['rank']}. {c['title']} - {c['artist']} (Spotify Popularity Score: {c['popularity']}/100)"
            for c in chart
        ]
    )

    prompt = f"""
You are a friendly music curator presenting the Weekly Top 10 Music Chart for {today_str}, based on Spotify popularity data:
{chart_lines}

Rules:
- Start the very first line with: 🔥 WEEKLY TOP 10 CHART ({today_str})
- Write in simple, natural, easy-to-understand English.
- Clearly list all songs from #1 to #10 with their artist names and brief, fun commentary.
- Highlight the #1 song in detail (including its Spotify link: {chart[0]['spotify_url']}).
- Mention briefly that rankings reflect Spotify popularity metrics over the past week.
- Do NOT use markdown formatting (** or #).
""".strip()

    text = generate_text_groq(prompt)
    top_cover = chart[0].get("cover_url")
    publish_to_all_platforms(
        text,
        top_cover,
        f"Cover art for #1 song: {chart[0]['title']} by {chart[0]['artist']}",
    )

    state["last_chart_date"] = datetime.now(WIB).strftime("%Y-%m-%d")
    state["weekly_chart"] = chart
    save_state(state)


def main():
    parser = argparse.ArgumentParser(
        description="Music Bot (Bluesky + Facebook Page + Threads)"
    )
    parser.add_argument(
        "mode",
        choices=["new_release", "bedah_lagu", "bedah_artis", "top_chart"],
        help="Pilih mode bot yang ingin dijalankan",
    )
    args = parser.parse_args()

    print(f"[START] bot.py dimulai dalam mode: {args.mode}")
    state = load_state()
    token = get_spotify_token()

    if args.mode == "new_release":
        run_new_release(state, token)
    elif args.mode == "bedah_lagu":
        run_bedah_lagu(state, token)
    elif args.mode == "bedah_artis":
        run_bedah_artis(state, token)
    elif args.mode == "top_chart":
        run_top_chart(state, token)
    print(f"[DONE] bot.py selesai menjalankan mode: {args.mode}")


if __name__ == "__main__":
    main()
