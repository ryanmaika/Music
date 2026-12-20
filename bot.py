import argparse
import base64
import json
import os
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
SPOTIFY_CLIENT_ID = os.environ.get("SPOTIFY_CLIENT_ID", "")
SPOTIFY_CLIENT_SECRET = os.environ.get("SPOTIFY_CLIENT_SECRET", "")

# Rantai model Gemini fallback (cepat & stabil)
GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]

# Daftar artis pantauan untuk cek rilis baru tiap 1 jam
# Kamu bebas menambah/mengurangi nama artis di sini
WATCHLIST_ARTISTS = [
    "Bruno Mars", "The Weeknd", "SZA", "Sabrina Carpenter", "Billie Eilish",
    "Kendrick Lamar", "Drake", "Taylor Swift", "Tyla", "Daniel Caesar",
    "Hindia", "Bernadya", "Nadin Amizah", "Tulus", "Mahalini",
    "Juicy Luicy", "Rizky Febian", "Sal Priadi", "Pamungkas", "Kunto Aji",
    "Ryan Maika", "Reza Artamevia", "Raisa", "Afgan", "Christina Aguilera", 
    "Britney Spears", "Ariana Grande", "Mariah carey", 
]


# ==========================================
# MANAJEMEN STATE (ANTI-DUPLIKAT)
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
    # Batasi histori rilis agar file JSON tidak membengkak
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
            timeout=15,
        )
        r.raise_for_status()
        return r.json().get("access_token")
    except Exception as e:
        print(f"[WARN] Gagal ambil token Spotify: {e}")
        return None


def search_spotify_track(query: str, token: str | None) -> dict | None:
    if not token:
        return None
    try:
        r = requests.get(
            "https://api.spotify.com/v1/search",
            headers={"Authorization": f"Bearer {token}"},
            params={"q": query, "type": "track", "limit": 1},
            timeout=15,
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
        print(f"[WARN] Spotify search track gagal: {e}")
        return None


def get_spotify_artist_image(artist_name: str, token: str | None) -> tuple[str | None, str]:
    if not token:
        return None, ""
    try:
        r = requests.get(
            "https://api.spotify.com/v1/search",
            headers={"Authorization": f"Bearer {token}"},
            params={"q": artist_name, "type": "artist", "limit": 1},
            timeout=15,
        )
        r.raise_for_status()
        items = r.json().get("artists", {}).get("items", [])
        if not items:
            return None, ""
        a = items[0]
        images = a.get("images", [])
        return (images[0]["url"] if images else None), a.get("external_urls", {}).get("spotify", "")
    except Exception as e:
        print(f"[WARN] Spotify search artist gagal: {e}")
        return None, ""


def fetch_itunes_top_songs(country: str = "id", limit: int = 10) -> list[dict]:
    """Mengambil 10 tangga lagu harian secara gratis tanpa API key."""
    url = f"https://itunes.apple.com/{country}/rss/topsongs/limit={limit}/json"
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        entries = r.json().get("feed", {}).get("entry", [])
        results = []
        for idx, e in enumerate(entries, start=1):
            title = e.get("im:name", {}).get("label", "")
            artist = e.get("im:artist", {}).get("label", "")
            images = e.get("im:image", [])
            # Ambil resolusi gambar terbesar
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
        print(f"[ERROR] Gagal ambil iTunes Top Songs ({country}): {e}")
        return []


def find_latest_release(state: dict, token: str | None) -> dict | None:
    """Mencari rilis terbaru dari daftar artis pantauan yang belum pernah diposting."""
    today = datetime.now(WIB).date()
    posted = set(state.get("posted_releases", []))

    for artist in WATCHLIST_ARTISTS:
        # Gunakan iTunes Search (gratis, cepat, akurat untuk tanggal rilis)
        try:
            r = requests.get(
                "https://itunes.apple.com/search",
                params={"term": artist, "entity": "song", "limit": 5, "country": "id"},
                timeout=12,
            )
            r.raise_for_status()
            results = r.json().get("results", [])
        except Exception:
            continue

        # Urutkan dari tanggal rilis paling baru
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

            # Ambil lagu yang rilis dalam 7 hari terakhir (agar selalu ada stok rilis baru)
            if (today - rel_date).days <= 7:
                title = item.get("trackName", "")
                art = item.get("artistName", artist)
                sp_info = search_spotify_track(f"{title} {art}", token)
                cover_url = (sp_info["cover_url"] if sp_info and sp_info.get("cover_url")
                             else item.get("artworkUrl100", "").replace("100x100", "600x600"))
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
                print(f"[WARN] {model_name} (attempt {attempt+1}) gagal: {e}")
                time.sleep(2)
    raise RuntimeError(f"Semua model Gemini gagal: {last_err}")


# ==========================================
# BLUESKY THREAD SPLITTER & PUBLISHER
# ==========================================
def split_into_chunks(text: str, max_len: int = 285) -> list[str]:
    """Memecah teks panjang menjadi beberapa post Bluesky tanpa memotong kata."""
    # Bersihkan markdown bold/header yang tidak dirender Bluesky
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
            # Jika 1 paragraf lebih panjang dari max_len, pecah per kalimat/kata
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
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        # Bluesky maksimal ~1MB per gambar
        if len(r.content) > 950_000:
            print("[WARN] Ukuran gambar > 950KB, skip embed gambar.")
            return None
        return r.content
    except Exception as e:
        print(f"[WARN] Gagal download gambar: {e}")
        return None


def post_thread_to_bluesky(text: str, image_url: str | None = None, image_alt: str = "Music artwork") -> None:
    client = Client()
    client.login(BSKY_HANDLE, BSKY_PASSWORD)

    chunks = split_into_chunks(text, max_len=285)
    if not chunks:
        raise ValueError("Teks postingan kosong.")

    # Upload gambar hanya di postingan pertama (root)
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
        time.sleep(2)


# ==========================================
# 4 TUGAS UTAMA BOT
# ==========================================
def run_new_release(state: dict, token: str | None) -> None:
    rel = find_latest_release(state, token)
    if not rel:
        print("[INFO] Tidak ada rilis baru yang belum diposting.")
        return

    link = rel["spotify_url"] or rel["apple_url"]
    prompt = f"""
Kamu adalah kurator musik media sosial berbahasa Indonesia yang santai dan informatif.
Tulis postingan singkat tentang **rilis lagu baru** berikut:
- Judul: {rel['title']}
- Artis: {rel['artist']}
- Album/Single: {rel['album']}
- Genre: {rel['genre']}
- Tanggal rilis: {rel['release_date']}
- Link dengar: {link}

Aturan WAJIB:
- Maksimal 280 kata (ringkas, padat, enak dibaca di Bluesky).
- Sertakan emoji musik secukupnya.
- Akhiri dengan ajakan mendengarkan dan cantumkan link di atas persis apa adanya.
- Jangan pakai format markdown (** atau #).
""".strip()

    text = generate_text(prompt, use_search=False)
    post_thread_to_bluesky(text, rel["cover_url"], f"Cover lagu {rel['title']} oleh {rel['artist']}")
    state["posted_releases"].append(rel["id"])
    save_state(state)


def run_top_chart(state: dict, token: str | None) -> None:
    chart = fetch_itunes_top_songs(country="id", limit=10)
    if not chart:
        print("[ERROR] Gagal mengambil data tangga lagu hari ini.")
        return

    today_str = datetime.now(WIB).strftime("%d %B %Y")
    chart_lines = "\n".join([f"{c['rank']}. {c['title']} - {c['artist']}" for c in chart])

    prompt = f"""
Kamu adalah kurator musik berbahasa Indonesia.
Tulis postingan **10 Tangga Lagu Hari Ini ({today_str})** berdasarkan data resmi berikut:
{chart_lines}

Aturan WAJIB:
- Maksimal 850 kata.
- Tampilkan seluruh urutan 1 sampai 10 dengan jelas dan beri komentar singkat menarik untuk beberapa lagu teratas.
- Ajak pembaca menebak lagu mana yang bertahan besok.
- Tanpa format markdown (** atau #).
""".strip()

    text = generate_text(prompt, use_search=False)
    top_cover = chart[0].get("cover_url")
    post_thread_to_bluesky(text, top_cover, f"Cover juara 1 hari ini: {chart[0]['title']}")

    state["last_chart_date"] = datetime.now(WIB).strftime("%Y-%m-%d")
    state["daily_chart"] = chart
    save_state(state)


def run_bedah_lagu(state: dict, token: str | None) -> None:
    chart = state.get("daily_chart", [])
    if not chart:
        print("[INFO] Belum ada data Top 10 di state.json, mengambil data cadangan...")
        chart = fetch_itunes_top_songs(country="id", limit=10)
        state["daily_chart"] = chart

    done = set(state.get("bedah_lagu_done", []))
    target = next((c for c in chart if c["id"] not in done), None)
    if not target:
        print("[INFO] Semua lagu di Top 10 sudah pernah dibedah. Mereset histori.")
        state["bedah_lagu_done"] = []
        target = chart[0]

    sp_info = search_spotify_track(f"{target['title']} {target['artist']}", token)
    cover_url = (sp_info["cover_url"] if sp_info and sp_info.get("cover_url") else target.get("cover_url"))
    link = (sp_info["spotify_url"] if sp_info and sp_info.get("spotify_url") else target.get("apple_url", ""))

    prompt = f"""
Kamu adalah jurnalis musik Indonesia. Lakukan **Bedah Lagu** yang akurat dan berbasis fakta valid dari situs musik/credits resmi untuk lagu berikut:
- Judul: {target['title']}
- Artis: {target['artist']}

Sertakan informasi yang kamu verifikasi lewat Google Search:
1. Nama pencipta / penulis lagu & produser (jika tersedia secara publik)
2. Genre dan nuansa musiknya
3. Tahun rilis / nama album & makna atau cerita di balik lagu
4. Link dengar di akhir: {link}

Aturan WAJIB:
- Maksimal 850 kata.
- Jangan mengarang fakta; kalau info spesifik (seperti produser) tidak ditemukan, cukup tulis fakta yang valid saja.
- Tanpa format markdown (** atau #).
""".strip()

    text = generate_text(prompt, use_search=True)
    post_thread_to_bluesky(text, cover_url, f"Cover lagu {target['title']} oleh {target['artist']}")

    state["bedah_lagu_done"].append(target["id"])
    save_state(state)


def run_bedah_artis(state: dict, token: str | None) -> None:
    chart = state.get("daily_chart", [])
    if not chart:
        print("[INFO] Belum ada data Top 10 di state.json, mengambil data cadangan...")
        chart = fetch_itunes_top_songs(country="id", limit=10)
        state["daily_chart"] = chart

    done = set(state.get("bedah_artis_done", []))
    target = next((c for c in chart if c["artist"].lower().strip() not in done), None)
    if not target:
        print("[INFO] Semua artis di Top 10 sudah pernah dibedah. Mereset histori.")
        state["bedah_artis_done"] = []
        target = chart[0]

    artist_name = target["artist"]
    photo_url, spotify_url = get_spotify_artist_image(artist_name, token)
    if not photo_url:
        photo_url = target.get("cover_url")

    prompt = f"""
Kamu adalah jurnalis musik Indonesia. Tulis artikel **Bedah Penyanyi / Artis** yang akurat dan terverifikasi dari artikel musik online untuk:
- Nama panggung: {artist_name}

Sertakan fakta valid hasil pencarian Google Search:
1. Nama asli & asal kota/negara
2. Latar belakang & awal perjalanan karier
3. Pencapaian penting / ciri khas musikal
4. Lagu yang sedang masuk chart: {target['title']}
5. Link Spotify (jika ada): {spotify_url}

Aturan WAJIB:
- Maksimal 850 kata.
- Jangan mengarang fakta biografi.
- Tanpa format markdown (** atau #).
""".strip()

    text = generate_text(prompt, use_search=True)
    post_thread_to_bluesky(text, photo_url, f"Foto {artist_name}")

    state["bedah_artis_done"].append(artist_name.lower().strip())
    save_state(state)


def main():
    parser = argparse.ArgumentParser(description="Music Bluesky Bot")
    parser.add_argument(
        "mode",
        choices=["new_release", "top_chart", "bedah_lagu", "bedah_artis"],
        help="Pilih jenis postingan yang akan dijalankan",
    )
    args = parser.parse_args()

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


if __name__ == "__main__":
    main()
