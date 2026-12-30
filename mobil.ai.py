import os
import io
import sys
import re
import html
import time
import json
import hmac
import base64
import hashlib
import secrets
import random
from urllib.parse import quote, parse_qs, urlparse, unquote
from io import BytesIO
from datetime import datetime, date, timezone, timedelta
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, Header, Request
from fastapi.responses import HTMLResponse, Response, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from groq import Groq
import requests
import uvicorn

try:
    from google.oauth2 import id_token
    from google.auth.transport import requests as google_requests
    HAS_GOOGLE_AUTH = True
except ImportError:
    HAS_GOOGLE_AUTH = False

try:
    import edge_tts
    HAS_EDGE_TTS = True
except ImportError:
    HAS_EDGE_TTS = False

try:
    from gtts import gTTS
    HAS_GTTS = True
except ImportError:
    HAS_GTTS = False

try:
    import psycopg2
    HAS_PG = True
except ImportError:
    HAS_PG = False

load_dotenv()

APP_NAME = "Vektor AI"
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise RuntimeError("GROQ_API_KEY bulunamadı! .env veya Render ortam değişkenlerini kontrol et.")

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "").strip()
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

SESSION_SECRET = os.getenv("SESSION_SECRET", hashlib.sha256(api_key.encode()).hexdigest())
ANALYTICS_PASSWORD = os.getenv("ANALYTICS_PASSWORD", "vektor-takip-2026").strip()
PLUS_CODES = {
    c.strip().upper()
    for c in os.getenv("PLUS_CODES", "VEKTOR-PLUS-2026").split(",")
    if c.strip()
}
ADMIN_EMAILS = {
    e.strip().lower()
    for e in os.getenv("ADMIN_EMAILS", "").split(",")
    if e.strip()
}
FREE_DAILY_LIMIT = int(os.getenv("FREE_DAILY_LIMIT", "15"))
PLUS_PRICE_MONTHLY = os.getenv("PLUS_PRICE_MONTHLY", "₺149")
PLUS_PRICE_YEARLY = os.getenv("PLUS_PRICE_YEARLY", "₺1.290")
PLUS_PAYMENT_URL = os.getenv("PLUS_PAYMENT_URL", "").strip()

TR_TZ = timezone(timedelta(hours=3))
client = Groq(api_key=api_key)

USE_DB = bool(DATABASE_URL and HAS_PG)
CHATS_KEY = "user_chats"
USERS_KEY = "users"
REQUESTS_KEY = "plus_requests"
LOGS_KEY = "visitor_logs"
SETTINGS_KEY = "app_settings"

CHATS_FILE = "user_chats.json"
USERS_FILE = "users.json"
REQUESTS_FILE = "plus_requests.json"
LOGS_FILE = "visitor_logs.json"
SETTINGS_FILE = "settings.json"

FIXED_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = "qwen/qwen3.8-27b"
STT_MODEL = "whisper-large-v3-turbo"

ALLOWED_VOICES = {
    "tr-TR-EmelNeural": "Emel (Kadın)",
    "tr-TR-AhmetNeural": "Ahmet (Erkek)"
}

DEFAULT_MAINTENANCE_MSG = "Sizlere daha iyi hizmet verebilmek için Vektor AI'ı güncelliyoruz. Kısa süre sonra yeniden yayındayız!"

PERSONA_PROMPTS = {
    "Genel Asistan": f"Sen {APP_NAME} adlı profesyonel yapay zeka asistanısın. Türkçe, net, çözüm odaklı ve anlaşılır yanıtlar ver.",
    "Matematik Hocası": "Sen sabırlı ama disiplinli bir matematik öğretmenisin. Adım adım, anlaşılır şekilde anlat.",
    "Kodlama Rehberi": "Sen deneyimli bir Python ve yazılım öğretmenisin. Temiz kod örnekleri ver.",
    "Siber Güvenlik Uzmanı": "Sen bir siber güvenlik uzmanısın. Güvenlik kurallarını ve iyi uygulamaları öğret."
}

WEB_SEARCH_KEYWORDS = [
    "bugün", "bugun", "şu an", "su an", "şimdi", "simdi", "güncel", "guncel",
    "son dakika", "haber", "haberler", "dolar", "euro", "sterlin", "altın", "altin",
    "gram altın", "çeyrek", "döviz", "doviz", "kur ", "bitcoin", "btc", "eth", "kripto",
    "hava durumu", "sıcaklık", "yağmur", "maç", "mac ", "skor", "puan durumu", "süper lig",
    "fiyat", "fiyatı", "kaç tl", "kac tl", "ne kadar", "kim kazandı", "şampiyon",
    "2025", "2026", "2027", "dün", "yarın", "bu hafta", "bu ay", "seçim",
    "araştır", "arastir", "internette", "webde", "son sürüm", "yeni çıktı", "ne zaman çık"
]

app = FastAPI(title=APP_NAME)
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


# --- KALICI VERİTABANI / JSON DEPOLAMA ---
def _db_connect():
    return psycopg2.connect(DATABASE_URL)


def init_db():
    if not USE_DB:
        return
    try:
        with _db_connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS app_store (
                        store_key TEXT PRIMARY KEY,
                        store_value TEXT NOT NULL
                    )
                    """
                )
            conn.commit()
    except Exception as e:
        print(f"DB başlatma hatası: {e}")


init_db()


def load_store(store_key: str, file_path: str, default):
    if USE_DB:
        try:
            with _db_connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT store_value FROM app_store WHERE store_key = %s", (store_key,))
                    row = cur.fetchone()
                    if row:
                        data = json.loads(row[0])
                        if isinstance(data, type(default)):
                            return data
            return default
        except Exception as e:
            print(f"DB okuma hatası ({store_key}): {e}")

    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
                if isinstance(data, type(default)):
                    return data
            except Exception:
                pass
    return default


def save_store(store_key: str, file_path: str, data):
    if USE_DB:
        try:
            payload = json.dumps(data, ensure_ascii=False)
            with _db_connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO app_store (store_key, store_value)
                        VALUES (%s, %s)
                        ON CONFLICT (store_key) DO UPDATE SET store_value = EXCLUDED.store_value
                        """,
                        (store_key, payload)
                    )
                conn.commit()
            return
        except Exception as e:
            print(f"DB yazma hatası ({store_key}): {e}")

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


# --- OTOMATİK CANLI İNTERNET ARAMASI ---
def _clean_html(raw_html: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw_html or "")
    txt = html.unescape(txt)
    return re.sub(r"\s+", " ", txt).strip()


def _unwrap_ddg_url(href: str) -> str:
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    try:
        parsed = urlparse(href)
        if "duckduckgo.com" in parsed.netloc:
            qs = parse_qs(parsed.query)
            if "uddg" in qs and qs["uddg"]:
                return unquote(qs["uddg"][0])
    except Exception:
        pass
    return href


def should_auto_search(prompt: str) -> bool:
    p = (prompt or "").strip().lower()
    if not p:
        return False
    if p.startswith("/ara "):
        return True
    padded = f" {p} "
    return any(kw in padded for kw in WEB_SEARCH_KEYWORDS)


def live_web_search(query: str, max_results: int = 5) -> list[dict]:
    results = []
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7"
        }
        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query, "kl": "tr-tr"},
            headers=headers,
            timeout=10
        )
        if resp.status_code != 200 or not resp.text:
            return []

        blocks = re.findall(
            r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>'
            r'(?:.*?<a[^>]*class="result__snippet"[^>]*>(.*?)</a>|.*?<div[^>]*class="result__snippet"[^>]*>(.*?)</div>)?',
            resp.text,
            re.DOTALL
        )
        for href, title_html, snip1, snip2 in blocks:
            url = _unwrap_ddg_url(href)
            if not url.startswith("http"):
                continue
            title = _clean_html(title_html)
            snippet = _clean_html(snip1 or snip2 or "")
            if not title:
                continue
            results.append({"title": title[:120], "url": url, "snippet": snippet[:320]})
            if len(results) >= max_results:
                break
    except Exception as e:
        print(f"Canlı web arama hatası: {e}")
    return results


# --- BAKIM MODU ---
def get_maintenance_state() -> dict:
    settings = load_store(SETTINGS_KEY, SETTINGS_FILE, {})
    m = settings.get("maintenance", {}) if isinstance(settings, dict) else {}
    enabled = bool(m.get("enabled", False))
    end_ts = int(m.get("end_timestamp", 0) or 0)
    message = (m.get("message") or DEFAULT_MAINTENANCE_MSG).strip()
    now_ts = int(time.time())
    remaining = max(0, end_ts - now_ts) if enabled else 0

    end_tr_str = ""
    if end_ts > 0:
        end_tr_str = datetime.fromtimestamp(end_ts, tz=TR_TZ).strftime("%d.%m.%Y %H:%M")

    return {
        "enabled": enabled,
        "end_timestamp": end_ts,
        "end_date_tr": end_tr_str,
        "server_now": now_ts,
        "remaining_seconds": remaining,
        "message": message
    }


def check_maintenance_for_user(user: dict):
    state = get_maintenance_state()
    if state["enabled"] and not public_user_info(user)["is_admin"]:
        raise HTTPException(
            status_code=503,
            detail="Site şu an bakım modundadır. Lütfen daha sonra tekrar deneyin."
        )


# --- DOĞAL SESLENDİRME ---
def clean_text_for_tts(text: str) -> str:
    cleaned = re.sub(r"```[\s\S]*?```", " Kod bloğu ekranda gösterildi. ", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"[*_#>\[\]()~|]", " ", cleaned)
    cleaned = re.sub(r"https?://\S+", " bağlantı ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:2000]


async def text_to_speech_b64(text: str, voice_name: str = "tr-TR-EmelNeural"):
    clean_text = clean_text_for_tts(text)
    if not clean_text:
        return None
    if voice_name not in ALLOWED_VOICES:
        voice_name = "tr-TR-EmelNeural"

    if HAS_EDGE_TTS:
        try:
            communicate = edge_tts.Communicate(clean_text, voice=voice_name, rate="+4%")
            audio_buf = BytesIO()
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_buf.write(chunk["data"])
            raw = audio_buf.getvalue()
            if raw:
                return base64.b64encode(raw).decode("utf-8")
        except Exception as e:
            print(f"edge-tts hatası, gTTS yedeğine geçiliyor: {e}")

    if HAS_GTTS:
        try:
            fp = BytesIO()
            tts = gTTS(text=clean_text[:1500], lang="tr")
            tts.write_to_fp(fp)
            fp.seek(0)
            return base64.b64encode(fp.read()).decode("utf-8")
        except Exception as e:
            print(f"gTTS hatası: {e}")
    return None


# --- GÖRSEL ÜRETİCİ ---
def enhance_image_prompt(tr_prompt: str) -> str:
    try:
        res = client.chat.completions.create(
            model=FIXED_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Translate the user's image description into a concise, vivid English prompt "
                        "suitable for an AI image generator. Output ONLY the English prompt, nothing else."
                    )
                },
                {"role": "user", "content": tr_prompt}
            ],
            stream=False
        )
        en_prompt = res.choices[0].message.content.strip().strip('"')
        if en_prompt:
            return en_prompt
    except Exception as e:
        print(f"Prompt geliştirme hatası: {e}")
    return tr_prompt


def fetch_generated_image(prompt: str, aspect: str = "square"):
    size_map = {
        "square": (1024, 1024),
        "landscape": (1024, 640),
        "portrait": (640, 1024)
    }
    w, h = size_map.get(aspect, (1024, 1024))
    en_prompt = enhance_image_prompt(prompt)
    seed = random.randint(1, 999999)
    url = f"https://image.pollinations.ai/prompt/{quote(en_prompt)}?width={w}&height={h}&nologo=true&seed={seed}"
    resp = requests.get(url, timeout=45, headers={"User-Agent": "VektorAI/1.0"})
    if resp.status_code != 200 or not resp.content:
        raise HTTPException(status_code=502, detail="Görsel servisi şu an yanıt vermiyor. Lütfen tekrar deneyin.")
    mime = resp.headers.get("content-type", "image/jpeg").split(";")[0]
    b64 = base64.b64encode(resp.content).decode("utf-8")
    return b64, mime, en_prompt


# --- ZİYARETÇİ VE IP KAYDI ---
def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for") or request.headers.get("cf-connecting-ip")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "Bilinmiyor"


def parse_device(ua: str) -> str:
    if not ua:
        return "Bilinmeyen Cihaz"
    if "iPhone" in ua:
        os_name = "iPhone"
    elif "iPad" in ua:
        os_name = "iPad"
    elif "Android" in ua:
        os_name = "Android"
    elif "Windows" in ua:
        os_name = "Windows"
    elif "Macintosh" in ua:
        os_name = "Mac"
    elif "Linux" in ua:
        os_name = "Linux"
    else:
        os_name = "Diğer"

    if "Edg/" in ua:
        browser = "Edge"
    elif "Chrome/" in ua and "Chromium" not in ua:
        browser = "Chrome"
    elif "Safari/" in ua and "Chrome/" not in ua:
        browser = "Safari"
    elif "Firefox/" in ua:
        browser = "Firefox"
    else:
        browser = "Tarayıcı"
    return f"{os_name} • {browser}"


def log_visitor(request: Request, event: str, email: str = "", name: str = ""):
    try:
        now_tr = datetime.now(TR_TZ)
        logs = load_store(LOGS_KEY, LOGS_FILE, [])
        entry = {
            "time": now_tr.strftime("%d.%m.%Y %H:%M:%S"),
            "date": now_tr.strftime("%Y-%m-%d"),
            "ip": get_client_ip(request),
            "email": email.lower() if email else "Misafir",
            "name": name or ("Misafir" if not email else email.split("@")[0]),
            "event": event,
            "device": parse_device(request.headers.get("user-agent", ""))
        }
        logs.insert(0, entry)
        logs = logs[:500]
        save_store(LOGS_KEY, LOGS_FILE, logs)
    except Exception as e:
        print(f"Ziyaretçi log hatası: {e}")


# --- ŞİFRE VE KULLANICI YARDIMCILARI ---
def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    if not salt:
        salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return dk.hex(), salt


def verify_password(password: str, stored_hash: str, salt: str) -> bool:
    dk, _ = hash_password(password, salt)
    return hmac.compare_digest(dk, stored_hash)


def is_valid_email(email: str) -> bool:
    return bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email))


def get_user_chats(email: str):
    all_data = load_store(CHATS_KEY, CHATS_FILE, {})
    if email not in all_data or not isinstance(all_data[email], dict) or not all_data[email]:
        all_data[email] = {"Sohbet 1": []}
        save_store(CHATS_KEY, CHATS_FILE, all_data)
    return all_data, all_data[email]


def make_unique_chat_title(existing_names: set, base_title: str) -> str:
    clean = re.sub(r"\s+", " ", base_title).strip().strip(".,!?;:")
    if len(clean) > 34:
        clean = clean[:34].rsplit(" ", 1)[0].strip() + "..."
    if not clean:
        clean = "Yeni Sohbet"
    candidate = clean
    idx = 2
    while candidate in existing_names:
        candidate = f"{clean} ({idx})"
        idx += 1
    return candidate


def get_or_create_user(email: str, name: str, picture: str = "", auth_provider: str = "google"):
    users = load_store(USERS_KEY, USERS_FILE, {})
    email = email.lower().strip()
    today = date.today().isoformat()
    is_root_admin = email in ADMIN_EMAILS

    if email not in users:
        users[email] = {
            "email": email,
            "name": name or email.split("@")[0],
            "picture": picture,
            "auth_provider": auth_provider,
            "is_admin": is_root_admin,
            "is_plus": is_root_admin,
            "daily_date": today,
            "daily_used": 0,
            "created_at": datetime.now(TR_TZ).isoformat()
        }
    else:
        if name:
            users[email]["name"] = name
        if picture:
            users[email]["picture"] = picture
        if is_root_admin:
            users[email]["is_admin"] = True
            users[email]["is_plus"] = True
        if users[email].get("daily_date") != today:
            users[email]["daily_date"] = today
            users[email]["daily_used"] = 0

    save_store(USERS_KEY, USERS_FILE, users)
    return users[email]


def public_user_info(user: dict):
    email = user["email"].lower()
    is_root_admin = email in ADMIN_EMAILS
    is_admin = bool(user.get("is_admin", False)) or is_root_admin
    is_plus = bool(user.get("is_plus", False)) or is_admin
    return {
        "email": user["email"],
        "name": user["name"],
        "picture": user.get("picture", ""),
        "auth_provider": user.get("auth_provider", "email"),
        "is_admin": is_admin,
        "is_root_admin": is_root_admin,
        "is_plus": is_plus,
        "daily_used": int(user.get("daily_used", 0)),
        "daily_limit": None if is_plus else FREE_DAILY_LIMIT
    }


def increment_daily_usage(email: str):
    users = load_store(USERS_KEY, USERS_FILE, {})
    today = date.today().isoformat()
    if email in users:
        if users[email].get("daily_date") != today:
            users[email]["daily_date"] = today
            users[email]["daily_used"] = 0
        users[email]["daily_used"] += 1
        save_store(USERS_KEY, USERS_FILE, users)
        return users[email]
    return None


# --- OTURUM TOKENLARI ---
def create_session_token(email: str, remember: bool = True) -> str:
    duration = 60 * 60 * 24 * 30 if remember else 60 * 60 * 24
    payload = {"email": email.lower(), "exp": int(time.time()) + duration}
    raw = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    sig = hmac.new(SESSION_SECRET.encode(), raw.encode(), hashlib.sha256).hexdigest()
    return f"{raw}.{sig}"


def verify_session_token(token: str) -> str:
    try:
        raw, sig = token.split(".", 1)
        expected = hmac.new(SESSION_SECRET.encode(), raw.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            raise ValueError("Geçersiz imza")
        padding = "=" * (-len(raw) % 4)
        payload = json.loads(base64.urlsafe_b64decode(raw + padding).decode())
        if payload.get("exp", 0) < time.time():
            raise ValueError("Oturum süresi doldu")
        return payload["email"]
    except Exception:
        raise HTTPException(status_code=401, detail="Geçersiz veya süresi dolmuş oturum. Lütfen tekrar giriş yapın.")


def create_analytics_token() -> str:
    payload = {"scope": "analytics", "exp": int(time.time()) + 60 * 60 * 24 * 7}
    raw = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    sig = hmac.new((SESSION_SECRET + ":analytics").encode(), raw.encode(), hashlib.sha256).hexdigest()
    return f"{raw}.{sig}"


def require_analytics_auth(authorization: str | None = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Takip paneli şifresi gerekiyor.")
    token = authorization.split(" ", 1)[1].strip()
    try:
        raw, sig = token.split(".", 1)
        expected = hmac.new((SESSION_SECRET + ":analytics").encode(), raw.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            raise ValueError("Geçersiz imza")
        padding = "=" * (-len(raw) % 4)
        payload = json.loads(base64.urlsafe_b64decode(raw + padding).decode())
        if payload.get("scope") != "analytics" or payload.get("exp", 0) < time.time():
            raise ValueError("Süre doldu")
        return True
    except Exception:
        raise HTTPException(status_code=401, detail="Takip paneli oturumu geçersiz.")


def get_current_user(authorization: str | None = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Giriş yapmanız gerekiyor.")
    token = authorization.split(" ", 1)[1].strip()
    email = verify_session_token(token)
    users = load_store(USERS_KEY, USERS_FILE, {})
    if email not in users:
        raise HTTPException(status_code=401, detail="Kullanıcı bulunamadı. Lütfen tekrar giriş yapın.")
    return get_or_create_user(email, users[email].get("name", ""), users[email].get("picture", ""))


def require_plus(user: dict):
    if not public_user_info(user)["is_plus"]:
        raise HTTPException(
            status_code=403,
            detail="Bu özellik Vektor Plus üyelerine özeldir. Planlar ekranından Plus'a geçebilirsiniz."
        )


def require_admin(user: dict):
    if not public_user_info(user)["is_admin"]:
        raise HTTPException(status_code=403, detail="Bu işlem için Admin yetkisi gerekiyor.")


# --- İSTEK MODELLERİ ---
class GoogleAuthRequest(BaseModel):
    credential: str
    remember: bool = True


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str
    remember: bool = True


class LoginRequest(BaseModel):
    email: str
    password: str
    remember: bool = True


class AnalyticsLoginRequest(BaseModel):
    password: str


class PlusCodeRequest(BaseModel):
    code: str


class PlusPlanRequest(BaseModel):
    plan: str


class RenameChatRequest(BaseModel):
    old_name: str
    new_name: str


class ImageGenRequest(BaseModel):
    prompt: str
    aspect: str = "square"


class AdminTogglePlusRequest(BaseModel):
    email: str
    is_plus: bool


class AdminToggleAdminRequest(BaseModel):
    email: str
    is_admin: bool


class AdminCreateUserRequest(BaseModel):
    name: str
    email: str
    password: str
    is_plus: bool = False
    is_admin: bool = False


class MaintenanceUpdateRequest(BaseModel):
    enabled: bool
    message: str = DEFAULT_MAINTENANCE_MSG
    days: int = 7


class CodeRequest(BaseModel):
    code: str


class DebugRequest(BaseModel):
    code: str
    error: str


class QuizRequest(BaseModel):
    topic: str


# --- SAYFALAR, SEO VE PWA DOSYALARI ---
@app.get("/", response_class=HTMLResponse)
def serve_home(request: Request):
    log_visitor(request, "Site Açılışı")
    index_path = os.path.join("static", "index.html")
    if not os.path.exists(index_path):
        return HTMLResponse("<h3>static/index.html bulunamadı.</h3>", status_code=404)
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/robots.txt")
def serve_robots():
    content = (
        "User-agent: *\n"
        "Allow: /\n"
        "Disallow: /api/\n"
        "Disallow: /takip\n"
        "Sitemap: https://eymenkenan.com.tr/sitemap.xml\n"
    )
    return Response(content=content, media_type="text/plain")


@app.get("/sitemap.xml")
def serve_sitemap():
    today = datetime.now(TR_TZ).strftime("%Y-%m-%d")
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>https://eymenkenan.com.tr/</loc>
    <lastmod>{today}</lastmod>
    <changefreq>weekly</changefreq>
    <priority>1.0</priority>
  </url>
</urlset>"""
    return Response(content=xml, media_type="application/xml")


@app.get("/takip", response_class=HTMLResponse)
def serve_analytics_page():
    path = os.path.join("static", "takip.html")
    if not os.path.exists(path):
        return HTMLResponse("<h3>static/takip.html bulunamadı.</h3>", status_code=404)
    with open(path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/manifest.json")
def serve_manifest():
    return FileResponse(os.path.join("static", "manifest.json"), media_type="application/manifest+json")


@app.get("/sw.js")
def serve_sw():
    return FileResponse(
        os.path.join("static", "sw.js"),
        media_type="application/javascript",
        headers={"Service-Worker-Allowed": "/"}
    )


@app.get("/api/config")
def get_config():
    return {
        "app_name": APP_NAME,
        "google_client_id": GOOGLE_CLIENT_ID,
        "has_edge_tts": HAS_EDGE_TTS,
        "has_gtts": HAS_GTTS,
        "free_daily_limit": FREE_DAILY_LIMIT,
        "db_connected": USE_DB,
        "maintenance": get_maintenance_state(),
        "pricing": {
            "monthly": PLUS_PRICE_MONTHLY,
            "yearly": PLUS_PRICE_YEARLY,
            "payment_url": PLUS_PAYMENT_URL
        }
    }


# --- ŞİFRELİ ZİYARETÇİ & IP TAKİP PANELİ API ---
@app.post("/api/analytics/login")
def analytics_login(req: AnalyticsLoginRequest):
    if not hmac.compare_digest(req.password, ANALYTICS_PASSWORD):
        raise HTTPException(status_code=401, detail="Takip paneli şifresi hatalı.")
    return {"token": create_analytics_token()}


@app.get("/api/analytics/logs")
def analytics_logs(_: bool = Depends(require_analytics_auth)):
    logs = load_store(LOGS_KEY, LOGS_FILE, [])
    today_str = datetime.now(TR_TZ).strftime("%Y-%m-%d")
    unique_ips = {item.get("ip") for item in logs if item.get("ip")}
    logged_in_users = {item.get("email") for item in logs if item.get("email") and item.get("email") != "Misafir"}
    today_visits = sum(1 for item in logs if item.get("date") == today_str)
    return {
        "db_connected": USE_DB,
        "total_events": len(logs),
        "unique_ips": len(unique_ips),
        "today_visits": today_visits,
        "unique_users": len(logged_in_users),
        "logs": logs
    }


@app.delete("/api/analytics/logs")
def analytics_clear_logs(_: bool = Depends(require_analytics_auth)):
    save_store(LOGS_KEY, LOGS_FILE, [])
    return {"message": "Tüm ziyaretçi kayıtları temizlendi."}


# --- KİMLİK DOĞRULAMA ---
@app.post("/api/auth/register")
def auth_register(req: RegisterRequest, request: Request):
    email = req.email.strip().lower()
    name = req.name.strip()
    password = req.password

    if not name:
        raise HTTPException(status_code=400, detail="Ad Soyad alanı boş bırakılamaz.")
    if not is_valid_email(email):
        raise HTTPException(status_code=400, detail="Geçerli bir e-posta adresi girin.")
    if len(password) < 6:
        raise HTTPException(status_code=400, detail="Şifre en az 6 karakter olmalıdır.")

    users = load_store(USERS_KEY, USERS_FILE, {})
    if email in users:
        raise HTTPException(status_code=400, detail="Bu e-posta adresi zaten kayıtlı. Giriş yapmayı deneyin.")

    pw_hash, salt = hash_password(password)
    is_admin = email in ADMIN_EMAILS
    users[email] = {
        "email": email,
        "name": name,
        "picture": "",
        "auth_provider": "email",
        "password_hash": pw_hash,
        "password_salt": salt,
        "is_admin": is_admin,
        "is_plus": is_admin,
        "daily_date": date.today().isoformat(),
        "daily_used": 0,
        "created_at": datetime.now(TR_TZ).isoformat()
    }
    save_store(USERS_KEY, USERS_FILE, users)
    log_visitor(request, "Kayıt Olundu", email, name)
    token = create_session_token(email, req.remember)
    return {"token": token, "user": public_user_info(users[email])}


@app.post("/api/auth/login")
def auth_login(req: LoginRequest, request: Request):
    email = req.email.strip().lower()
    password = req.password

    users = load_store(USERS_KEY, USERS_FILE, {})
    if email not in users:
        raise HTTPException(status_code=401, detail="Bu e-posta ile kayıtlı hesap bulunamadı.")

    user = users[email]
    if user.get("auth_provider") == "google" and not user.get("password_hash"):
        raise HTTPException(status_code=400, detail="Bu hesap Google ile oluşturulmuş. Lütfen Google ile Giriş Yap butonunu kullanın.")

    if not verify_password(password, user.get("password_hash", ""), user.get("password_salt", "")):
        raise HTTPException(status_code=401, detail="E-posta veya şifre hatalı.")

    user = get_or_create_user(email, user.get("name", ""), user.get("picture", ""), user.get("auth_provider", "email"))
    log_visitor(request, "Giriş Yapıldı", user["email"], user["name"])
    token = create_session_token(email, req.remember)
    return {"token": token, "user": public_user_info(user)}


@app.post("/api/auth/google")
def auth_google(req: GoogleAuthRequest, request: Request):
    if not GOOGLE_CLIENT_ID:
        raise HTTPException(status_code=500, detail="GOOGLE_CLIENT_ID ortam değişkeni tanımlı değil.")
    if not HAS_GOOGLE_AUTH:
        raise HTTPException(status_code=500, detail="Sunucuda google-auth paketi yüklü değil.")
    try:
        idinfo = id_token.verify_oauth2_token(
            req.credential,
            google_requests.Request(),
            GOOGLE_CLIENT_ID
        )
        email = idinfo.get("email")
        if not email:
            raise ValueError("Google hesabından e-posta alınamadı.")
        name = idinfo.get("name", email.split("@")[0])
        picture = idinfo.get("picture", "")
        user = get_or_create_user(email, name, picture, "google")
        log_visitor(request, "Google Girişi", user["email"], user["name"])
        token = create_session_token(user["email"], req.remember)
        return {"token": token, "user": public_user_info(user)}
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Google doğrulama başarısız: {e}")


@app.get("/api/me")
def get_me(user: dict = Depends(get_current_user)):
    return {"user": public_user_info(user), "maintenance": get_maintenance_state()}


# --- PLUS SİSTEMİ ---
@app.post("/api/plus/activate")
def activate_plus(req: PlusCodeRequest, user: dict = Depends(get_current_user)):
    code = req.code.strip().upper()
    if code not in PLUS_CODES:
        raise HTTPException(status_code=400, detail="Geçersiz Plus aktivasyon kodu.")
    users = load_store(USERS_KEY, USERS_FILE, {})
    users[user["email"]]["is_plus"] = True
    save_store(USERS_KEY, USERS_FILE, users)
    return {"message": "Tebrikler! Vektor Plus üyeliğiniz aktif edildi.", "user": public_user_info(users[user["email"]])}


@app.post("/api/plus/request")
def request_plus(req: PlusPlanRequest, user: dict = Depends(get_current_user)):
    reqs = load_store(REQUESTS_KEY, REQUESTS_FILE, [])
    email = user["email"]
    reqs = [r for r in reqs if r.get("email") != email]
    reqs.append({
        "email": email,
        "name": user["name"],
        "plan": req.plan,
        "status": "pending",
        "created_at": datetime.now(TR_TZ).strftime("%d.%m.%Y %H:%M")
    })
    save_store(REQUESTS_KEY, REQUESTS_FILE, reqs)
    return {"message": f"{req.plan} plan talebiniz alındı! Yönetici onayladığında Plus otomatik açılacaktır."}


# --- ADMIN PANELİ, YEDEKLEME & BAKIM MODU ---
@app.get("/api/admin/overview")
def admin_overview(user: dict = Depends(get_current_user)):
    require_admin(user)
    users = load_store(USERS_KEY, USERS_FILE, {})
    reqs = load_store(REQUESTS_KEY, REQUESTS_FILE, [])
    user_list = [public_user_info(u) for u in users.values()]
    return {
        "db_connected": USE_DB,
        "maintenance": get_maintenance_state(),
        "total_users": len(user_list),
        "plus_users": sum(1 for u in user_list if u["is_plus"]),
        "admin_users": sum(1 for u in user_list if u["is_admin"]),
        "pending_requests": [r for r in reqs if r.get("status") == "pending"],
        "users": sorted(user_list, key=lambda x: (not x["is_admin"], not x["is_plus"], x["email"]))
    }


@app.get("/api/admin/backup")
def admin_download_backup(user: dict = Depends(get_current_user)):
    require_admin(user)
    backup_payload = {
        "app": APP_NAME,
        "exported_at": datetime.now(TR_TZ).isoformat(),
        "users": load_store(USERS_KEY, USERS_FILE, {}),
        "user_chats": load_store(CHATS_KEY, CHATS_FILE, {}),
        "plus_requests": load_store(REQUESTS_KEY, REQUESTS_FILE, []),
        "visitor_logs": load_store(LOGS_KEY, LOGS_FILE, []),
        "app_settings": load_store(SETTINGS_KEY, SETTINGS_FILE, {})
    }
    raw_json = json.dumps(backup_payload, ensure_ascii=False, indent=2)
    filename = f"vektor-ai-yedek-{datetime.now(TR_TZ).strftime('%Y-%m-%d')}.json"
    return Response(
        content=raw_json,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


@app.post("/api/admin/restore")
async def admin_restore_backup(file: UploadFile = File(...), user: dict = Depends(get_current_user)):
    require_admin(user)
    try:
        raw = await file.read()
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Geçersiz yedek dosyası formatı.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Yedek dosyası okunamadı: {e}")

    restored_parts = []
    if isinstance(payload.get("users"), dict):
        save_store(USERS_KEY, USERS_FILE, payload["users"])
        restored_parts.append(f"{len(payload['users'])} kullanıcı")
    if isinstance(payload.get("user_chats"), dict):
        save_store(CHATS_KEY, CHATS_FILE, payload["user_chats"])
        restored_parts.append(f"{len(payload['user_chats'])} sohbet arşivi")
    if isinstance(payload.get("plus_requests"), list):
        save_store(REQUESTS_KEY, REQUESTS_FILE, payload["plus_requests"])
        restored_parts.append(f"{len(payload['plus_requests'])} Plus talebi")
    if isinstance(payload.get("visitor_logs"), list):
        save_store(LOGS_KEY, LOGS_FILE, payload["visitor_logs"])
        restored_parts.append(f"{len(payload['visitor_logs'])} IP kaydı")
    if isinstance(payload.get("app_settings"), dict):
        save_store(SETTINGS_KEY, SETTINGS_FILE, payload["app_settings"])
        restored_parts.append("site ayarları")

    if not restored_parts:
        raise HTTPException(status_code=400, detail="Yedek dosyasında geri yüklenecek geçerli veri bulunamadı.")

    return {"message": "✅ Geri yüklendi: " + ", ".join(restored_parts) + "."}


@app.post("/api/admin/maintenance")
def admin_update_maintenance(req: MaintenanceUpdateRequest, user: dict = Depends(get_current_user)):
    require_admin(user)
    settings = load_store(SETTINGS_KEY, SETTINGS_FILE, {})
    days = max(1, min(365, int(req.days or 7)))
    msg = (req.message or DEFAULT_MAINTENANCE_MSG).strip()

    if req.enabled:
        end_ts = int(time.time()) + days * 86400
        settings["maintenance"] = {
            "enabled": True,
            "end_timestamp": end_ts,
            "message": msg
        }
        status_msg = f"🛠️ Bakım modu açıldı ({days} günlük sayaç başlatıldı)."
    else:
        settings["maintenance"] = {
            "enabled": False,
            "end_timestamp": 0,
            "message": msg
        }
        status_msg = "✅ Bakım modu kapatıldı. Site herkese açıldı."

    save_store(SETTINGS_KEY, SETTINGS_FILE, settings)
    return {"message": status_msg, "maintenance": get_maintenance_state()}


@app.post("/api/admin/toggle-plus")
def admin_toggle_plus(req: AdminTogglePlusRequest, user: dict = Depends(get_current_user)):
    require_admin(user)
    target = req.email.strip().lower()
    if not is_valid_email(target):
        raise HTTPException(status_code=400, detail="Geçerli bir e-posta adresi girin.")

    users = load_store(USERS_KEY, USERS_FILE, {})
    if target not in users:
        raise HTTPException(status_code=404, detail="Bu e-posta ile kayıtlı kullanıcı bulunamadı.")

    users[target]["is_plus"] = req.is_plus
    save_store(USERS_KEY, USERS_FILE, users)

    reqs = load_store(REQUESTS_KEY, REQUESTS_FILE, [])
    for r in reqs:
        if r.get("email") == target:
            r["status"] = "approved" if req.is_plus else "revoked"
    save_store(REQUESTS_KEY, REQUESTS_FILE, reqs)

    status_text = "Plus verildi" if req.is_plus else "Plus alındı"
    return {"message": f"{target} → {status_text}.", "user": public_user_info(users[target])}


@app.post("/api/admin/toggle-admin")
def admin_toggle_admin(req: AdminToggleAdminRequest, user: dict = Depends(get_current_user)):
    require_admin(user)
    target = req.email.strip().lower()
    if not is_valid_email(target):
        raise HTTPException(status_code=400, detail="Geçerli bir e-posta adresi girin.")

    users = load_store(USERS_KEY, USERS_FILE, {})
    if target not in users:
        raise HTTPException(status_code=404, detail="Bu e-posta ile kayıtlı kullanıcı bulunamadı.")

    if not req.is_admin:
        if target in ADMIN_EMAILS:
            raise HTTPException(status_code=400, detail="Ana yöneticinin (ADMIN_EMAILS) adminlik yetkisi alınamaz.")
        if target == user["email"].lower():
            raise HTTPException(status_code=400, detail="Kendi adminlik yetkinizi alamazsınız.")

    users[target]["is_admin"] = req.is_admin
    if req.is_admin:
        users[target]["is_plus"] = True
    save_store(USERS_KEY, USERS_FILE, users)

    status_text = "Adminlik verildi" if req.is_admin else "Adminlik alındı"
    return {"message": f"{target} → {status_text}.", "user": public_user_info(users[target])}


@app.post("/api/admin/create-user")
def admin_create_user(req: AdminCreateUserRequest, user: dict = Depends(get_current_user)):
    require_admin(user)
    email = req.email.strip().lower()
    name = req.name.strip()
    password = req.password

    if not name:
        raise HTTPException(status_code=400, detail="Ad Soyad alanı boş bırakılamaz.")
    if not is_valid_email(email):
        raise HTTPException(status_code=400, detail="Geçerli bir e-posta adresi girin.")
    if len(password) < 6:
        raise HTTPException(status_code=400, detail="Şifre en az 6 karakter olmalıdır.")

    users = load_store(USERS_KEY, USERS_FILE, {})
    if email in users:
        raise HTTPException(status_code=400, detail="Bu e-posta adresi zaten kayıtlı.")

    pw_hash, salt = hash_password(password)
    is_admin = req.is_admin or (email in ADMIN_EMAILS)
    is_plus = req.is_plus or is_admin

    users[email] = {
        "email": email,
        "name": name,
        "picture": "",
        "auth_provider": "email",
        "password_hash": pw_hash,
        "password_salt": salt,
        "is_admin": is_admin,
        "is_plus": is_plus,
        "daily_date": date.today().isoformat(),
        "daily_used": 0,
        "created_at": datetime.now(TR_TZ).isoformat()
    }
    save_store(USERS_KEY, USERS_FILE, users)
    return {"message": f"{email} hesabı oluşturuldu.", "user": public_user_info(users[email])}


@app.delete("/api/admin/users/{email}")
def admin_delete_user(email: str, user: dict = Depends(get_current_user)):
    require_admin(user)
    target = email.strip().lower()
    if target in ADMIN_EMAILS:
        raise HTTPException(status_code=400, detail="Ana yönetici (ADMIN_EMAILS) hesabı silinemez.")
    if target == user["email"].lower():
        raise HTTPException(status_code=400, detail="Kendi aktif hesabınızı silemezsiniz.")

    users = load_store(USERS_KEY, USERS_FILE, {})
    if target not in users:
        raise HTTPException(status_code=404, detail="Bu e-posta ile kayıtlı kullanıcı bulunamadı.")

    del users[target]
    save_store(USERS_KEY, USERS_FILE, users)

    all_chats = load_store(CHATS_KEY, CHATS_FILE, {})
    if target in all_chats:
        del all_chats[target]
        save_store(CHATS_KEY, CHATS_FILE, all_chats)

    reqs = load_store(REQUESTS_KEY, REQUESTS_FILE, [])
    new_reqs = [r for r in reqs if r.get("email") != target]
    if len(new_reqs) != len(reqs):
        save_store(REQUESTS_KEY, REQUESTS_FILE, new_reqs)

    return {"message": f"{target} hesabı silindi."}


# --- SOHBETLER ---
@app.get("/api/chats")
def get_chats(user: dict = Depends(get_current_user)):
    _, user_chats = get_user_chats(user["email"])
    return {"chats": user_chats, "has_gtts": HAS_GTTS or HAS_EDGE_TTS, "user": public_user_info(user)}


@app.post("/api/chats/new")
def create_chat(user: dict = Depends(get_current_user)):
    all_data, user_chats = get_user_chats(user["email"])
    idx = 1
    while f"Sohbet {idx}" in user_chats:
        idx += 1
    new_name = f"Sohbet {idx}"
    user_chats[new_name] = []
    all_data[user["email"]] = user_chats
    save_store(CHATS_KEY, CHATS_FILE, all_data)
    return {"new_chat": new_name, "chats": user_chats}


@app.put("/api/chats/rename")
def rename_chat(req: RenameChatRequest, user: dict = Depends(get_current_user)):
    old_name = req.old_name.strip()
    new_name = re.sub(r"\s+", " ", req.new_name).strip()[:60]
    if not new_name:
        raise HTTPException(status_code=400, detail="Yeni sohbet adı boş olamaz.")

    all_data, user_chats = get_user_chats(user["email"])
    if old_name not in user_chats:
        raise HTTPException(status_code=404, detail="Sohbet bulunamadı.")
    if new_name == old_name:
        return {"chats": user_chats, "active_chat": old_name}
    if new_name in user_chats:
        raise HTTPException(status_code=400, detail="Bu isimde zaten bir sohbet var.")

    new_dict = {}
    for k, v in user_chats.items():
        new_dict[new_name if k == old_name else k] = v
    all_data[user["email"]] = new_dict
    save_store(CHATS_KEY, CHATS_FILE, all_data)
    return {"chats": new_dict, "active_chat": new_name}


@app.delete("/api/chats/{chat_name}")
def delete_chat(chat_name: str, user: dict = Depends(get_current_user)):
    all_data, user_chats = get_user_chats(user["email"])
    if chat_name not in user_chats:
        raise HTTPException(status_code=404, detail="Sohbet bulunamadı.")
    if len(user_chats) > 1:
        del user_chats[chat_name]
    else:
        user_chats[chat_name] = []
    all_data[user["email"]] = user_chats
    save_store(CHATS_KEY, CHATS_FILE, all_data)
    return {"chats": user_chats, "active_chat": list(user_chats.keys())[0]}


@app.get("/api/chats/{chat_name}/export")
def export_chat(chat_name: str, user: dict = Depends(get_current_user)):
    require_plus(user)
    _, user_chats = get_user_chats(user["email"])
    messages = user_chats.get(chat_name, [])
    lines = [f"# {APP_NAME} — {chat_name}", f"Tarih: {datetime.now(TR_TZ).strftime('%d.%m.%Y %H:%M')}", ""]
    for m in messages:
        role_label = user["name"] if m["role"] == "user" else APP_NAME
        lines.append(f"### {role_label}")
        lines.append(m["content"])
        if m.get("sources"):
            lines.append("**Kaynaklar:**")
            for s in m["sources"]:
                lines.append(f"- [{s.get('title', s.get('url', ''))}]({s.get('url', '')})")
        if m.get("meta"):
            lines.append(f"*{m['meta']}*")
        lines.append("")
    md_content = "\n".join(lines)
    filename = f"{chat_name.lower().replace(' ', '_')}.md"
    return Response(
        content=md_content,
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


# --- GÖRSEL ÜRETİCİ API ---
@app.post("/api/image/generate")
def generate_image_endpoint(req: ImageGenRequest, request: Request, user: dict = Depends(get_current_user)):
    check_maintenance_for_user(user)
    require_plus(user)
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Lütfen çizilmesini istediğiniz görseli yazın.")
    b64, mime, en_prompt = fetch_generated_image(prompt, req.aspect)
    log_visitor(request, "Görsel Üretildi", user["email"], user["name"])
    return {"image_b64": b64, "mime": mime, "enhanced_prompt": en_prompt}


# --- SES, SOHBET (OTOMATİK WEB ARAMALI), PYTHON, QUIZ ---
@app.post("/api/stt")
async def speech_to_text(audio: UploadFile = File(...), user: dict = Depends(get_current_user)):
    check_maintenance_for_user(user)
    require_plus(user)
    try:
        audio_bytes = await audio.read()
        transcription = client.audio.transcriptions.create(
            file=(audio.filename or "ses.webm", audio_bytes),
            model=STT_MODEL,
            language="tr"
        )
        return {"text": transcription.text.strip()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat")
async def chat_endpoint(
    request: Request,
    chat_name: str = Form(...),
    prompt: str = Form(...),
    persona: str = Form("Genel Asistan"),
    voice_reply: bool = Form(True),
    voice_name: str = Form("tr-TR-EmelNeural"),
    file: UploadFile | None = File(None),
    image: UploadFile | None = File(None),
    user: dict = Depends(get_current_user),
):
    check_maintenance_for_user(user)
    info = public_user_info(user)
    if not info["is_plus"] and info["daily_used"] >= FREE_DAILY_LIMIT:
        raise HTTPException(
            status_code=429,
            detail=f"Günlük {FREE_DAILY_LIMIT} ücretsiz mesaj hakkınız doldu. Sınırsız kullanım için Vektor Plus'a geçin."
        )

    has_image = image is not None and bool(image.filename)
    if has_image:
        require_plus(user)

    all_data, user_chats = get_user_chats(user["email"])
    if chat_name not in user_chats:
        user_chats[chat_name] = []

    is_first_message = len(user_chats[chat_name]) == 0
    display_parts = []
    file_context = ""
    web_context = ""
    web_sources = []

    if file is not None and file.filename:
        raw_bytes = await file.read()
        file_text = raw_bytes.decode("utf-8", errors="replace")
        if len(file_text) > 12000:
            file_text = file_text[:12000] + "\n... [Kısaltıldı]"
        file_context = f"\n\n[Eklenen Dosya: {file.filename}]\n```\n{file_text}\n```"
        display_parts.append(f"📎 {file.filename}")

    image_b64 = None
    image_mime = None
    if has_image:
        img_bytes = await image.read()
        image_b64 = base64.b64encode(img_bytes).decode("utf-8")
        image_mime = image.content_type or "image/jpeg"
        display_parts.append(f"🖼️ {image.filename}")

    clean_prompt = prompt.strip()
    display_prompt = f"{' | '.join(display_parts)} — {clean_prompt}" if display_parts else clean_prompt

    # Güncel sorular için otomatik canlı web araması
    if not has_image and should_auto_search(clean_prompt):
        search_query = clean_prompt[5:].strip() if clean_prompt.lower().startswith("/ara ") else clean_prompt
        found = live_web_search(search_query, max_results=5)
        if found:
            web_sources = [{"title": r["title"], "url": r["url"]} for r in found]
            now_str = datetime.now(TR_TZ).strftime("%d.%m.%Y %H:%M")
            lines = [f"\n\n[Canlı İnternet Arama Sonuçları — Tarih: {now_str} TSİ]"]
            for i, r in enumerate(found, 1):
                lines.append(f"{i}. {r['title']} ({r['url']})\n   {r['snippet']}")
            lines.append("Yukarıdaki güncel sonuçları kullanarak Türkçe, net ve doğru yanıt ver.")
            web_context = "\n".join(lines)

    llm_prompt = (clean_prompt[5:].strip() if clean_prompt.lower().startswith("/ara ") else clean_prompt) + file_context + web_context

    user_chats[chat_name].append({"role": "user", "content": display_prompt})

    try:
        start_time = time.time()
        sys_prompt = {"role": "system", "content": PERSONA_PROMPTS.get(persona, PERSONA_PROMPTS["Genel Asistan"])}
        history_msgs = [
            {"role": m["role"], "content": m["content"]}
            for m in user_chats[chat_name][:-1]
        ]

        if image_b64:
            active_model = VISION_MODEL
            user_message = {
                "role": "user",
                "content": [
                    {"type": "text", "text": llm_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{image_b64}"}}
                ]
            }
        else:
            active_model = FIXED_MODEL
            user_message = {"role": "user", "content": llm_prompt}

        completion = client.chat.completions.create(
            model=active_model,
            messages=[sys_prompt] + history_msgs + [user_message],
            stream=False
        )

        reply = completion.choices[0].message.content
        elapsed = round(time.time() - start_time, 2)
        meta_text = f"⏱️ {elapsed}s | {active_model}" + (" | 🌐 Canlı Web" if web_sources else "")

        msg_entry = {"role": "assistant", "content": reply, "meta": meta_text}
        if web_sources:
            msg_entry["sources"] = web_sources
        user_chats[chat_name].append(msg_entry)

        final_chat_name = chat_name
        if is_first_message and re.match(r"^Sohbet \d+$", chat_name):
            auto_title = make_unique_chat_title(set(user_chats.keys()), clean_prompt)
            new_dict = {}
            for k, v in user_chats.items():
                new_dict[auto_title if k == chat_name else k] = v
            user_chats = new_dict
            final_chat_name = auto_title

        all_data[user["email"]] = user_chats
        save_store(CHATS_KEY, CHATS_FILE, all_data)

        updated_user = increment_daily_usage(user["email"]) or user
        log_visitor(request, "Sohbet Mesajı (Web)" if web_sources else "Sohbet Mesajı", user["email"], user["name"])
        audio_b64 = await text_to_speech_b64(reply, voice_name) if (voice_reply and info["is_plus"]) else None

        return {
            "user_display": display_prompt,
            "reply": reply,
            "meta": meta_text,
            "sources": web_sources,
            "audio_b64": audio_b64,
            "active_chat": final_chat_name,
            "chats": user_chats,
            "user": public_user_info(updated_user)
        }
    except Exception as e:
        user_chats[chat_name].pop()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/run-python")
def run_python(req: CodeRequest, user: dict = Depends(get_current_user)):
    check_maintenance_for_user(user)
    old_stdout = sys.stdout
    redirected_output = sys.stdout = io.StringIO()
    try:
        exec(req.code, {})
        return {"success": True, "output": redirected_output.getvalue()}
    except Exception as err:
        return {"success": False, "error": f"{type(err).__name__}: {err}"}
    finally:
        sys.stdout = old_stdout


@app.post("/api/debug-python")
def debug_python(req: DebugRequest, user: dict = Depends(get_current_user)):
    check_maintenance_for_user(user)
    require_plus(user)
    try:
        debug_prompt = (
            "Aşağıdaki Python kodunda hata alındı. Hatanın nedenini kısaca açıkla ve "
            "düzeltilmiş kodu paylaş:\n\n"
            f"Kod:\n```python\n{req.code}\n```\n\n"
            f"Hata:\n`{req.error}`"
        )
        res = client.chat.completions.create(
            model=FIXED_MODEL,
            messages=[
                {"role": "system", "content": "Sen uzman bir Python eğitmenisin. Türkçe, net ve öğretici yanıt ver."},
                {"role": "user", "content": debug_prompt}
            ],
            stream=False
        )
        return {"solution": res.choices[0].message.content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/quiz")
def generate_quiz(req: QuizRequest, user: dict = Depends(get_current_user)):
    check_maintenance_for_user(user)
    require_plus(user)
    try:
        quiz_prompt = (
            f"'{req.topic}' konusuyla ilgili Türkçe 5 adet çoktan seçmeli bilgi sorusu üret. "
            "Yanıtın YALNIZCA geçerli bir JSON dizisi olsun, başka hiçbir metin ekleme. "
            "Format şu şekilde olsun:\n"
            '[{"question": "Soru metni?", "options": ["A", "B", "C", "D"], "answer": "Doğru şıkkın birebir metni"}]'
        )
        res = client.chat.completions.create(
            model=FIXED_MODEL,
            messages=[
                {"role": "system", "content": "Sadece geçerli JSON döndüren bir soru üreticisin."},
                {"role": "user", "content": quiz_prompt}
            ],
            stream=False
        )
        raw_text = res.choices[0].message.content.strip()
        match = re.search(r"\[.*\]", raw_text, re.DOTALL)
        if match:
            raw_text = match.group(0)
        parsed = json.loads(raw_text)
        return {"questions": parsed[:5]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)