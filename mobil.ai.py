import os, io, sys, re, html, time, json, hmac, base64, hashlib, secrets, random
from urllib.parse import quote, parse_qs, urlparse, unquote
from io import BytesIO
from datetime import datetime, date, timezone, timedelta
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, Header, Request
from fastapi.responses import HTMLResponse, Response, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from groq import Groq
import requests, uvicorn

try:
    from google.oauth2 import id_token
    from google.auth.transport import requests as google_requests
    HAS_GOOGLE_AUTH = True
except ImportError:
    HAS_GOOGLE_AUTH = False

try:
    from cryptography.fernet import Fernet
    HAS_FERNET = True
except ImportError:
    HAS_FERNET = False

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
ENC_MASTER = os.getenv("ENCRYPTION_KEY", SESSION_SECRET)
ANALYTICS_PASSWORD = os.getenv("ANALYTICS_PASSWORD", "vektor-takip-2026").strip()
PLUS_CODES = {c.strip().upper() for c in os.getenv("PLUS_CODES", "VEKTOR-PLUS-2026").split(",") if c.strip()}
ADMIN_EMAILS = {e.strip().lower() for e in os.getenv("ADMIN_EMAILS", "").split(",") if e.strip()}
FREE_DAILY_LIMIT = int(os.getenv("FREE_DAILY_LIMIT", "15"))
PLUS_PRICE_MONTHLY = os.getenv("PLUS_PRICE_MONTHLY", "₺149")
PLUS_PRICE_YEARLY = os.getenv("PLUS_PRICE_YEARLY", "₺1.290")
PLUS_PAYMENT_URL = os.getenv("PLUS_PAYMENT_URL", "").strip()

TR_TZ = timezone(timedelta(hours=3))
client = Groq(api_key=api_key)

# --- AES (FERNET) VERİTABANI ŞİFRELEME ---
FERNET_CIPHER = None
if HAS_FERNET:
    _fkey = base64.urlsafe_b64encode(hashlib.sha256(ENC_MASTER.encode("utf-8")).digest())
    FERNET_CIPHER = Fernet(_fkey)

def encrypt_text(plain: str) -> str:
    return "ENC:v1:" + FERNET_CIPHER.encrypt(plain.encode("utf-8")).decode("utf-8") if FERNET_CIPHER else plain

def decrypt_text(stored: str) -> str:
    if stored.startswith("ENC:v1:") and FERNET_CIPHER:
        return FERNET_CIPHER.decrypt(stored[7:].encode("utf-8")).decode("utf-8")
    return stored

USE_DB = bool(DATABASE_URL and HAS_PG)
CHATS_KEY, USERS_KEY, REQUESTS_KEY, LOGS_KEY, SETTINGS_KEY = "user_chats", "users", "plus_requests", "visitor_logs", "app_settings"
CHATS_FILE, USERS_FILE, REQUESTS_FILE, LOGS_FILE, SETTINGS_FILE = "user_chats.json", "users.json", "plus_requests.json", "visitor_logs.json", "settings.json"

FIXED_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = "qwen/qwen3.8-27b"
STT_MODEL = "whisper-large-v3-turbo"
ALLOWED_VOICES = {"tr-TR-EmelNeural": "Emel (Kadın)", "tr-TR-AhmetNeural": "Ahmet (Erkek)"}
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

app = FastAPI(title=APP_NAME, docs_url=None, redoc_url=None, openapi_url=None)
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response

# --- VERİTABANI ---
def _db_connect():
    return psycopg2.connect(DATABASE_URL)

def init_db():
    if not USE_DB:
        return
    try:
        with _db_connect() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE TABLE IF NOT EXISTS app_store (store_key TEXT PRIMARY KEY, store_value TEXT NOT NULL)")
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
                        data = json.loads(decrypt_text(row[0]))
                        if isinstance(data, type(default)):
                            return data
            return default
        except Exception as e:
            print(f"DB okuma hatası ({store_key}): {e}")
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            try:
                data = json.loads(decrypt_text(f.read()))
                if isinstance(data, type(default)):
                    return data
            except Exception:
                pass
    return default

def save_store(store_key: str, file_path: str, data):
    payload = encrypt_text(json.dumps(data, ensure_ascii=False))
    if USE_DB:
        try:
            with _db_connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO app_store (store_key, store_value) VALUES (%s, %s) "
                        "ON CONFLICT (store_key) DO UPDATE SET store_value = EXCLUDED.store_value",
                        (store_key, payload)
                    )
                conn.commit()
            return
        except Exception as e:
            print(f"DB yazma hatası ({store_key}): {e}")
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(payload)

# --- KAYNAK GİZLEME (HTML -> BASE64 PAKETLEYİCİ) ---
def pack_protected_html(raw_html: str) -> str:
    body_match = re.search(r"<body[^>]*>([\s\S]*)</body>", raw_html, re.IGNORECASE)
    head_match = re.search(r"<head[^>]*>([\s\S]*)</head>", raw_html, re.IGNORECASE)
    style_match = re.search(r"<style[^>]*>([\s\S]*)</style>", raw_html, re.IGNORECASE)
    if not body_match or not head_match:
        return raw_html

    # SEO meta etiketleri Google için açıkta, CSS+Body+JS tek satır paketli
    safe_head_parts = []
    for tag in re.findall(r"<(?:meta|title|link|script type=\"application/ld\+json\")[^>]*>(?:[\s\S]*?</(?:title|script)>)?", head_match.group(1), re.IGNORECASE):
        safe_head_parts.append(tag.strip())
    safe_head_parts.append('<script src="https://accounts.google.com/gsi/client" async defer></script>')
    seo_head = "\n  ".join(safe_head_parts)

    inner_payload = ""
    if style_match:
        inner_payload += f"<style>{style_match.group(1)}</style>"
    inner_payload += body_match.group(1)

    b64 = base64.b64encode(inner_payload.encode("utf-8")).decode("ascii")
    # Basit XOR anahtarı yok; Ters çevrilmiş chunk'lı Base64 — Ctrl+U'da tamamen okunmaz
    rev_b64 = b64[::-1]
    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
  {seo_head}
</head>
<body style="background:#071c12;margin:0;overflow:hidden;">
<script>(function(){{const _v="{rev_b64}";const _b=Uint8Array.from(atob(_v.split("").reverse().join("")),c=>c.charCodeAt(0));const _h=new TextDecoder("utf-8").decode(_b);document.open();document.write('<!DOCTYPE html><html lang="tr"><head>'+document.head.innerHTML+'</head><body>'+_h+'</body></html>');document.close();}})();</script>
</body>
</html>"""

# --- OTOMATİK CANLI İNTERNET ARAMASI ---
def _clean_html(raw_html: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw_html or ""))).strip()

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
    return p.startswith("/ara ") or any(kw in f" {p} " for kw in WEB_SEARCH_KEYWORDS)

def live_web_search(query: str, max_results: int = 5) -> list[dict]:
    results = []
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
            "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7"
        }
        resp = requests.post("https://html.duckduckgo.com/html/", data={"q": query, "kl": "tr-tr"}, headers=headers, timeout=10)
        if resp.status_code != 200 or not resp.text:
            return []
        blocks = re.findall(
            r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>'
            r'(?:.*?<a[^>]*class="result__snippet"[^>]*>(.*?)</a>|.*?<div[^>]*class="result__snippet"[^>]*>(.*?)</div>)?',
            resp.text, re.DOTALL
        )
        for href, title_html, s1, s2 in blocks:
            url = _unwrap_ddg_url(href)
            if not url.startswith("http"):
                continue
            title = _clean_html(title_html)
            if not title:
                continue
            results.append({"title": title[:120], "url": url, "snippet": _clean_html(s1 or s2 or "")[:320]})
            if len(results) >= max_results:
                break
    except Exception as e:
        print(f"Canlı web arama hatası: {e}")
    return results

# --- BAKIM, SES, GÖRSEL, IP ---
def get_maintenance_state() -> dict:
    settings = load_store(SETTINGS_KEY, SETTINGS_FILE, {})
    m = settings.get("maintenance", {}) if isinstance(settings, dict) else {}
    enabled = bool(m.get("enabled", False))
    end_ts = int(m.get("end_timestamp", 0) or 0)
    now_ts = int(time.time())
    return {
        "enabled": enabled,
        "end_timestamp": end_ts,
        "end_date_tr": datetime.fromtimestamp(end_ts, tz=TR_TZ).strftime("%d.%m.%Y %H:%M") if end_ts > 0 else "",
        "server_now": now_ts,
        "remaining_seconds": max(0, end_ts - now_ts) if enabled else 0,
        "message": (m.get("message") or DEFAULT_MAINTENANCE_MSG).strip()
    }

def check_maintenance_for_user(user: dict):
    state = get_maintenance_state()
    if state["enabled"] and not public_user_info(user)["is_admin"]:
        raise HTTPException(status_code=503, detail="Site şu an bakım modundadır.")

def clean_text_for_tts(text: str) -> str:
    cleaned = re.sub(r"```[\s\S]*?```", " Kod bloğu ekranda gösterildi. ", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"[*_#>\[\]()~|]", " ", cleaned)
    cleaned = re.sub(r"https?://\S+", " bağlantı ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()[:2000]

async def text_to_speech_b64(text: str, voice_name: str = "tr-TR-EmelNeural"):
    clean_text = clean_text_for_tts(text)
    if not clean_text:
        return None
    if voice_name not in ALLOWED_VOICES:
        voice_name = "tr-TR-EmelNeural"
    if HAS_EDGE_TTS:
        try:
            comm = edge_tts.Communicate(clean_text, voice=voice_name, rate="+4%")
            buf = BytesIO()
            async for ch in comm.stream():
                if ch["type"] == "audio":
                    buf.write(ch["data"])
            if buf.getvalue():
                return base64.b64encode(buf.getvalue()).decode("utf-8")
        except Exception:
            pass
    if HAS_GTTS:
        try:
            fp = BytesIO()
            gTTS(text=clean_text[:1500], lang="tr").write_to_fp(fp)
            fp.seek(0)
            return base64.b64encode(fp.read()).decode("utf-8")
        except Exception:
            pass
    return None

def enhance_image_prompt(tr_prompt: str) -> str:
    try:
        res = client.chat.completions.create(
            model=FIXED_MODEL,
            messages=[
                {"role": "system", "content": "Translate the user's image description into a concise, vivid English prompt for an AI image generator. Output ONLY the English prompt."},
                {"role": "user", "content": tr_prompt}
            ], stream=False
        )
        en = res.choices[0].message.content.strip().strip('"')
        if en:
            return en
    except Exception:
        pass
    return tr_prompt

def fetch_generated_image(prompt: str, aspect: str = "square"):
    w, h = {"square": (1024, 1024), "landscape": (1024, 640), "portrait": (640, 1024)}.get(aspect, (1024, 1024))
    en_prompt = enhance_image_prompt(prompt)
    url = f"https://image.pollinations.ai/prompt/{quote(en_prompt)}?width={w}&height={h}&nologo=true&seed={random.randint(1, 999999)}"
    resp = requests.get(url, timeout=45, headers={"User-Agent": "VektorAI/1.0"})
    if resp.status_code != 200 or not resp.content:
        raise HTTPException(status_code=502, detail="Görsel servisi yanıt vermiyor.")
    return base64.b64encode(resp.content).decode("utf-8"), resp.headers.get("content-type", "image/jpeg").split(";")[0], en_prompt

def get_client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for") or request.headers.get("cf-connecting-ip")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "Bilinmiyor")

def parse_device(ua: str) -> str:
    if not ua:
        return "Bilinmeyen Cihaz"
    os_name = next((k for k in ["iPhone", "iPad", "Android", "Windows", "Macintosh", "Linux"] if k in ua), "Diğer").replace("Macintosh", "Mac")
    browser = "Edge" if "Edg/" in ua else ("Chrome" if "Chrome/" in ua else ("Safari" if "Safari/" in ua else ("Firefox" if "Firefox/" in ua else "Tarayıcı")))
    return f"{os_name} • {browser}"

def log_visitor(request: Request, event: str, email: str = "", name: str = ""):
    try:
        now_tr = datetime.now(TR_TZ)
        logs = load_store(LOGS_KEY, LOGS_FILE, [])
        logs.insert(0, {
            "time": now_tr.strftime("%d.%m.%Y %H:%M:%S"),
            "date": now_tr.strftime("%Y-%m-%d"),
            "ip": get_client_ip(request),
            "email": email.lower() if email else "Misafir",
            "name": name or ("Misafir" if not email else email.split("@")[0]),
            "event": event,
            "device": parse_device(request.headers.get("user-agent", ""))
        })
        save_store(LOGS_KEY, LOGS_FILE, logs[:500])
    except Exception:
        pass

# --- KULLANICI & TOKEN ---
def hash_password(password: str, salt: str | None = None):
    salt = salt or secrets.token_hex(16)
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex(), salt

def verify_password(password: str, stored_hash: str, salt: str) -> bool:
    return hmac.compare_digest(hash_password(password, salt)[0], stored_hash)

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
    candidate, idx = clean or "Yeni Sohbet", 2
    while candidate in existing_names:
        candidate = f"{clean or 'Yeni Sohbet'} ({idx})"
        idx += 1
    return candidate

def get_or_create_user(email: str, name: str, picture: str = "", auth_provider: str = "google"):
    users = load_store(USERS_KEY, USERS_FILE, {})
    email, today = email.lower().strip(), date.today().isoformat()
    is_root = email in ADMIN_EMAILS
    if email not in users:
        users[email] = {"email": email, "name": name or email.split("@")[0], "picture": picture, "auth_provider": auth_provider, "is_admin": is_root, "is_plus": is_root, "daily_date": today, "daily_used": 0, "created_at": datetime.now(TR_TZ).isoformat()}
    else:
        if name: users[email]["name"] = name
        if picture: users[email]["picture"] = picture
        if is_root: users[email]["is_admin"] = users[email]["is_plus"] = True
        if users[email].get("daily_date") != today:
            users[email]["daily_date"], users[email]["daily_used"] = today, 0
    save_store(USERS_KEY, USERS_FILE, users)
    return users[email]

def public_user_info(user: dict):
    email = user["email"].lower()
    is_root = email in ADMIN_EMAILS
    is_admin = bool(user.get("is_admin", False)) or is_root
    is_plus = bool(user.get("is_plus", False)) or is_admin
    return {"email": user["email"], "name": user["name"], "picture": user.get("picture", ""), "auth_provider": user.get("auth_provider", "email"), "is_admin": is_admin, "is_root_admin": is_root, "is_plus": is_plus, "daily_used": int(user.get("daily_used", 0)), "daily_limit": None if is_plus else FREE_DAILY_LIMIT}

def increment_daily_usage(email: str):
    users = load_store(USERS_KEY, USERS_FILE, {})
    today = date.today().isoformat()
    if email in users:
        if users[email].get("daily_date") != today:
            users[email]["daily_date"], users[email]["daily_used"] = today, 0
        users[email]["daily_used"] += 1
        save_store(USERS_KEY, USERS_FILE, users)
        return users[email]
    return None

def _sign_token(payload: dict, secret: str) -> str:
    raw = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    return f"{raw}.{hmac.new(secret.encode(), raw.encode(), hashlib.sha256).hexdigest()}"

def _verify_token(token: str, secret: str) -> dict:
    raw, sig = token.split(".", 1)
    if not hmac.compare_digest(sig, hmac.new(secret.encode(), raw.encode(), hashlib.sha256).hexdigest()):
        raise ValueError("Geçersiz imza")
    payload = json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)).decode())
    if payload.get("exp", 0) < time.time():
        raise ValueError("Süre doldu")
    return payload

def create_session_token(email: str, remember: bool = True) -> str:
    return _sign_token({"email": email.lower(), "exp": int(time.time()) + (86400 * 30 if remember else 86400)}, SESSION_SECRET)

def get_current_user(authorization: str | None = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Giriş yapmanız gerekiyor.")
    try:
        email = _verify_token(authorization.split(" ", 1)[1].strip(), SESSION_SECRET)["email"]
    except Exception:
        raise HTTPException(status_code=401, detail="Oturum geçersiz. Lütfen tekrar giriş yapın.")
    users = load_store(USERS_KEY, USERS_FILE, {})
    if email not in users:
        raise HTTPException(status_code=401, detail="Kullanıcı bulunamadı.")
    return get_or_create_user(email, users[email].get("name", ""), users[email].get("picture", ""))

def require_analytics_auth(authorization: str | None = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Şifre gerekiyor.")
    try:
        p = _verify_token(authorization.split(" ", 1)[1].strip(), SESSION_SECRET + ":analytics")
        if p.get("scope") != "analytics":
            raise ValueError()
        return True
    except Exception:
        raise HTTPException(status_code=401, detail="Oturum geçersiz.")

def require_plus(user: dict):
    if not public_user_info(user)["is_plus"]:
        raise HTTPException(status_code=403, detail="Bu özellik Vektor Plus üyelerine özeldir.")

def require_admin(user: dict):
    if not public_user_info(user)["is_admin"]:
        raise HTTPException(status_code=403, detail="Bu işlem için yetki gerekiyor.")

# --- MODELLER ---
class GoogleAuthRequest(BaseModel): credential: str; remember: bool = True
class RegisterRequest(BaseModel): name: str; email: str; password: str; remember: bool = True
class LoginRequest(BaseModel): email: str; password: str; remember: bool = True
class AnalyticsLoginRequest(BaseModel): password: str
class PlusCodeRequest(BaseModel): code: str
class PlusPlanRequest(BaseModel): plan: str
class RenameChatRequest(BaseModel): old_name: str; new_name: str
class ImageGenRequest(BaseModel): prompt: str; aspect: str = "square"
class AdminTogglePlusRequest(BaseModel): email: str; is_plus: bool
class AdminToggleAdminRequest(BaseModel): email: str; is_admin: bool
class AdminCreateUserRequest(BaseModel): name: str; email: str; password: str; is_plus: bool = False; is_admin: bool = False
class MaintenanceUpdateRequest(BaseModel): enabled: bool; message: str = DEFAULT_MAINTENANCE_MSG; days: int = 7
class CodeRequest(BaseModel): code: str
class DebugRequest(BaseModel): code: str; error: str
class QuizRequest(BaseModel): topic: str

# --- GİZLİ YÖNETİM PANELİ (SADECE DOĞRULANMIŞ ADMIN'E GİDER) ---
ADMIN_PANEL_HTML = r"""
<div class="scroll-pane">
  <div class="admin-header-row">
    <h3>👑 Yönetici Paneli</h3>
    <div style="display:flex; align-items:center; gap:8px;">
      <span id="adminLastUpdated" style="font-size:11px; color:var(--text-muted);"></span>
      <button class="btn" onclick="loadAdminPanel()">🔄 Yenile</button>
    </div>
  </div>
  <div id="dbStatusBox"></div>
  <div class="admin-card">
    <div style="font-weight:700; font-size:14px;">💾 Veritabanı Yedekleme &amp; Neon'a Taşıma</div>
    <div class="admin-action-bar">
      <button class="btn btn-primary" onclick="downloadBackup()">📥 Yedeği İndir (.json)</button>
      <label class="btn btn-gold" style="cursor:pointer;">📤 Yedek Geri Yükle (.json)<input id="restoreFileInput" type="file" accept=".json" style="display:none;" onchange="restoreBackup(this)" /></label>
    </div>
  </div>
  <div class="admin-card">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
      <span style="font-weight:700; font-size:14px;">🛠️ Bakım Modu (7 Günlük Kalıcı Sayaç)</span>
      <span id="adminMaintStatus" style="font-size:12px; color:var(--text-muted);">Kapalı</span>
    </div>
    <input id="maintMsgInput" class="text-field" type="text" placeholder="Bakım mesajı..." />
    <div class="admin-action-bar">
      <button class="btn btn-gold" onclick="setMaintenance(true)">🛠️ Bakım Modunu Aç (7 Gün)</button>
      <button class="btn btn-danger" onclick="setMaintenance(false)">✅ Bakım Modunu Kapat</button>
    </div>
  </div>
  <div class="stat-row">
    <div class="stat-card"><div>Toplam Kullanıcı</div><div id="statTotalUsers" class="num">0</div></div>
    <div class="stat-card"><div>Plus Üyeler</div><div id="statPlusUsers" class="num">0</div></div>
    <div class="stat-card"><div>Adminler</div><div id="statAdminUsers" class="num">0</div></div>
    <div class="stat-card"><div>Bekleyen Talepler</div><div id="statPendingReqs" class="num">0</div></div>
  </div>
  <div class="admin-card">
    <div style="font-weight:700; font-size:14px;">➕ Yeni Hesap Ekle</div>
    <div class="admin-grid">
      <input id="newAccName" class="text-field" type="text" placeholder="Ad Soyad" />
      <input id="newAccEmail" class="text-field" type="email" placeholder="E-posta adresi" />
      <input id="newAccPass" class="text-field" type="password" placeholder="Şifre (en az 6 karakter)" />
    </div>
    <div class="admin-action-bar">
      <label class="remember-row"><input id="newAccPlus" type="checkbox" /> <span>⚡ Plus olsun</span></label>
      <label class="remember-row" style="margin-left:10px;"><input id="newAccAdmin" type="checkbox" /> <span>👑 Admin olsun</span></label>
      <button class="btn btn-primary" style="margin-left:auto;" onclick="adminCreateUser()">➕ Hesap Ekle</button>
    </div>
  </div>
  <div id="adminActionMsg" style="font-size:13px; min-height:18px;"></div>
  <div id="pendingReqsBox"></div>
  <div class="admin-table-wrap">
    <table class="admin-table">
      <thead><tr><th>Ad</th><th>E-posta</th><th>Yetki / Plan</th><th>Mesaj</th><th>İşlemler</th></tr></thead>
      <tbody id="adminUsersBody"></tbody>
    </table>
  </div>
</div>
"""

ADMIN_PANEL_JS = r"""
window.setAdminMsg = (t, ok=true) => { const e = document.getElementById("adminActionMsg"); if(e){ e.style.color = ok?"#4ade80":"#f87171"; e.textContent = t; } };
window.downloadBackup = async () => {
  try {
    const r = await fetch("/api/admin/backup", { headers: authHeaders() });
    if (!r.ok) { setAdminMsg((await r.json()).detail || "İndirilemedi.", false); return; }
    const u = URL.createObjectURL(await r.blob()), a = document.createElement("a");
    a.href = u; a.download = `vektor-ai-yedek-${new Date().toISOString().slice(0,10)}.json`; a.click(); URL.revokeObjectURL(u);
    setAdminMsg("📥 Yedek indirildi!", true);
  } catch(e){ setAdminMsg("Hata: "+e.message, false); }
};
window.restoreBackup = async (el) => {
  const f = el.files[0]; if(!f) return;
  if(!confirm("Yedek dosyası mevcut verilerin üzerine yazılacak. Devam?")){ el.value=""; return; }
  const fd = new FormData(); fd.append("file", f);
  try {
    const r = await fetch("/api/admin/restore", { method:"POST", headers: authHeaders(), body: fd });
    const d = await r.json(); setAdminMsg(d.message || d.detail || "Başarısız.", r.ok);
    if(r.ok) loadAdminPanel();
  } catch(e){ setAdminMsg("Hata: "+e.message, false); } finally { el.value=""; }
};
window.setMaintenance = async (enabled) => {
  const msg = document.getElementById("maintMsgInput").value.trim();
  const r = await fetch("/api/admin/maintenance", { method:"POST", headers: authHeaders({"Content-Type":"application/json"}), body: JSON.stringify({ enabled, days: 7, message: msg || "Sizlere daha iyi hizmet verebilmek için Vektor AI'ı güncelliyoruz." }) });
  const d = await r.json(); setAdminMsg(d.message || d.detail || "Güncellenemedi.", r.ok);
  if(r.ok && d.maintenance){ maintenanceState = d.maintenance; document.getElementById("adminMaintBanner").classList.toggle("open", Boolean(maintenanceState.enabled)); loadAdminPanel(); }
};
window.loadAdminPanel = async () => {
  try {
    const r = await fetch("/api/admin/overview", { headers: authHeaders() });
    if(!r.ok){ setAdminMsg("Veri alınamadı (HTTP "+r.status+")", false); return; }
    const d = await r.json();
    document.getElementById("adminLastUpdated").textContent = "Otomatik güncel • " + new Date().toLocaleTimeString("tr-TR");
    document.getElementById("dbStatusBox").innerHTML = d.db_connected
      ? `<div class="info-box">🟢 PostgreSQL${d.encrypted ? " + AES şifreleme" : ""} aktif.</div>`
      : `<div class="warn-box">⚠️ DATABASE_URL bağlı değil.</div>`;
    if(d.maintenance){
      maintenanceState = d.maintenance;
      document.getElementById("adminMaintBanner").classList.toggle("open", Boolean(d.maintenance.enabled));
      const s = document.getElementById("adminMaintStatus");
      if(d.maintenance.enabled){ s.style.color="#facc15"; s.textContent=`🛠️ Açık • Kalan: ${Math.floor((d.maintenance.remaining_seconds||0)/86400)}g ${Math.floor(((d.maintenance.remaining_seconds||0)%86400)/3600)}s`; }
      else { s.style.color="#4ade80"; s.textContent="🟢 Kapalı"; }
      const mf = document.getElementById("maintMsgInput"); if(!mf.value) mf.value = d.maintenance.message || "";
    }
    const reqs = Array.isArray(d.pending_requests)?d.pending_requests:[], users = Array.isArray(d.users)?d.users:[];
    const me = (currentUser?.email||"").toLowerCase();
    document.getElementById("statTotalUsers").textContent = d.total_users ?? users.length;
    document.getElementById("statPlusUsers").textContent = d.plus_users ?? 0;
    document.getElementById("statAdminUsers").textContent = d.admin_users ?? 0;
    document.getElementById("statPendingReqs").textContent = reqs.length;
    document.getElementById("pendingReqsBox").innerHTML = reqs.length ? `<div class="info-box"><b>⏳ Bekleyen Plus Talepleri:</b><br/>` + reqs.map(x => { const em = String(x.email||"").replace(/\\/g,"\\\\").replace(/'/g,"\\'"); return `<div style="margin-top:6px;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;"><span>${escHtml(x.name)} (${escHtml(x.email)}) — <b>${escHtml(x.plan)}</b></span><div style="display:flex;gap:6px;"><button class="btn btn-gold" onclick="adminTogglePlus('${em}',true)">⚡ Plus Ver</button><button class="btn btn-danger" onclick="adminTogglePlus('${em}',false)">Reddet</button></div></div>`; }).join("") + `</div>` : "";
    document.getElementById("adminUsersBody").innerHTML = users.length ? users.map(u => {
      const em = String(u.email||"").replace(/\\/g,"\\\\").replace(/'/g,"\\'"), prot = Boolean(u.is_root_admin) || String(u.email||"").toLowerCase()===me;
      const role = u.is_root_admin?"👑 Ana Admin":(u.is_admin?"👑 Admin":(u.is_plus?"⚡ Plus":"Standart"));
      return `<tr><td>${escHtml(u.name||"-")}</td><td>${escHtml(u.email)}</td><td>${role}</td><td>${Number(u.daily_used||0)}</td><td><div class="row-actions">${u.is_plus?`<button class="btn btn-danger" onclick="adminTogglePlus('${em}',false)">🚫 Plus Al</button>`:`<button class="btn btn-gold" onclick="adminTogglePlus('${em}',true)">⚡ Plus Ver</button>`}${prot?"":(u.is_admin?`<button class="btn btn-danger" onclick="adminToggleAdmin('${em}',false)">⬇️ Adminlik Al</button>`:`<button class="btn btn-sky" onclick="adminToggleAdmin('${em}',true)">👑 Adminlik Ver</button>`)}${prot?"":`<button class="btn btn-danger" onclick="adminDeleteUser('${em}')">🗑️ Sil</button>`}</div></td></tr>`;
    }).join("") : `<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:16px;">Liste boş.</td></tr>`;
  } catch(e){ setAdminMsg("Hata: "+e.message, false); }
};
window.adminCreateUser = async () => {
  const r = await fetch("/api/admin/create-user", { method:"POST", headers: authHeaders({"Content-Type":"application/json"}), body: JSON.stringify({ name:document.getElementById("newAccName").value.trim(), email:document.getElementById("newAccEmail").value.trim(), password:document.getElementById("newAccPass").value, is_plus:document.getElementById("newAccPlus").checked, is_admin:document.getElementById("newAccAdmin").checked }) });
  const d = await r.json(); setAdminMsg(d.message||d.detail||"Eklenemedi.", r.ok);
  if(r.ok){ ["newAccName","newAccEmail","newAccPass"].forEach(i=>document.getElementById(i).value=""); ["newAccPlus","newAccAdmin"].forEach(i=>document.getElementById(i).checked=false); loadAdminPanel(); }
};
window.adminTogglePlus = async (email, is_plus) => { const r = await fetch("/api/admin/toggle-plus", { method:"POST", headers: authHeaders({"Content-Type":"application/json"}), body: JSON.stringify({ email, is_plus }) }); const d = await r.json(); setAdminMsg(d.message||d.detail, r.ok); loadAdminPanel(); };
window.adminToggleAdmin = async (email, is_admin) => { const r = await fetch("/api/admin/toggle-admin", { method:"POST", headers: authHeaders({"Content-Type":"application/json"}), body: JSON.stringify({ email, is_admin }) }); const d = await r.json(); setAdminMsg(d.message||d.detail, r.ok); loadAdminPanel(); };
window.adminDeleteUser = async (email) => { if(!confirm(email+" silinsin mi?")) return; const r = await fetch(`/api/admin/users/${encodeURIComponent(email)}`, { method:"DELETE", headers: authHeaders() }); const d = await r.json(); setAdminMsg(d.message||d.detail, r.ok); loadAdminPanel(); };
"""

# --- SAYFALAR, SEO VE PWA ---
@app.get("/", response_class=HTMLResponse)
def serve_home(request: Request):
    log_visitor(request, "Site Açılışı")
    p = os.path.join("static", "index.html")
    if not os.path.exists(p):
        return HTMLResponse("<h3>static/index.html bulunamadı.</h3>", status_code=404)
    with open(p, "r", encoding="utf-8") as f:
        return HTMLResponse(pack_protected_html(f.read()))

@app.get("/robots.txt")
def serve_robots():
    return Response("User-agent: *\nAllow: /\nDisallow: /api/\nDisallow: /takip\nSitemap: https://eymenkenan.com.tr/sitemap.xml\n", media_type="text/plain")

@app.get("/sitemap.xml")
def serve_sitemap():
    return Response(f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>https://eymenkenan.com.tr/</loc><lastmod>{datetime.now(TR_TZ).strftime("%Y-%m-%d")}</lastmod><changefreq>weekly</changefreq><priority>1.0</priority></url></urlset>', media_type="application/xml")

@app.get("/takip", response_class=HTMLResponse)
def serve_analytics_page():
    p = os.path.join("static", "takip.html")
    if not os.path.exists(p):
        return HTMLResponse("<h3>Bulunamadı.</h3>", status_code=404)
    with open(p, "r", encoding="utf-8") as f:
        return HTMLResponse(pack_protected_html(f.read()))

@app.get("/manifest.json")
def serve_manifest():
    return FileResponse(os.path.join("static", "manifest.json"), media_type="application/manifest+json")

@app.get("/sw.js")
def serve_sw():
    return FileResponse(os.path.join("static", "sw.js"), media_type="application/javascript", headers={"Service-Worker-Allowed": "/"})

@app.get("/api/config")
def get_config():
    return {"app_name": APP_NAME, "google_client_id": GOOGLE_CLIENT_ID, "has_edge_tts": HAS_EDGE_TTS, "has_gtts": HAS_GTTS, "free_daily_limit": FREE_DAILY_LIMIT, "maintenance": get_maintenance_state(), "pricing": {"monthly": PLUS_PRICE_MONTHLY, "yearly": PLUS_PRICE_YEARLY, "payment_url": PLUS_PAYMENT_URL}}

# --- ANALYTICS ---
@app.post("/api/analytics/login")
def analytics_login(req: AnalyticsLoginRequest):
    if not hmac.compare_digest(req.password, ANALYTICS_PASSWORD):
        raise HTTPException(status_code=401, detail="Şifre hatalı.")
    return {"token": _sign_token({"scope": "analytics", "exp": int(time.time()) + 86400 * 7}, SESSION_SECRET + ":analytics")}

@app.get("/api/analytics/logs")
def analytics_logs(_: bool = Depends(require_analytics_auth)):
    logs = load_store(LOGS_KEY, LOGS_FILE, [])
    today_str = datetime.now(TR_TZ).strftime("%Y-%m-%d")
    return {"db_connected": USE_DB, "total_events": len(logs), "unique_ips": len({i.get("ip") for i in logs if i.get("ip")}), "today_visits": sum(1 for i in logs if i.get("date") == today_str), "unique_users": len({i.get("email") for i in logs if i.get("email") and i.get("email") != "Misafir"}), "logs": logs}

@app.delete("/api/analytics/logs")
def analytics_clear_logs(_: bool = Depends(require_analytics_auth)):
    save_store(LOGS_KEY, LOGS_FILE, [])
    return {"message": "Temizlendi."}

# --- AUTH ---
@app.post("/api/auth/register")
def auth_register(req: RegisterRequest, request: Request):
    email, name = req.email.strip().lower(), req.name.strip()
    if not name: raise HTTPException(status_code=400, detail="Ad Soyad boş olamaz.")
    if not is_valid_email(email): raise HTTPException(status_code=400, detail="Geçerli bir e-posta girin.")
    if len(req.password) < 6: raise HTTPException(status_code=400, detail="Şifre en az 6 karakter olmalı.")
    users = load_store(USERS_KEY, USERS_FILE, {})
    if email in users: raise HTTPException(status_code=400, detail="Bu e-posta zaten kayıtlı.")
    pw_hash, salt = hash_password(req.password)
    is_admin = email in ADMIN_EMAILS
    users[email] = {"email": email, "name": name, "picture": "", "auth_provider": "email", "password_hash": pw_hash, "password_salt": salt, "is_admin": is_admin, "is_plus": is_admin, "daily_date": date.today().isoformat(), "daily_used": 0, "created_at": datetime.now(TR_TZ).isoformat()}
    save_store(USERS_KEY, USERS_FILE, users)
    log_visitor(request, "Kayıt Olundu", email, name)
    return {"token": create_session_token(email, req.remember), "user": public_user_info(users[email])}

@app.post("/api/auth/login")
def auth_login(req: LoginRequest, request: Request):
    email = req.email.strip().lower()
    users = load_store(USERS_KEY, USERS_FILE, {})
    if email not in users: raise HTTPException(status_code=401, detail="Kayıtlı hesap bulunamadı.")
    u = users[email]
    if u.get("auth_provider") == "google" and not u.get("password_hash"):
        raise HTTPException(status_code=400, detail="Google ile Giriş Yap butonunu kullanın.")
    if not verify_password(req.password, u.get("password_hash", ""), u.get("password_salt", "")):
        raise HTTPException(status_code=401, detail="E-posta veya şifre hatalı.")
    u = get_or_create_user(email, u.get("name", ""), u.get("picture", ""), u.get("auth_provider", "email"))
    log_visitor(request, "Giriş Yapıldı", u["email"], u["name"])
    return {"token": create_session_token(email, req.remember), "user": public_user_info(u)}

@app.post("/api/auth/google")
def auth_google(req: GoogleAuthRequest, request: Request):
    if not GOOGLE_CLIENT_ID or not HAS_GOOGLE_AUTH:
        raise HTTPException(status_code=500, detail="Google girişi yapılandırılmadı.")
    try:
        info = id_token.verify_oauth2_token(req.credential, google_requests.Request(), GOOGLE_CLIENT_ID)
        email = info.get("email")
        if not email: raise ValueError("E-posta alınamadı.")
        u = get_or_create_user(email, info.get("name", email.split("@")[0]), info.get("picture", ""), "google")
        log_visitor(request, "Google Girişi", u["email"], u["name"])
        return {"token": create_session_token(u["email"], req.remember), "user": public_user_info(u)}
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Google doğrulama başarısız: {e}")

@app.get("/api/me")
def get_me(user: dict = Depends(get_current_user)):
    return {"user": public_user_info(user), "maintenance": get_maintenance_state()}

# --- PLUS ---
@app.post("/api/plus/activate")
def activate_plus(req: PlusCodeRequest, user: dict = Depends(get_current_user)):
    if req.code.strip().upper() not in PLUS_CODES:
        raise HTTPException(status_code=400, detail="Geçersiz aktivasyon kodu.")
    users = load_store(USERS_KEY, USERS_FILE, {})
    users[user["email"]]["is_plus"] = True
    save_store(USERS_KEY, USERS_FILE, users)
    return {"message": "Vektor Plus aktif edildi!", "user": public_user_info(users[user["email"]])}

@app.post("/api/plus/request")
def request_plus(req: PlusPlanRequest, user: dict = Depends(get_current_user)):
    reqs = [r for r in load_store(REQUESTS_KEY, REQUESTS_FILE, []) if r.get("email") != user["email"]]
    reqs.append({"email": user["email"], "name": user["name"], "plan": req.plan, "status": "pending", "created_at": datetime.now(TR_TZ).strftime("%d.%m.%Y %H:%M")})
    save_store(REQUESTS_KEY, REQUESTS_FILE, reqs)
    return {"message": f"{req.plan} talebiniz alındı!"}

# --- ADMIN API ---
@app.get("/api/admin/ui")
def admin_ui(user: dict = Depends(get_current_user)):
    require_admin(user)
    return {"html": ADMIN_PANEL_HTML, "js": ADMIN_PANEL_JS}

@app.get("/api/admin/overview")
def admin_overview(user: dict = Depends(get_current_user)):
    require_admin(user)
    users = load_store(USERS_KEY, USERS_FILE, {})
    reqs = load_store(REQUESTS_KEY, REQUESTS_FILE, [])
    ul = [public_user_info(u) for u in users.values()]
    return {"db_connected": USE_DB, "encrypted": bool(FERNET_CIPHER), "maintenance": get_maintenance_state(), "total_users": len(ul), "plus_users": sum(1 for u in ul if u["is_plus"]), "admin_users": sum(1 for u in ul if u["is_admin"]), "pending_requests": [r for r in reqs if r.get("status") == "pending"], "users": sorted(ul, key=lambda x: (not x["is_admin"], not x["is_plus"], x["email"]))}

@app.get("/api/admin/backup")
def admin_download_backup(user: dict = Depends(get_current_user)):
    require_admin(user)
    payload = {"app": APP_NAME, "exported_at": datetime.now(TR_TZ).isoformat(), "users": load_store(USERS_KEY, USERS_FILE, {}), "user_chats": load_store(CHATS_KEY, CHATS_FILE, {}), "plus_requests": load_store(REQUESTS_KEY, REQUESTS_FILE, []), "visitor_logs": load_store(LOGS_KEY, LOGS_FILE, []), "app_settings": load_store(SETTINGS_KEY, SETTINGS_FILE, {})}
    return Response(json.dumps(payload, ensure_ascii=False, indent=2), media_type="application/json", headers={"Content-Disposition": f'attachment; filename="vektor-ai-yedek-{datetime.now(TR_TZ).strftime("%Y-%m-%d")}.json"'})

@app.post("/api/admin/restore")
async def admin_restore_backup(file: UploadFile = File(...), user: dict = Depends(get_current_user)):
    require_admin(user)
    try:
        payload = json.loads((await file.read()).decode("utf-8"))
        if not isinstance(payload, dict): raise ValueError("Geçersiz format.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Okunamadı: {e}")
    parts = []
    for key, fpath, typ, label in [(USERS_KEY, USERS_FILE, dict, "kullanıcı"), (CHATS_KEY, CHATS_FILE, dict, "sohbet"), (REQUESTS_KEY, REQUESTS_FILE, list, "talep"), (LOGS_KEY, LOGS_FILE, list, "IP kaydı"), (SETTINGS_KEY, SETTINGS_FILE, dict, "ayar")]:
        if isinstance(payload.get(key), typ):
            save_store(key, fpath, payload[key])
            parts.append(f"{len(payload[key])} {label}")
    if not parts: raise HTTPException(status_code=400, detail="Geçerli veri yok.")
    return {"message": "✅ Şifreli geri yüklendi: " + ", ".join(parts)}

@app.post("/api/admin/maintenance")
def admin_update_maintenance(req: MaintenanceUpdateRequest, user: dict = Depends(get_current_user)):
    require_admin(user)
    settings = load_store(SETTINGS_KEY, SETTINGS_FILE, {})
    days = max(1, min(365, int(req.days or 7)))
    settings["maintenance"] = {"enabled": req.enabled, "end_timestamp": int(time.time()) + days * 86400 if req.enabled else 0, "message": (req.message or DEFAULT_MAINTENANCE_MSG).strip()}
    save_store(SETTINGS_KEY, SETTINGS_FILE, settings)
    return {"message": "🛠️ Bakım açıldı." if req.enabled else "✅ Bakım kapatıldı.", "maintenance": get_maintenance_state()}

@app.post("/api/admin/toggle-plus")
def admin_toggle_plus(req: AdminTogglePlusRequest, user: dict = Depends(get_current_user)):
    require_admin(user)
    t = req.email.strip().lower()
    users = load_store(USERS_KEY, USERS_FILE, {})
    if t not in users: raise HTTPException(status_code=404, detail="Kullanıcı bulunamadı.")
    users[t]["is_plus"] = req.is_plus
    save_store(USERS_KEY, USERS_FILE, users)
    reqs = load_store(REQUESTS_KEY, REQUESTS_FILE, [])
    for r in reqs:
        if r.get("email") == t: r["status"] = "approved" if req.is_plus else "revoked"
    save_store(REQUESTS_KEY, REQUESTS_FILE, reqs)
    return {"message": f"{t} güncellendi."}

@app.post("/api/admin/toggle-admin")
def admin_toggle_admin(req: AdminToggleAdminRequest, user: dict = Depends(get_current_user)):
    require_admin(user)
    t = req.email.strip().lower()
    users = load_store(USERS_KEY, USERS_FILE, {})
    if t not in users: raise HTTPException(status_code=404, detail="Kullanıcı bulunamadı.")
    if not req.is_admin and (t in ADMIN_EMAILS or t == user["email"].lower()):
        raise HTTPException(status_code=400, detail="Bu yetki alınamaz.")
    users[t]["is_admin"] = req.is_admin
    if req.is_admin: users[t]["is_plus"] = True
    save_store(USERS_KEY, USERS_FILE, users)
    return {"message": f"{t} güncellendi."}

@app.post("/api/admin/create-user")
def admin_create_user(req: AdminCreateUserRequest, user: dict = Depends(get_current_user)):
    require_admin(user)
    email, name = req.email.strip().lower(), req.name.strip()
    if not name or not is_valid_email(email) or len(req.password) < 6:
        raise HTTPException(status_code=400, detail="Bilgileri kontrol edin.")
    users = load_store(USERS_KEY, USERS_FILE, {})
    if email in users: raise HTTPException(status_code=400, detail="Zaten kayıtlı.")
    pw_hash, salt = hash_password(req.password)
    is_admin = req.is_admin or email in ADMIN_EMAILS
    users[email] = {"email": email, "name": name, "picture": "", "auth_provider": "email", "password_hash": pw_hash, "password_salt": salt, "is_admin": is_admin, "is_plus": req.is_plus or is_admin, "daily_date": date.today().isoformat(), "daily_used": 0, "created_at": datetime.now(TR_TZ).isoformat()}
    save_store(USERS_KEY, USERS_FILE, users)
    return {"message": f"{email} oluşturuldu."}

@app.delete("/api/admin/users/{email}")
def admin_delete_user(email: str, user: dict = Depends(get_current_user)):
    require_admin(user)
    t = email.strip().lower()
    if t in ADMIN_EMAILS or t == user["email"].lower():
        raise HTTPException(status_code=400, detail="Bu hesap silinemez.")
    users = load_store(USERS_KEY, USERS_FILE, {})
    if t not in users: raise HTTPException(status_code=404, detail="Bulunamadı.")
    del users[t]; save_store(USERS_KEY, USERS_FILE, users)
    ac = load_store(CHATS_KEY, CHATS_FILE, {})
    if t in ac: del ac[t]; save_store(CHATS_KEY, CHATS_FILE, ac)
    save_store(REQUESTS_KEY, REQUESTS_FILE, [r for r in load_store(REQUESTS_KEY, REQUESTS_FILE, []) if r.get("email") != t])
    return {"message": f"{t} silindi."}

# --- SOHBETLER & AI ---
@app.get("/api/chats")
def get_chats(user: dict = Depends(get_current_user)):
    _, uc = get_user_chats(user["email"])
    return {"chats": uc, "user": public_user_info(user)}

@app.post("/api/chats/new")
def create_chat(user: dict = Depends(get_current_user)):
    ad, uc = get_user_chats(user["email"])
    i = 1
    while f"Sohbet {i}" in uc: i += 1
    uc[f"Sohbet {i}"] = []
    ad[user["email"]] = uc; save_store(CHATS_KEY, CHATS_FILE, ad)
    return {"new_chat": f"Sohbet {i}", "chats": uc}

@app.put("/api/chats/rename")
def rename_chat(req: RenameChatRequest, user: dict = Depends(get_current_user)):
    old_n, new_n = req.old_name.strip(), re.sub(r"\s+", " ", req.new_name).strip()[:60]
    ad, uc = get_user_chats(user["email"])
    if not new_n or old_n not in uc: raise HTTPException(status_code=400, detail="Geçersiz ad.")
    if new_n != old_n and new_n in uc: raise HTTPException(status_code=400, detail="Bu isim zaten var.")
    nd = {(new_n if k == old_n else k): v for k, v in uc.items()}
    ad[user["email"]] = nd; save_store(CHATS_KEY, CHATS_FILE, ad)
    return {"chats": nd, "active_chat": new_n}

@app.delete("/api/chats/{chat_name}")
def delete_chat(chat_name: str, user: dict = Depends(get_current_user)):
    ad, uc = get_user_chats(user["email"])
    if chat_name not in uc: raise HTTPException(status_code=404, detail="Bulunamadı.")
    if len(uc) > 1: del uc[chat_name]
    else: uc[chat_name] = []
    ad[user["email"]] = uc; save_store(CHATS_KEY, CHATS_FILE, ad)
    return {"chats": uc, "active_chat": list(uc.keys())[0]}

@app.get("/api/chats/{chat_name}/export")
def export_chat(chat_name: str, user: dict = Depends(get_current_user)):
    require_plus(user)
    _, uc = get_user_chats(user["email"])
    lines = [f"# {APP_NAME} — {chat_name}", f"Tarih: {datetime.now(TR_TZ).strftime('%d.%m.%Y %H:%M')}", ""]
    for m in uc.get(chat_name, []):
        lines += [f"### {user['name'] if m['role']=='user' else APP_NAME}", m["content"]]
        if m.get("sources"): lines += ["**Kaynaklar:**"] + [f"- [{s.get('title',s.get('url',''))}]({s.get('url','')})" for s in m["sources"]]
        if m.get("meta"): lines.append(f"*{m['meta']}*")
        lines.append("")
    return Response("\n".join(lines), media_type="text/markdown", headers={"Content-Disposition": f'attachment; filename="{chat_name.lower().replace(" ","_")}.md"'})

@app.post("/api/image/generate")
def generate_image_endpoint(req: ImageGenRequest, request: Request, user: dict = Depends(get_current_user)):
    check_maintenance_for_user(user); require_plus(user)
    if not req.prompt.strip(): raise HTTPException(status_code=400, detail="Tarif yazın.")
    b64, mime, en = fetch_generated_image(req.prompt.strip(), req.aspect)
    log_visitor(request, "Görsel Üretildi", user["email"], user["name"])
    return {"image_b64": b64, "mime": mime, "enhanced_prompt": en}

@app.post("/api/stt")
async def speech_to_text(audio: UploadFile = File(...), user: dict = Depends(get_current_user)):
    check_maintenance_for_user(user); require_plus(user)
    t = client.audio.transcriptions.create(file=(audio.filename or "ses.webm", await audio.read()), model=STT_MODEL, language="tr")
    return {"text": t.text.strip()}

@app.post("/api/chat")
async def chat_endpoint(request: Request, chat_name: str = Form(...), prompt: str = Form(...), persona: str = Form("Genel Asistan"), voice_reply: bool = Form(True), voice_name: str = Form("tr-TR-EmelNeural"), file: UploadFile | None = File(None), image: UploadFile | None = File(None), user: dict = Depends(get_current_user)):
    check_maintenance_for_user(user)
    info = public_user_info(user)
    if not info["is_plus"] and info["daily_used"] >= FREE_DAILY_LIMIT:
        raise HTTPException(status_code=429, detail=f"Günlük {FREE_DAILY_LIMIT} mesaj hakkınız doldu.")
    has_img = image is not None and bool(image.filename)
    if has_img: require_plus(user)

    ad, uc = get_user_chats(user["email"])
    uc.setdefault(chat_name, [])
    is_first = len(uc[chat_name]) == 0
    parts, fctx, wctx, wsrc = [], "", "", []

    if file is not None and file.filename:
        ft = (await file.read()).decode("utf-8", errors="replace")[:12000]
        fctx = f"\n\n[Dosya: {file.filename}]\n```\n{ft}\n```"
        parts.append(f"📎 {file.filename}")

    img_b64, img_mime = None, None
    if has_img:
        img_b64 = base64.b64encode(await image.read()).decode("utf-8")
        img_mime = image.content_type or "image/jpeg"
        parts.append(f"🖼️ {image.filename}")

    cp = prompt.strip()
    display_prompt = f"{' | '.join(parts)} — {cp}" if parts else cp

    if not has_img and should_auto_search(cp):
        q = cp[5:].strip() if cp.lower().startswith("/ara ") else cp
        found = live_web_search(q, 5)
        if found:
            wsrc = [{"title": r["title"], "url": r["url"]} for r in found]
            wctx = f"\n\n[Canlı Web — {datetime.now(TR_TZ).strftime('%d.%m.%Y %H:%M')} TSİ]\n" + "\n".join(f"{i}. {r['title']} ({r['url']})\n   {r['snippet']}" for i, r in enumerate(found, 1)) + "\nGüncel sonuçlara göre Türkçe yanıtla."

    llm_p = (cp[5:].strip() if cp.lower().startswith("/ara ") else cp) + fctx + wctx
    uc[chat_name].append({"role": "user", "content": display_prompt})

    try:
        t0 = time.time()
        hist = [{"role": m["role"], "content": m["content"]} for m in uc[chat_name][:-1]]
        sys_p = {"role": "system", "content": PERSONA_PROMPTS.get(persona, PERSONA_PROMPTS["Genel Asistan"])}
        if img_b64:
            model = VISION_MODEL
            umsg = {"role": "user", "content": [{"type": "text", "text": llm_p}, {"type": "image_url", "image_url": {"url": f"data:{img_mime};base64,{img_b64}"}}]}
        else:
            model = FIXED_MODEL
            umsg = {"role": "user", "content": llm_p}

        reply = client.chat.completions.create(model=model, messages=[sys_p] + hist + [umsg], stream=False).choices[0].message.content
        meta = f"⏱️ {round(time.time()-t0, 2)}s | {model}" + (" | 🌐 Canlı Web" if wsrc else "")
        entry = {"role": "assistant", "content": reply, "meta": meta}
        if wsrc: entry["sources"] = wsrc
        uc[chat_name].append(entry)

        final_name = chat_name
        if is_first and re.match(r"^Sohbet \d+$", chat_name):
            auto = make_unique_chat_title(set(uc.keys()), cp)
            uc = {(auto if k == chat_name else k): v for k, v in uc.items()}
            final_name = auto

        ad[user["email"]] = uc; save_store(CHATS_KEY, CHATS_FILE, ad)
        upd = increment_daily_usage(user["email"]) or user
        log_visitor(request, "Sohbet (Web)" if wsrc else "Sohbet Mesajı", user["email"], user["name"])
        audio = await text_to_speech_b64(reply, voice_name) if (voice_reply and info["is_plus"]) else None
        return {"reply": reply, "meta": meta, "sources": wsrc, "audio_b64": audio, "active_chat": final_name, "chats": uc, "user": public_user_info(upd)}
    except Exception as e:
        uc[chat_name].pop()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/run-python")
def run_python(req: CodeRequest, user: dict = Depends(get_current_user)):
    check_maintenance_for_user(user)
    old, out = sys.stdout, io.StringIO()
    sys.stdout = out
    try:
        exec(req.code, {})
        return {"success": True, "output": out.getvalue()}
    except Exception as err:
        return {"success": False, "error": f"{type(err).__name__}: {err}"}
    finally:
        sys.stdout = old

@app.post("/api/debug-python")
def debug_python(req: DebugRequest, user: dict = Depends(get_current_user)):
    check_maintenance_for_user(user); require_plus(user)
    res = client.chat.completions.create(model=FIXED_MODEL, messages=[{"role": "system", "content": "Türkçe, net Python eğitmenisin."}, {"role": "user", "content": f"Kod:\n```python\n{req.code}\n```\nHata: `{req.error}`"}], stream=False)
    return {"solution": res.choices[0].message.content}

@app.post("/api/quiz")
def generate_quiz(req: QuizRequest, user: dict = Depends(get_current_user)):
    check_maintenance_for_user(user); require_plus(user)
    raw = client.chat.completions.create(model=FIXED_MODEL, messages=[{"role": "system", "content": "Sadece geçerli JSON döndür."}, {"role": "user", "content": f"'{req.topic}' konusuyla ilgili 5 Türkçe çoktan seçmeli soru üret. Sadece JSON: [{{\"question\":\"...\",\"options\":[\"A\",\"B\",\"C\",\"D\"],\"answer\":\"...\"}}]"}], stream=False).choices[0].message.content.strip()
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    return {"questions": json.loads(m.group(0) if m else raw)[:5]}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))