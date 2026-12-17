import os
import io
import sys
import re
import time
import json
import hmac
import base64
import hashlib
from io import BytesIO
from datetime import datetime, date
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, Header
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from groq import Groq
import uvicorn

try:
    from google.oauth2 import id_token
    from google.auth.transport import requests as google_requests
    HAS_GOOGLE_AUTH = True
except ImportError:
    HAS_GOOGLE_AUTH = False

try:
    from gtts import gTTS
    HAS_GTTS = True
except ImportError:
    HAS_GTTS = False

load_dotenv()

APP_NAME = "Vektor AI"
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise RuntimeError("GROQ_API_KEY bulunamadı! .env veya Render ortam değişkenlerini kontrol et.")

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "").strip()
SESSION_SECRET = os.getenv("SESSION_SECRET", hashlib.sha256(api_key.encode()).hexdigest())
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

client = Groq(api_key=api_key)

CHATS_FILE = "user_chats.json"
USERS_FILE = "users.json"
FIXED_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = "qwen/qwen3.8-27b"
STT_MODEL = "whisper-large-v3-turbo"

PERSONA_PROMPTS = {
    "Genel Asistan": f"Sen {APP_NAME} adlı profesyonel yapay zeka asistanısın. Türkçe, net, çözüm odaklı ve anlaşılır yanıtlar ver.",
    "Matematik Hocası": "Sen sabırlı ama disiplinli bir matematik öğretmenisin. Adım adım, anlaşılır şekilde anlat.",
    "Kodlama Rehberi": "Sen deneyimli bir Python ve yazılım öğretmenisin. Temiz kod örnekleri ver.",
    "Siber Güvenlik Uzmanı": "Sen bir siber güvenlik uzmanısın. Güvenlik kurallarını ve iyi uygulamaları öğret."
}

app = FastAPI(title=APP_NAME)
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


# --- DOSYA YARDIMCILARI ---
def load_json(path, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
                if isinstance(data, type(default)):
                    return data
            except Exception:
                pass
    return default


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def load_all_chats():
    data = load_json(CHATS_FILE, {})
    return data


def get_user_chats(email: str):
    all_data = load_all_chats()
    if email not in all_data or not isinstance(all_data[email], dict):
        all_data[email] = {"Sohbet 1": []}
        save_json(CHATS_FILE, all_data)
    elif not all_data[email]:
        all_data[email] = {"Sohbet 1": []}
        save_json(CHATS_FILE, all_data)
    return all_data, all_data[email]


def get_or_create_user(email: str, name: str, picture: str = ""):
    users = load_json(USERS_FILE, {})
    email = email.lower()
    today = date.today().isoformat()

    if email not in users:
        users[email] = {
            "email": email,
            "name": name or email.split("@")[0],
            "picture": picture,
            "is_plus": email in ADMIN_EMAILS,
            "daily_date": today,
            "daily_used": 0,
            "created_at": datetime.now().isoformat()
        }
    else:
        users[email]["name"] = name or users[email].get("name", email.split("@")[0])
        if picture:
            users[email]["picture"] = picture
        if email in ADMIN_EMAILS:
            users[email]["is_plus"] = True
        if users[email].get("daily_date") != today:
            users[email]["daily_date"] = today
            users[email]["daily_used"] = 0

    save_json(USERS_FILE, users)
    return users[email]


def public_user_info(user: dict):
    return {
        "email": user["email"],
        "name": user["name"],
        "picture": user.get("picture", ""),
        "is_plus": bool(user.get("is_plus", False)),
        "daily_used": int(user.get("daily_used", 0)),
        "daily_limit": None if user.get("is_plus") else FREE_DAILY_LIMIT
    }


def increment_daily_usage(email: str):
    users = load_json(USERS_FILE, {})
    today = date.today().isoformat()
    if email in users:
        if users[email].get("daily_date") != today:
            users[email]["daily_date"] = today
            users[email]["daily_used"] = 0
        users[email]["daily_used"] += 1
        save_json(USERS_FILE, users)
        return users[email]
    return None


# --- OTURUM TOKEN (HMAC) ---
def create_session_token(email: str) -> str:
    payload = {
        "email": email.lower(),
        "exp": int(time.time()) + 60 * 60 * 24 * 30  # 30 gün
    }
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


def get_current_user(authorization: str | None = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Giriş yapmanız gerekiyor.")
    token = authorization.split(" ", 1)[1].strip()
    email = verify_session_token(token)
    users = load_json(USERS_FILE, {})
    if email not in users:
        raise HTTPException(status_code=401, detail="Kullanıcı bulunamadı.")
    # Günlük sayaç yenileme
    return get_or_create_user(email, users[email].get("name", ""), users[email].get("picture", ""))


def require_plus(user: dict):
    if not user.get("is_plus"):
        raise HTTPException(
            status_code=403,
            detail="Bu özellik Vektor Plus üyelerine özeldir. Sol menüden Plus kodunuzu girerek aktif edebilirsiniz."
        )


def text_to_speech_b64(text: str):
    if not HAS_GTTS:
        return None
    clean_text = re.sub(r"[`*_#>\[\]()]", " ", text)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    if not clean_text:
        return None
    fp = BytesIO()
    tts = gTTS(text=clean_text[:1500], lang="tr")
    tts.write_to_fp(fp)
    fp.seek(0)
    return base64.b64encode(fp.read()).decode("utf-8")


# --- MODELLER ---
class GoogleAuthRequest(BaseModel):
    credential: str


class PlusCodeRequest(BaseModel):
    code: str


class CodeRequest(BaseModel):
    code: str


class DebugRequest(BaseModel):
    code: str
    error: str


class QuizRequest(BaseModel):
    topic: str


# --- SAYFA & KONFİG ---
@app.get("/", response_class=HTMLResponse)
def serve_home():
    index_path = os.path.join("static", "index.html")
    if not os.path.exists(index_path):
        return HTMLResponse("<h3>static/index.html bulunamadı.</h3>", status_code=404)
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/api/config")
def get_config():
    return {
        "app_name": APP_NAME,
        "google_client_id": GOOGLE_CLIENT_ID,
        "has_gtts": HAS_GTTS,
        "free_daily_limit": FREE_DAILY_LIMIT,
        "demo_enabled": not bool(GOOGLE_CLIENT_ID)
    }


# --- KİMLİK DOĞRULAMA ---
@app.post("/api/auth/google")
def auth_google(req: GoogleAuthRequest):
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
        user = get_or_create_user(email, name, picture)
        token = create_session_token(user["email"])
        return {"token": token, "user": public_user_info(user)}
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Google doğrulama başarısız: {e}")


@app.post("/api/auth/demo")
def auth_demo():
    if GOOGLE_CLIENT_ID:
        raise HTTPException(status_code=403, detail="Google ile giriş aktif olduğu için test girişi kapalı.")
    user = get_or_create_user("demo@vektor.local", "Demo Kullanıcı", "")
    token = create_session_token(user["email"])
    return {"token": token, "user": public_user_info(user)}


@app.get("/api/me")
def get_me(user: dict = Depends(get_current_user)):
    return {"user": public_user_info(user)}


@app.post("/api/plus/activate")
def activate_plus(req: PlusCodeRequest, user: dict = Depends(get_current_user)):
    code = req.code.strip().upper()
    if code not in PLUS_CODES:
        raise HTTPException(status_code=400, detail="Geçersiz Plus aktivasyon kodu.")
    users = load_json(USERS_FILE, {})
    users[user["email"]]["is_plus"] = True
    save_json(USERS_FILE, users)
    return {"message": "Tebrikler! Vektor Plus üyeliğiniz aktif edildi.", "user": public_user_info(users[user["email"]])}


# --- SOHBETLER ---
@app.get("/api/chats")
def get_chats(user: dict = Depends(get_current_user)):
    _, user_chats = get_user_chats(user["email"])
    return {"chats": user_chats, "has_gtts": HAS_GTTS, "user": public_user_info(user)}


@app.post("/api/chats/new")
def create_chat(user: dict = Depends(get_current_user)):
    all_data, user_chats = get_user_chats(user["email"])
    idx = 1
    while f"Sohbet {idx}" in user_chats:
        idx += 1
    new_name = f"Sohbet {idx}"
    user_chats[new_name] = []
    all_data[user["email"]] = user_chats
    save_json(CHATS_FILE, all_data)
    return {"new_chat": new_name, "chats": user_chats}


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
    save_json(CHATS_FILE, all_data)
    return {"chats": user_chats, "active_chat": list(user_chats.keys())[0]}


@app.get("/api/chats/{chat_name}/export")
def export_chat(chat_name: str, user: dict = Depends(get_current_user)):
    require_plus(user)
    _, user_chats = get_user_chats(user["email"])
    messages = user_chats.get(chat_name, [])
    lines = [f"# {APP_NAME} — {chat_name}", f"Tarih: {datetime.now().strftime('%d.%m.%Y %H:%M')}", ""]
    for m in messages:
        role_label = user["name"] if m["role"] == "user" else APP_NAME
        lines.append(f"### {role_label}")
        lines.append(m["content"])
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


# --- SES, SOHBET, PYTHON, QUIZ ---
@app.post("/api/stt")
async def speech_to_text(audio: UploadFile = File(...), user: dict = Depends(get_current_user)):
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
    chat_name: str = Form(...),
    prompt: str = Form(...),
    persona: str = Form("Genel Asistan"),
    voice_reply: bool = Form(True),
    file: UploadFile | None = File(None),
    image: UploadFile | None = File(None),
    user: dict = Depends(get_current_user),
):
    if not user.get("is_plus") and user.get("daily_used", 0) >= FREE_DAILY_LIMIT:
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

    display_parts = []
    file_context = ""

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

    display_prompt = f"{' | '.join(display_parts)} — {prompt}" if display_parts else prompt
    llm_prompt = prompt + file_context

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
        meta_text = f"⏱️ {elapsed}s | {active_model}"

        user_chats[chat_name].append({"role": "assistant", "content": reply, "meta": meta_text})
        all_data[user["email"]] = user_chats
        save_json(CHATS_FILE, all_data)

        updated_user = increment_daily_usage(user["email"]) or user
        audio_b64 = text_to_speech_b64(reply) if (voice_reply and user.get("is_plus")) else None

        return {
            "user_display": display_prompt,
            "reply": reply,
            "meta": meta_text,
            "audio_b64": audio_b64,
            "user": public_user_info(updated_user)
        }
    except Exception as e:
        user_chats[chat_name].pop()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/run-python")
def run_python(req: CodeRequest, user: dict = Depends(get_current_user)):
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