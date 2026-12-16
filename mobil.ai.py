import os
import io
import sys
import re
import time
import json
import base64
from io import BytesIO
from datetime import datetime
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from groq import Groq
import uvicorn

try:
    from gtts import gTTS
    HAS_GTTS = True
except ImportError:
    HAS_GTTS = False

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise RuntimeError("GROQ_API_KEY bulunamadı! .env veya ortam değişkenlerini kontrol et.")

client = Groq(api_key=api_key)

CHATS_FILE = "user_chats.json"
FIXED_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
STT_MODEL = "whisper-large-v3-turbo"

PERSONA_PROMPTS = {
    "Genel Asistan": "Sen NovaLab adlı kişisel yapay zeka asistanısın. Türkçe, net ve samimi ama sert yanıtlar ver.",
    "Matematik Hocası": "Sen sabırlı ama bir o kadar sinirli bir matematik öğretmenisin. Adım adım anlat.",
    "Kodlama Rehberi": "Sen bir Python ve yazılım öğretmenisin. Kod örnekleri ver.",
    "Siber Güvenlik Uzmanı": "Sen siber güvenlik uzmanısın. Güvenlik kurallarını öğret."
}

app = FastAPI(title="NovaLab AI")
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


def load_chats():
    if os.path.exists(CHATS_FILE):
        with open(CHATS_FILE, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
                if isinstance(data, dict):
                    if "default_user" in data:
                        if "Sohbet 1" not in data:
                            data["Sohbet 1"] = data.pop("default_user")
                        else:
                            data.pop("default_user")
                        save_chats(data)
                    if data:
                        return data
            except Exception:
                pass
    default_data = {"Sohbet 1": []}
    save_chats(default_data)
    return default_data


def save_chats(data):
    with open(CHATS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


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


class CodeRequest(BaseModel):
    code: str


class DebugRequest(BaseModel):
    code: str
    error: str


class QuizRequest(BaseModel):
    topic: str


@app.get("/", response_class=HTMLResponse)
def serve_home():
    index_path = os.path.join("static", "index.html")
    if not os.path.exists(index_path):
        return HTMLResponse("<h3>static/index.html bulunamadı.</h3>", status_code=404)
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/api/chats")
def get_chats():
    return {"chats": load_chats(), "has_gtts": HAS_GTTS}


@app.post("/api/chats/new")
def create_chat():
    chats = load_chats()
    idx = 1
    while f"Sohbet {idx}" in chats:
        idx += 1
    new_name = f"Sohbet {idx}"
    chats[new_name] = []
    save_chats(chats)
    return {"new_chat": new_name, "chats": chats}


@app.delete("/api/chats/{chat_name}")
def delete_chat(chat_name: str):
    chats = load_chats()
    if chat_name not in chats:
        raise HTTPException(status_code=404, detail="Sohbet bulunamadı")
    if len(chats) > 1:
        del chats[chat_name]
    else:
        chats[chat_name] = []
    save_chats(chats)
    return {"chats": chats, "active_chat": list(chats.keys())[0]}


@app.get("/api/chats/{chat_name}/export")
def export_chat(chat_name: str):
    chats = load_chats()
    messages = chats.get(chat_name, [])
    lines = [f"# {chat_name}", f"Tarih: {datetime.now().strftime('%d.%m.%Y %H:%M')}", ""]
    for m in messages:
        role_label = "Kullanıcı" if m["role"] == "user" else "NovaLab"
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


@app.post("/api/stt")
async def speech_to_text(audio: UploadFile = File(...)):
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
):
    chats = load_chats()
    if chat_name not in chats:
        chats[chat_name] = []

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
    if image is not None and image.filename:
        img_bytes = await image.read()
        image_b64 = base64.b64encode(img_bytes).decode("utf-8")
        image_mime = image.content_type or "image/jpeg"
        display_parts.append(f"🖼️ {image.filename}")

    display_prompt = f"{' | '.join(display_parts)} — {prompt}" if display_parts else prompt
    llm_prompt = prompt + file_context

    chats[chat_name].append({"role": "user", "content": display_prompt})

    try:
        start_time = time.time()
        sys_prompt = {"role": "system", "content": PERSONA_PROMPTS.get(persona, PERSONA_PROMPTS["Genel Asistan"])}
        history_msgs = [
            {"role": m["role"], "content": m["content"]}
            for m in chats[chat_name][:-1]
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

        chats[chat_name].append({"role": "assistant", "content": reply, "meta": meta_text})
        save_chats(chats)

        audio_b64 = text_to_speech_b64(reply) if voice_reply else None

        return {
            "user_display": display_prompt,
            "reply": reply,
            "meta": meta_text,
            "audio_b64": audio_b64
        }
    except Exception as e:
        chats[chat_name].pop()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/run-python")
def run_python(req: CodeRequest):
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
def debug_python(req: DebugRequest):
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
def generate_quiz(req: QuizRequest):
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