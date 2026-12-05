import os
import io
import sys
import re
import time
import json
import base64
import hashlib
from io import BytesIO
from datetime import datetime
from dotenv import load_dotenv
import streamlit as st
from groq import Groq

try:
    from gtts import gTTS
    HAS_GTTS = True
except ImportError:
    HAS_GTTS = False

load_dotenv()
api_key = None

try:
    if "GROQ_API_KEY" in st.secrets:
        api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

if not api_key:
    api_key = os.getenv("GROQ_API_KEY")

CHATS_FILE = "user_chats.json"
FIXED_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
STT_MODEL = "whisper-large-v3-turbo"


def load_data(filename, default_type="dict"):
    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
                if default_type == "dict" and isinstance(data, dict):
                    return data
                elif default_type == "list" and isinstance(data, list):
                    return data
            except Exception:
                pass
    return {} if default_type == "dict" else []


def save_data(filename, data):
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def stream_groq(stream):
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def text_to_speech_bytes(text):
    clean_text = re.sub(r"[`*_#>\[\]()]", " ", text)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    if not clean_text:
        return None
    fp = BytesIO()
    tts = gTTS(text=clean_text[:1500], lang="tr")
    tts.write_to_fp(fp)
    fp.seek(0)
    return fp


def format_chat_for_export(messages, chat_name):
    lines = [f"# {chat_name}", f"Tarih: {datetime.now().strftime('%d.%m.%Y %H:%M')}", ""]
    for m in messages:
        role_label = "Kullanıcı" if m["role"] == "user" else "NovaLab"
        lines.append(f"### {role_label}")
        lines.append(m["content"])
        if m.get("meta"):
            lines.append(f"*{m['meta']}*")
        lines.append("")
    return "\n".join(lines)


def submit_pill_text():
    text = st.session_state.get("pill_chat_input", "").strip()
    if text:
        st.session_state.pending_prompt = text
        st.session_state.pill_chat_input = ""


st.set_page_config(page_title="NovaLab", page_icon="⚡", layout="wide")

if os.path.exists("style.css"):
    with open("style.css", "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# --- SAYFANIN YEŞİLİYLE UYUMLU YUVARLAK SOHBET ÇUBUĞU STİLİ ---
st.markdown(
    """
    <style>
    div[data-testid="stHorizontalBlock"]:has(.pill-marker) {
        background: rgba(22, 163, 74, 0.16);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(74, 222, 128, 0.45);
        border-radius: 999px;
        padding: 4px 12px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.15);
        align-items: center;
        gap: 6px;
        margin-top: 8px;
    }
    div[data-testid="stHorizontalBlock"]:has(.pill-marker) div[data-testid="stElementContainer"]:has(.pill-marker),
    div[data-testid="stHorizontalBlock"]:has(.pill-marker) .element-container:has(.pill-marker) {
        display: none !important;
    }
    div[data-testid="stHorizontalBlock"]:has(.pill-marker) input,
    div[data-testid="stHorizontalBlock"]:has(.pill-marker) div[data-baseweb="input"],
    div[data-testid="stHorizontalBlock"]:has(.pill-marker) div[data-baseweb="base-input"],
    div[data-testid="stHorizontalBlock"]:has(.pill-marker) div[data-baseweb="select"] > div {
        border: none !important;
        background: transparent !important;
        box-shadow: none !important;
        color: inherit !important;
    }
    div[data-testid="stHorizontalBlock"]:has(.pill-marker) input::placeholder {
        color: inherit !important;
        opacity: 0.75;
    }
    div[data-testid="stHorizontalBlock"]:has(.pill-marker) button {
        border: none !important;
        background: transparent !important;
        border-radius: 50% !important;
        box-shadow: none !important;
        color: inherit !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        margin: 0 auto !important;
    }
    div[data-testid="stHorizontalBlock"]:has(.pill-marker) button:hover {
        background: rgba(74, 222, 128, 0.2) !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

if not api_key:
    st.error("GROQ_API_KEY bulunamadı!")
    st.stop()

client = Groq(api_key=api_key)

# --- SOHBET VERİLERİNİ YÜKLEME ---
chats_data = load_data(CHATS_FILE, "dict")
if "default_user" in chats_data:
    if "Sohbet 1" not in chats_data:
        chats_data["Sohbet 1"] = chats_data.pop("default_user")
    else:
        chats_data.pop("default_user")
    save_data(CHATS_FILE, chats_data)

if not chats_data:
    chats_data = {"Sohbet 1": []}
    save_data(CHATS_FILE, chats_data)

if "active_chat" not in st.session_state or st.session_state.active_chat not in chats_data:
    st.session_state.active_chat = list(chats_data.keys())[0]

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "last_audio_hash" not in st.session_state:
    st.session_state.last_audio_hash = None
if "last_code_error" not in st.session_state:
    st.session_state.last_code_error = None
if "last_failed_code" not in st.session_state:
    st.session_state.last_failed_code = ""
if "last_code_output" not in st.session_state:
    st.session_state.last_code_output = None
if "ai_debug_reply" not in st.session_state:
    st.session_state.ai_debug_reply = None

if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = []
if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False

persona_prompts = {
    "Genel Asistan": "Sen NovaLab adlı kişisel yapay zeka asistanısın. Türkçe, net ve samimi ama sert yanıtlar ver.",
    "Matematik Hocası": "Sen sabırlı ama bir o kadar sinirli bir matematik öğretmenisin. Adım adım anlat.",
    "Kodlama Rehberi": "Sen bir Python ve yazılım öğretmenisin. Kod örnekleri ver.",
    "Siber Güvenlik Uzmanı": "Sen siber güvenlik uzmanısın. Güvenlik kurallarını öğret."
}

# --- SIDEBAR ---
with st.sidebar:
    if os.path.exists("logo.png"):
        st.image("logo.png", use_container_width=True)
    else:
        st.markdown("### ⚡ NovaLab")

    st.divider()
    voice_reply_enabled = st.toggle("🔊 Sesli Yanıt Oku", value=True)
    if voice_reply_enabled and not HAS_GTTS:
        st.caption("Sesli okuma için terminale `pip install gTTS` kurmalısın.")

    st.divider()
    st.subheader("💬 Sohbetler")

    col_new, col_del = st.columns(2)
    with col_new:
        if st.button("➕ Yeni Sohbet", use_container_width=True):
            idx = 1
            while f"Sohbet {idx}" in chats_data:
                idx += 1
            new_name = f"Sohbet {idx}"
            chats_data[new_name] = []
            save_data(CHATS_FILE, chats_data)
            st.session_state.active_chat = new_name
            st.rerun()

    with col_del:
        if st.button("🗑️ Sohbeti Sil", use_container_width=True):
            if len(chats_data) > 1:
                del chats_data[st.session_state.active_chat]
                st.session_state.active_chat = list(chats_data.keys())[0]
            else:
                chats_data[st.session_state.active_chat] = []
            save_data(CHATS_FILE, chats_data)
            st.rerun()

    for cname in list(chats_data.keys()):
        is_active = cname == st.session_state.active_chat
        label = f"🟢 {cname}" if is_active else f"💬 {cname}"
        if st.button(label, key=f"select_{cname}", use_container_width=True):
            st.session_state.active_chat = cname
            st.rerun()

    active_messages = chats_data[st.session_state.active_chat]
    if active_messages:
        export_md = format_chat_for_export(active_messages, st.session_state.active_chat)
        st.download_button(
            label="📥 Sohbeti İndir (.md)",
            data=export_md,
            file_name=f"{st.session_state.active_chat.lower().replace(' ', '_')}.md",
            mime="text/markdown",
            use_container_width=True
        )

    st.divider()
    st.info(f"🧠 **Metin:** `{FIXED_MODEL}`\n\n👁️ **Görsel:** `{VISION_MODEL}`")

# --- ÜST BAŞLIK ---
st.title("NovaLab AI Asistan & Bilişim Lab")
st.caption("Kişisel Yapay Zeka ve Geliştirme Platformu")
st.markdown("---")

tab_chat, tab_code, tab_quiz = st.tabs(["💬 Sohbet", "💻 Python", "🏆 Quiz"])

# --- 1. SEKME: SOHBET, FOTOĞRAF & SESLİ KONUŞMA ---
with tab_chat:
    current_messages = chats_data[st.session_state.active_chat]

    for msg in current_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])

    st.write("⚡ **Hızlı Sorular:**")
    col1, col2, col3 = st.columns(3)
    user_prompt = None

    with col1:
        if st.button("🐍 Python Nedir?"):
            user_prompt = "Python programlama dili nedir, nerelerde kullanılır?"
    with col2:
        if st.button("🤖 Algoritma Örneği"):
            user_prompt = "Bana günlük hayattan basit ve eğlenceli bir algoritma örneği ver."
    with col3:
        if st.button("🔐 Güvenlik İpucu"):
            user_prompt = "Güçlü şifre oluşturmak için 3 önemli ipucu ver."

    # --- PILL SOHBET ÇUBUĞU: [ + ] [ Soru ] [ Mod ] [ 🎙️ ] ---
    col_plus, col_input, col_mode, col_mic = st.columns([0.6, 6.2, 2.4, 0.8], vertical_alignment="center")

    with col_plus:
        st.markdown('<span class="pill-marker"></span>', unsafe_allow_html=True)
        with st.popover("➕", use_container_width=True):
            uploaded_image = st.file_uploader(
                "🖼️ Fotoğraf Ekle",
                type=["png", "jpg", "jpeg", "webp"],
                key="chat_image_uploader"
            )
            uploaded_file = st.file_uploader(
                "📎 Dosya Ekle (.py, .txt, .csv)",
                type=["py", "txt", "csv"],
                key="chat_file_uploader"
            )

    with col_input:
        st.text_input(
            "Soru",
            placeholder="Ek soru sorun...",
            label_visibility="collapsed",
            key="pill_chat_input",
            on_change=submit_pill_text
        )

    with col_mode:
        ai_persona = st.selectbox(
            "Mod",
            list(persona_prompts.keys()),
            label_visibility="collapsed",
            key="pill_ai_mode"
        )

    with col_mic:
        with st.popover("🎙️", use_container_width=True):
            if hasattr(st, "audio_input"):
                audio_data = st.audio_input("Sesli soru sor", label_visibility="collapsed")
            else:
                audio_data = None
                st.warning("Ses kaydı için güncel Streamlit sürümü gerekir.")

    file_context = ""
    attached_badges = []
    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        file_text = raw_bytes.decode("utf-8", errors="replace")
        if len(file_text) > 12000:
            file_text = file_text[:12000] + "\n... [Kısaltıldı]"
        file_context = f"\n\n[Eklenen Dosya: {uploaded_file.name}]\n```\n{file_text}\n```"
        attached_badges.append(f"📎 {uploaded_file.name}")

    if uploaded_image is not None:
        attached_badges.append(f"🖼️ {uploaded_image.name}")

    if attached_badges:
        st.caption("Ekli: " + "  |  ".join(attached_badges))

    if audio_data is not None:
        audio_bytes = audio_data.getvalue()
        audio_hash = hashlib.md5(audio_bytes).hexdigest()
        if audio_hash != st.session_state.last_audio_hash:
            st.session_state.last_audio_hash = audio_hash
            with st.spinner("Ses yazıya çevriliyor..."):
                try:
                    transcription = client.audio.transcriptions.create(
                        file=(audio_data.name or "ses.wav", audio_bytes),
                        model=STT_MODEL,
                        language="tr"
                    )
                    spoken_text = transcription.text.strip()
                    if spoken_text:
                        user_prompt = spoken_text
                except Exception as e:
                    st.error(f"Ses algılama hatası: {e}")

    if st.session_state.pending_prompt:
        user_prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if user_prompt:
        display_parts = []
        if uploaded_file is not None:
            display_parts.append(f"📎 *{uploaded_file.name}*")
        if uploaded_image is not None:
            display_parts.append(f"🖼️ *{uploaded_image.name}*")

        display_prompt = f"{' | '.join(display_parts)} — {user_prompt}" if display_parts else user_prompt
        llm_prompt = user_prompt + file_context

        chats_data[st.session_state.active_chat].append({"role": "user", "content": display_prompt})
        save_data(CHATS_FILE, chats_data)

        with st.chat_message("user"):
            st.markdown(display_prompt)
            if uploaded_image is not None:
                st.image(uploaded_image, width=260)

        with st.chat_message("assistant"):
            try:
                start_time = time.time()
                sys_prompt = {"role": "system", "content": persona_prompts[ai_persona]}
                history_msgs = [
                    {"role": m["role"], "content": m["content"]}
                    for m in chats_data[st.session_state.active_chat][:-1]
                ]

                if uploaded_image is not None:
                    active_model = VISION_MODEL
                    b64_img = base64.b64encode(uploaded_image.getvalue()).decode("utf-8")
                    mime_type = uploaded_image.type or "image/jpeg"
                    user_message = {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": llm_prompt},
                            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_img}"}}
                        ]
                    }
                else:
                    active_model = FIXED_MODEL
                    user_message = {"role": "user", "content": llm_prompt}

                formatted_msgs = [sys_prompt] + history_msgs + [user_message]

                stream = client.chat.completions.create(
                    model=active_model,
                    messages=formatted_msgs,
                    stream=True
                )
                reply = st.write_stream(stream_groq(stream))

                elapsed = round(time.time() - start_time, 2)
                meta_text = f"⏱️ {elapsed}s | {active_model}"
                st.caption(meta_text)

                if voice_reply_enabled and HAS_GTTS and reply:
                    audio_fp = text_to_speech_bytes(reply)
                    if audio_fp:
                        st.audio(audio_fp, format="audio/mp3", autoplay=True)

                chats_data[st.session_state.active_chat].append({
                    "role": "assistant",
                    "content": reply,
                    "meta": meta_text
                })
                save_data(CHATS_FILE, chats_data)

            except Exception as e:
                st.error(f"API Hatası: {e}")

# --- 2. SEKME: PYTHON DERLEYİCİ & AI HATA AYIKLAMA ---
with tab_code:
    st.subheader("💻 Canlı Python Kod Derleyicisi")
    default_code = 'print("Merhaba NovaLab!")\nfor i in range(1, 4):\n    print(f"Bilişim Adım: {i}")'
    user_code = st.text_area("Python Kodunuz:", value=default_code, height=180)

    if st.button("▶️ Kodu Çalıştır"):
        old_stdout = sys.stdout
        redirected_output = sys.stdout = io.StringIO()
        st.session_state.ai_debug_reply = None
        try:
            exec(user_code, {})
            st.session_state.last_code_error = None
            st.session_state.last_code_output = redirected_output.getvalue()
        except Exception as err:
            st.session_state.last_code_output = None
            st.session_state.last_code_error = f"{type(err).__name__}: {err}"
            st.session_state.last_failed_code = user_code
        finally:
            sys.stdout = old_stdout

    if st.session_state.last_code_output is not None:
        st.success("✅ Başarılı!")
        st.code(st.session_state.last_code_output, language="python")

    if st.session_state.last_code_error:
        st.error(f"❌ Hata: {st.session_state.last_code_error}")
        if st.button("🤖 Hatayı NovaLab'a Sor"):
            with st.spinner("NovaLab hatayı inceliyor..."):
                try:
                    debug_prompt = (
                        "Aşağıdaki Python kodunda hata alındı. Hatanın nedenini kısaca açıkla ve "
                        "düzeltilmiş kodu paylaş:\n\n"
                        f"Kod:\n```python\n{st.session_state.last_failed_code}\n```\n\n"
                        f"Hata:\n`{st.session_state.last_code_error}`"
                    )
                    res = client.chat.completions.create(
                        model=FIXED_MODEL,
                        messages=[
                            {"role": "system", "content": "Sen uzman bir Python eğitmenisin. Türkçe, net ve öğretici yanıt ver."},
                            {"role": "user", "content": debug_prompt}
                        ],
                        stream=False
                    )
                    st.session_state.ai_debug_reply = res.choices[0].message.content
                except Exception as e:
                    st.error(f"AI Hata Ayıklama Hatası: {e}")

    if st.session_state.ai_debug_reply:
        st.info("💡 **NovaLab Çözüm Önerisi:**")
        st.markdown(st.session_state.ai_debug_reply)

# --- 3. SEKME: DİNAMİK AI QUIZ ÜRETİCİ ---
with tab_quiz:
    st.subheader("🏆 Dinamik AI Bilişim Yarışması")

    col_topic, col_custom = st.columns([2, 2])
    with col_topic:
        quiz_topic = st.selectbox(
            "Konu Seçin:",
            ["Python Döngüler", "Siber Güvenlik", "Temel Donanım", "Algoritmalar", "Veri Yapıları", "Özel Konu"]
        )
    with col_custom:
        custom_topic = ""
        if quiz_topic == "Özel Konu":
            custom_topic = st.text_input("Konuyu yazın:", placeholder="Örn: Yapay Zeka Tarihi")

    final_topic = custom_topic.strip() if quiz_topic == "Özel Konu" and custom_topic.strip() else quiz_topic

    if st.button("🎯 5 Soruluk Quiz Üret"):
        with st.spinner(f"'{final_topic}' konusunda sorular hazırlanıyor..."):
            try:
                quiz_prompt = (
                    f"'{final_topic}' konusuyla ilgili Türkçe 5 adet çoktan seçmeli bilgi sorusu üret. "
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
                parsed_quiz = json.loads(raw_text)

                if isinstance(parsed_quiz, list) and len(parsed_quiz) > 0:
                    st.session_state.quiz_data = parsed_quiz[:5]
                    st.session_state.quiz_submitted = False
                    st.rerun()
                else:
                    st.error("Sorular beklenen formatta üretilemedi, tekrar deneyin.")
            except Exception as e:
                st.error(f"Quiz üretilirken hata oluştu: {e}")

    if st.session_state.quiz_data:
        st.divider()
        for idx, item in enumerate(st.session_state.quiz_data):
            st.markdown(f"**{idx + 1}. {item['question']}**")
            st.radio(
                "Seçenekler:",
                item["options"],
                key=f"quiz_q_{idx}",
                label_visibility="collapsed"
            )

            if st.session_state.quiz_submitted:
                chosen = st.session_state.get(f"quiz_q_{idx}")
                if chosen == item["answer"]:
                    st.success("✅ Doğru!")
                else:
                    st.error(f"❌ Yanlış! Doğru cevap: **{item['answer']}**")
            st.write("")

        if st.button("📊 Testi Bitir ve Puanla"):
            st.session_state.quiz_submitted = True
            st.rerun()

        if st.session_state.quiz_submitted:
            total = len(st.session_state.quiz_data)
            score = sum(
                1 for idx, item in enumerate(st.session_state.quiz_data)
                if st.session_state.get(f"quiz_q_{idx}") == item["answer"]
            )
            st.metric("Toplam Puan", f"{score} / {total}", f"%{int((score / total) * 100)} Başarı")
            if score >= 4:
                st.balloons()