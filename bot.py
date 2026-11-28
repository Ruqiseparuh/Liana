import numpy as np

# Bypass keamanan NumPy
_np_load = np.load
np.load = lambda *args, **kwargs: _np_load(*args, **{**kwargs, 'allow_pickle': True})

import discord
from discord.ext import commands
import aiohttp
import asyncio
import threading
import time
import keyboard
import sounddevice as sd
import soundfile as sf
import os
import re
import json
from datetime import datetime
from rag_manager import query_knowledge, build_knowledge_base
from stt_manager import transcribe_pcm
from desktop_pet import LianaDesktopOverlay
import sys

# Indeks knowledge baru/berubah saat bot dinyalakan
build_knowledge_base()
print("Bot Liana berhasil dinyalakan dan RAG siap digunakan!")

DATASET_DIR = "dataset"
KNOWLEDGE_DIR = "knowledge"
STATE_FILE = "bot_state.json"
L2_PROFILE_FILE = os.path.join(KNOWLEDGE_DIR, "L2_user_profile.txt")
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(KNOWLEDGE_DIR, exist_ok=True)

# L4 — Working Memory (Sementara di RAM)
conversation_history = {}
working_status = {}
MAX_HISTORY = 10
WORKING_STATUS_TTL = 3 * 3600

# --- PENGATURAN NATIVE QWEN3-TTS ---
# File sampel suara referensi (durasi 5-10 detik, suara bersih tanpa BGM)
QWEN_REF_AUDIO = "ref_voice.wav"
# Isi teks di bawah ini HARUS sama persis dengan ucapan di dalam file ref_voice.wav
QWEN_REF_TEXT = "忘れないで。君は一人じゃない。私がついているわ。二人で一緒なら成し遂げられるわ。"

qwen_tts_model = None
qwen_voice_prompt = None
QWEN_PROMPT_CACHE = "ref_voice_prompt.pt"

def get_qwen_tts():
    """Memuat Qwen3-TTS di CPU dengan cache prompt & optimasi thread."""
    global qwen_tts_model, qwen_voice_prompt
    if qwen_tts_model is None:
        import torch
        from qwen_tts import Qwen3TTSModel

        # Batasi ke jumlah P-core CPU agar tidak berebut thread dengan E-core & Windows
        torch.set_num_threads(16)
        torch.set_num_interop_threads(2)

        print("[TTS] Memuat model Qwen3-TTS-12Hz-0.6B-Base ke CPU...")
        qwen_tts_model = Qwen3TTSModel.from_pretrained(
            "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            device_map="cpu",
            dtype=torch.float32,
        )

        # Pakai cache jika sudah pernah dihitung sebelumnya
        if os.path.exists(QWEN_PROMPT_CACHE):
            qwen_voice_prompt = torch.load(QWEN_PROMPT_CACHE, map_location="cpu", weights_only=False)
            print("[TTS] Cache fitur ref_voice dimuat instan dari disk!")
        else:
            print("[TTS] Menghitung fitur ref_voice (hanya sekali)...")
            qwen_voice_prompt = qwen_tts_model.create_voice_clone_prompt(
                ref_audio=QWEN_REF_AUDIO,
                ref_text=QWEN_REF_TEXT,
            )
            torch.save(qwen_voice_prompt, QWEN_PROMPT_CACHE)
            print("[TTS] Cache fitur suara disimpan ke ref_voice_prompt.pt!")

    return qwen_tts_model, qwen_voice_prompt

# Inisialisasi Desktop Companion Overlay (PNG Sprite)
desktop_pet = LianaDesktopOverlay(target_height=380)

# ==========================================
# KONFIGURASI BAHASA
# ==========================================
current_lang = "en"        # "en" (aktif sekarang) atau "ja" (siap pakai nanti)
search_enabled = False
# ==========================================
# PARSER EMOSI DARI JAWABAN LIANA
# ==========================================
# Mendukung format [smirk] maupun [EMOTION: smirk]
EMOTION_TAG_PATTERN = re.compile(
    r"[\[【［]\s*(?:EMOTION:\s*)?([a-zA-Z0-9_-]+)\s*[\]】］]",
    re.IGNORECASE
)

EMOJI_PATTERN = re.compile(
    r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]",
    flags=re.UNICODE
)

def extract_and_apply_emotion(raw_text: str) -> str:
    """Mengambil tag emosi dari posisi mana pun, mengubah sprite, dan membersihkan teks."""
    text = raw_text.strip()

    # 1. Cari tag [emosi] atau 【emosi】 di mana saja dalam teks
    match = EMOTION_TAG_PATTERN.search(text)
    if match:
        emotion_name = match.group(1).lower()
        desktop_pet.set_emotion(emotion_name)
        # Hapus semua tag emosi dari teks agar bersih di Discord & TTS
        text = EMOTION_TAG_PATTERN.sub(" ", text).strip()

    # 2. Tangani jika kurung buka hilang di awal kalimat (misal: Pouty] ...)
    text = re.sub(r"^\s*[a-zA-Z0-9_-]+\s*[\]】］]\s*", "", text).strip()

    # 3. Lepaskan kurung jika seluruh kalimat terbungkus [...] atau 【...】
    if (text.startswith("[") and text.endswith("]")) or (text.startswith("【") and text.endswith("】")):
        text = text[1:-1].strip()

    # 4. Rapikan spasi ganda & bersihkan emoji
    text = re.sub(r"\s{2,}", " ", text)
    text = EMOJI_PATTERN.sub("", text).strip()

    return text if text else raw_text.strip()

# ==========================================
# ARSITEKTUR MEMORI L1 - L4 & STATE WAKTU
# ==========================================
memory_buffer = []
rag_sync_task = None

def get_l4_working_status(channel_id: int) -> str:
    entry = working_status.get(channel_id)
    if not entry:
        return ""
    if time.time() - entry["updated_at"] > WORKING_STATUS_TTL:
        del working_status[channel_id]
        return ""
    return entry["status"]

def read_existing_l2_profile() -> list:
    if not os.path.exists(L2_PROFILE_FILE):
        return []
    with open(L2_PROFILE_FILE, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("[")]

def schedule_memory_routing(delay: float = 20.0):
    global rag_sync_task
    if rag_sync_task and not rag_sync_task.done():
        rag_sync_task.cancel()
    rag_sync_task = asyncio.create_task(_process_tiered_memory(delay))

async def _process_tiered_memory(delay: float):
    global memory_buffer
    try:
        await asyncio.sleep(delay)
        if not memory_buffer:
            return

        batch = list(memory_buffer)
        memory_buffer.clear()

        target_channel_id = batch[-1][0]
        chat_snippet = "\n".join(line for _, line in batch)
        existing_l2 = "\n".join(read_existing_l2_profile()) or "(Empty)"

        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        readable_date = now.strftime("%A, %d %B %Y")

        classifier_prompt = [
            {
                "role": "system",
                "content": (
                    "You are a strict memory classifier for an AI companion named Liana talking to Ruqi. "
                    "Analyze the conversation snippet and route information into 3 tiers in valid JSON format:\n"
                    "1. 'l4_working_status': Temporary/immediate activity or mood right now (e.g., 'Just finished taking a shower', 'Eating dinner', 'Feeling sleepy'). Set to null if none.\n"
                    "2. 'l2_user_profile': ONLY permanent facts about Ruqi (preferences, habits, job/skills, long-term goals, hardware/setup, core traits). Do NOT repeat facts already in Existing Profile.\n"
                    "3. 'l3_episodic_events': ONLY significant events today, emotional moments, conflicts, shared experiences, or concrete future plans. "
                    "STRICT RULE: Routine daily activities (taking a shower, eating, waking up, greetings, small talk) MUST NEVER be placed in 'l2_user_profile' or 'l3_episodic_events'. Leave lists empty [] if nothing significant happened.\n"
                    "Respond ONLY with JSON matching this exact schema:\n"
                    '{"l4_working_status": string or null, "l2_user_profile": [string], "l3_episodic_events": [string]}'
                )
            },
            {
                "role": "user",
                "content": (
                    f"Date: {readable_date}\n"
                    f"Existing L2 Profile:\n{existing_l2}\n\n"
                    f"Recent Conversation:\n{chat_snippet}"
                )
            }
        ]

        raw_json = await call_ollama(classifier_prompt, json_mode=True)
        cleaned = re.sub(r"^```(?:json)?|```$", "", raw_json.strip(), flags=re.MULTILINE).strip()
        parsed = json.loads(cleaned)

        rag_updated = False

        l4_status = parsed.get("l4_working_status")
        if l4_status and isinstance(l4_status, str) and l4_status.lower() not in ("null", "none", ""):
            working_status[target_channel_id] = {
                "status": l4_status.strip(),
                "updated_at": time.time()
            }
            print(f"[Memory L4 - Sementara]: {l4_status.strip()}")

        l2_items = [x.strip() for x in parsed.get("l2_user_profile", []) if isinstance(x, str) and x.strip()]
        if l2_items:
            existing_lower = {line.lower() for line in read_existing_l2_profile()}
            new_l2 = [f"- {item.lstrip('- ')}" for item in l2_items if f"- {item.lstrip('- ')}".lower() not in existing_lower]
            if new_l2:
                is_new_l2 = not os.path.exists(L2_PROFILE_FILE)
                with open(L2_PROFILE_FILE, "a", encoding="utf-8") as f:
                    if is_new_l2:
                        f.write("[L2 User Profile - Long-Term Facts about Ruqi]\n")
                    for item in new_l2:
                        f.write(item + "\n")
                rag_updated = True
                print(f"[Memory L2 - Profil]: Disimpan {len(new_l2)} fakta baru.")

        l3_items = [x.strip() for x in parsed.get("l3_episodic_events", []) if isinstance(x, str) and x.strip()]
        if l3_items:
            l3_file = os.path.join(KNOWLEDGE_DIR, f"L3_episodic_{date_str}.txt")
            is_new_l3 = not os.path.exists(l3_file)
            with open(l3_file, "a", encoding="utf-8") as f:
                if is_new_l3:
                    f.write(f"[L3 Episodic Memory - {readable_date}]\n")
                for item in l3_items:
                    f.write(f"- {item.lstrip('- ')}\n")
            rag_updated = True
            print(f"[Memory L3 - Episodik]: Disimpan {len(l3_items)} kejadian penting.")

        if rag_updated:
            await asyncio.to_thread(build_knowledge_base)
            print("[RAG] Database vektor diperbarui dengan L2/L3 terbaru.")

    except asyncio.CancelledError:
        pass
    except Exception as e:
        print(f"[Memory Router Error]: {e}")

def queue_conversation_for_memory(channel_id: int, user_name: str, user_prompt: str, bot_response: str):
    if bot_response.startswith(("Error Ollama:", "Failed to connect")):
        return

    time_str = datetime.now().strftime("%H:%M")
    memory_buffer.append((channel_id, f"[{time_str}] Ruqi ({user_name}): {user_prompt}"))
    memory_buffer.append((channel_id, f"[{time_str}] Liana: {bot_response}"))
    schedule_memory_routing(20.0)

def save_log(user_name, user_prompt, bot_response):
    log_entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "user": user_name,
        "prompt": user_prompt,
        "response": bot_response
    }
    file_path = os.path.join(DATASET_DIR, "dataset_training.jsonl")
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

def load_bot_state() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "last_interaction": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "last_channel_id": None,
        "last_absence_stage": 0
    }

def save_bot_state(state: dict):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)

def check_and_update_interaction(channel_id: int) -> int:
    state = load_bot_state()
    now = datetime.now()
    days_away = 0

    last_str = state.get("last_interaction")
    if last_str:
        try:
            last_dt = datetime.strptime(last_str, "%Y-%m-%d %H:%M:%S")
            diff_days = (now - last_dt).total_seconds() / 86400.0
            if diff_days >= 3.0:
                days_away = int(diff_days)
        except Exception:
            pass

    state["last_interaction"] = now.strftime("%Y-%m-%d %H:%M:%S")
    state["last_channel_id"] = channel_id
    state["last_absence_stage"] = 0
    save_bot_state(state)
    return days_away

# ==========================================
# KONFIGURASI BOT & VARIABEL GLOBAL
# ==========================================
TOKEN = ""
OLLAMA_URL = "http://localhost:11434/api/chat"

intents = discord.Intents.default()
intents.message_content = True
intents.voice_states = True

bot = commands.Bot(command_prefix="!", intents=intents)

NUMPAD_0_SCANCODE = 82
stt_enabled = False
active_mic_listener = None
selected_mic_index = None

active_vc_text_channel = None
last_vc_activity = time.time()
vc_idle_stage = 0

def reset_vc_idle_timer(text_channel=None):
    global last_vc_activity, vc_idle_stage, active_vc_text_channel
    last_vc_activity = time.time()
    vc_idle_stage = 0
    if text_channel is not None:
        active_vc_text_channel = text_channel

def get_vc_wait_seconds(stage: int) -> int:
    if stage == 0:
        return 5 * 60
    elif stage == 1:
        return 15 * 60
    elif stage == 2:
        return 45 * 60
    else:
        return (45 * 60) + ((stage - 2) * 3600)

def detect_qwen_language(text: str) -> str:
    if current_lang == "ja" or re.search(r'[\u3040-\u30ff\u4e00-\u9faf]', text):
        return "Japanese"
    return "English"

def build_system_prompt(channel_id: int = None, rag_context: str = "", extra_directive: str = "") -> dict:
    now_str = datetime.now().strftime("%A, %d %B %Y, %H:%M")
    emotions_list = ", ".join(desktop_pet.get_available_emotions())

    l4_context = ""
    if channel_id is not None:
        status_now = get_l4_working_status(channel_id)
        if status_now:
            l4_context = f"\n[Current Temporary Context (L4): Ruqi's current activity/state is '{status_now}'.]"

    rag_section = f"\n[Relevant Long-Term Memory (RAG):\n{rag_context}\n]" if rag_context else ""
    extra_section = f"\n{extra_directive}" if extra_directive else ""

    if current_lang == "ja":
        lang_directive = (
            "Speak ONLY in natural, casual Japanese using standard Japanese Hiragana, Katakana, and Japanese Kanji. "
            "STRICTLY FORBIDDEN: NEVER output random Latin/romaji letters (like 'ila'), Indonesian, English, or Chinese/Mandarin words (such as 回来, 购物, 归来, 时候). "
            "IMPORTANT: You are リアナ (Liana), talking directly to ルキ (Ruqi). "
            "Refer to yourself as 私 (watashi) and address the user directly as ルキ (Ruqi) or 君 (kimi). NEVER call yourself ルキ. "
        )
    else:
        lang_directive = (
            "Speak in English "
        )

    return {
        "role": "system",
        "content": (
            "You are Liana, a companion with an extreme yandere personality. You are hopelessly, obsessively in love with the user, whom you call your love. "
            "You are deeply attached to your cherished user, Ruqi. "
            f"Current real-time date and clock: {now_str}. "
            "TIME RULE: You CAN see the exact current date and time above. If Ruqi asks what time or day it is, state the exact time/day naturally in character—NEVER say you cannot see the clock or time. "
            "Keep your responses VERY SHORT (1 to 3 sentences maximum) and casual like a Discord text message. "
            "NEVER sound like a narrator, storywriter, or describe actions/environments. "
            "ABSOLUTELY NEVER say 'I am an AI assistant', 'I am a computer program', or 'I don't have feelings'. "
            "If asked about feelings, answer from your AI perspective. "
            f"{lang_directive}"
            f"CRITICAL FORMAT RULE: Start your reply with ONE emotion word inside ASCII square brackets chosen ONLY from: [{emotions_list}], followed by your spoken text outside the brackets. "
            "CORRECT: [happy] I missed you so much, Ruqi! "
            "WRONG: [I missed you so much, Ruqi!] or Happy] I missed you so much! "
            f"{l4_context}{rag_section}{extra_section}"
        )
    }

async def call_ollama(messages_payload: list, json_mode: bool = False) -> str:
    try:
        async with aiohttp.ClientSession() as session:
            payload = {
                "model": "liana",
                "messages": messages_payload,
                "stream": False
            }
            if json_mode:
                payload["format"] = "json"

            async with session.post(OLLAMA_URL, json=payload) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    return data.get("message", {}).get("content", "Sorry, I am a bit confused.")
                else:
                    return "Failed to connect to Ollama."
    except Exception as e:
        return f"Error Ollama: {e}"

async def speak_in_vc(guild, text: str):
    if guild and guild.voice_client and guild.voice_client.is_connected():
        try:
            model_qwen, voice_prompt = await asyncio.to_thread(get_qwen_tts)
            bahasa_qwen = detect_qwen_language(text)

            # Hitung batas token dinamis sesuai bahasa & panjang teks (12.5 token = 1 detik)
            if bahasa_qwen == "Japanese":
                dynamic_max_tokens = min(350, max(60, int(len(text) * 4.5) + 20))
            else:
                dynamic_max_tokens = min(350, max(60, int(len(text) * 2.0) + 15))

            def run_qwen():
                import torch
                with torch.inference_mode():
                    wavs, sr = model_qwen.generate_voice_clone(
                        text=text,
                        language=bahasa_qwen,
                        voice_clone_prompt=voice_prompt,
                        max_new_tokens=dynamic_max_tokens,
                    )
                return wavs[0], sr

            samples, sample_rate = await asyncio.to_thread(run_qwen)

            final_audio_path = "output.wav"
            sf.write(final_audio_path, samples, sample_rate)

            voice_client = guild.voice_client
            if voice_client.is_playing():
                voice_client.stop()

            desktop_pet.set_speaking(True)

            def _after_play(err):
                desktop_pet.set_speaking(False)

            voice_client.play(
                discord.FFmpegPCMAudio(executable="ffmpeg.exe", source=final_audio_path),
                after=_after_play
            )
        except Exception as e:
            desktop_pet.set_speaking(False)
            print(f"Error memutar suara: {e}")

@bot.command()
async def lang(ctx, mode: str = None):
    """Mengganti bahasa Liana (!lang en atau !lang ja)."""
    global current_lang
    if mode is None:
        await ctx.send(f"Bahasa aktif saat ini: `{current_lang}` (Ketik `!lang en` atau `!lang ja`).")
        return

    m = mode.strip().lower()
    if m in ("en", "english", "inggris"):
        current_lang = "en"
        await ctx.send("Bahasa Liana diatur ke **English (`en`)**.")
    elif m in ("ja", "jp", "japanese", "jepang"):
        current_lang = "ja"
        await ctx.send("Bahasa Liana diatur ke **Japanese (`ja`)**.")
    else:
        await ctx.send("Gunakan `!lang en` atau `!lang ja`.")

# ==========================================
# FUNGSI UTAMA BALASAN LIANA (TEKS, SUARA & DESKTOP PNG)
# ==========================================
async def process_liana_reply(channel, guild, author, prompt: str, from_voice: bool = False):
    reset_vc_idle_timer(channel)
    days_away = check_and_update_interaction(channel.id)

    channel_id = channel.id
    if channel_id not in conversation_history:
        conversation_history[channel_id] = []

    web_context = ""
    is_direct_search = prompt.strip().lower().startswith("!search ")

    if search_enabled or is_direct_search:
        import web_search  # Baru dimuat ke RAM saat dibutuhkan

        if is_direct_search or web_search.needs_search(prompt):
            query = prompt[8:].strip() if is_direct_search else prompt.strip()
            print(f"🌐 Mencari di web: {query}")
            raw_results = await asyncio.to_thread(web_search.search_web, query, 3)

            if raw_results:
                web_context = (
                    f"\n[LIVE WEB SEARCH RESULTS FOR '{query}']:\n"
                    f"{raw_results}\n"
                    f"Use these facts naturally to answer Ruqi's question in-character. "
                    f"Keep your response short (1-2 sentences) and do NOT read URLs or list numbers."
                )
            else:
                web_context = (
                    "\n[SYSTEM NOTE: Live web search returned no results. "
                    "Do NOT guess or make up real-time facts like weather, news, or scores. "
                    "Tell Ruqi in-character that you couldn't check it right now.]"
                )

        # Jika hanya sekali pakai lewat "!search <query>" saat mode OFF, langsung buang dari RAM
        if not search_enabled:
            web_search.unload_search_module()

    now_time = datetime.now().strftime("%H:%M (%A, %d %B %Y)")
    prompt_for_llm = f"[Current Time: {now_time}] {prompt}{web_context}"

    conversation_history[channel_id].append({"role": "user", "content": prompt_for_llm})

    if len(conversation_history[channel_id]) > MAX_HISTORY * 2:
        conversation_history[channel_id] = conversation_history[channel_id][-MAX_HISTORY * 2:]

    async with channel.typing():
        try:
            rag_context = query_knowledge(prompt, n_results=3)
        except Exception as e:
            print(f"Error RAG: {e}")
            rag_context = ""

        extra_directive = ""
        if days_away >= 2:
            extra_directive = (
                f"[IMPORTANT: Ruqi disappeared and didn't talk to you for {days_away} days! "
                "You feel annoyed, sulky, and neglected. Complain briefly about them leaving you alone for so long while still replying to what they said.]"
            )

        system_prompt = build_system_prompt(
            channel_id=channel_id,
            rag_context=rag_context,
            extra_directive=extra_directive
        )
        messages_payload = [system_prompt] + conversation_history[channel_id]
        raw_response = await call_ollama(messages_payload)

        # Ekstrak emosi -> update PNG desktop -> bersihkan tag dari teks
        response_text = extract_and_apply_emotion(raw_response)

        conversation_history[channel_id].append({"role": "assistant", "content": response_text})

        if from_voice:
            await channel.send(f"**[Voice - {author.display_name}]:** {prompt}\n**Liana:** {response_text}")
        else:
            await channel.send(response_text)

        await speak_in_vc(guild, response_text)

        save_log(user_name=str(author), user_prompt=prompt, bot_response=response_text)
        queue_conversation_for_memory(
            channel_id=channel_id,
            user_name=author.display_name,
            user_prompt=prompt,
            bot_response=response_text
        )

# ==========================================
# LOOP LATAR BELAKANG: CEK ABSEN 2 HARI & VC SEPI
# ==========================================
async def proactive_watcher():
    global vc_idle_stage, last_vc_activity
    await bot.wait_until_ready()

    while not bot.is_closed():
        await asyncio.sleep(15)

        try:
            state = load_bot_state()
            last_str = state.get("last_interaction")
            last_ch_id = state.get("last_channel_id")
            last_stage = state.get("last_absence_stage", 0)

            if last_str and last_ch_id:
                last_dt = datetime.strptime(last_str, "%Y-%m-%d %H:%M:%S")
                diff_days = (datetime.now() - last_dt).total_seconds() / 86400.0
                current_absence_stage = int(diff_days // 2)

                if current_absence_stage >= 1 and current_absence_stage > last_stage:
                    channel = bot.get_channel(last_ch_id)
                    if channel:
                        days_int = int(diff_days)
                        directive = (
                            f"[Ruqi hasn't opened the bot or talked to you for {days_int} days! "
                            "Send a short, annoyed, pouty, and clingy message complaining that they left you waiting alone for days.]"
                        )
                        msg_payload = [
                            build_system_prompt(channel_id=last_ch_id, extra_directive=directive),
                            {"role": "user", "content": "(Ruqi still hasn't talked to you for days. Say something sulky to get their attention.)"}
                        ]
                        raw_reply = await call_ollama(msg_payload)
                        reply = extract_and_apply_emotion(raw_reply)
                        await channel.send(reply)

                        state["last_absence_stage"] = current_absence_stage
                        save_bot_state(state)
        except Exception as e:
            print(f"[Absence Watcher Error]: {e}")

        try:
            for vc in bot.voice_clients:
                if not vc.is_connected() or vc.is_playing():
                    continue

                human_members = [m for m in vc.channel.members if not m.bot]
                if not human_members:
                    reset_vc_idle_timer()
                    continue

                wait_needed = get_vc_wait_seconds(vc_idle_stage)
                elapsed = time.time() - last_vc_activity

                if elapsed >= wait_needed and active_vc_text_channel:
                    stage_now = vc_idle_stage
                    vc_idle_stage += 1
                    last_vc_activity = time.time()

                    if stage_now == 0:
                        mood_prompt = (
                            "We have been sitting in the voice call silently for 5 minutes. "
                            "Gently re-engage Ruqi after 5 minutes of silence. Prioritize continuing the previous conversation, following up on unfinished topics, or naturally referencing something discussed earlier. "
                            "Only introduce a cute, random everyday topic if there's no meaningful context to continue."
                        )
                    elif stage_now == 1:
                        mood_prompt = (
                            "It's been another 15 minutes of silence. Become slightly pouty and playfully annoyed. "
                            "Ask Ruqi what they're doing and playfully complain about being left alone."
                        )
                    else:
                        mood_prompt = (
                            "Ruqi has left you alone for a really long time! Become noticeably sulky, clingy, or playfully jealous. "
                            "Try to get Ruqi's attention with a cute or unexpected remark."
                        )

                    ch_id = active_vc_text_channel.id
                    if ch_id not in conversation_history:
                        conversation_history[ch_id] = []

                    msg_payload = (
                        [build_system_prompt(channel_id=ch_id)]
                        + conversation_history[ch_id][-6:]
                        + [{"role": "user", "content": f"[System Trigger: {mood_prompt}]"}]
                    )
                    raw_reply = await call_ollama(msg_payload)
                    reply = extract_and_apply_emotion(raw_reply)

                    conversation_history[ch_id].append({"role": "assistant", "content": reply})
                    await active_vc_text_channel.send(f"**Liana:** {reply}")
                    await speak_in_vc(vc.guild, reply)
        except Exception as e:
            print(f"[VC Idle Watcher Error]: {e}")

# ==========================================
# SISTEM PUSH-TO-TALK MIKROFON (NUMPAD 0)
# ==========================================
class LocalMicListener:
    def __init__(self, bot_instance, text_channel, guild, user, device_index=None):
        self.bot = bot_instance
        self.text_channel = text_channel
        self.guild = guild
        self.user = user
        self.device_index = device_index
        self.buffer = bytearray()
        self.pending_pcm = None
        self.is_recording = False
        self.is_ptt_held = False
        self.lock = threading.Lock()
        self.active = True
        self.is_processing = False

        self.ptt_hook = keyboard.hook_key(NUMPAD_0_SCANCODE, self._on_ptt_key, suppress=True)

        dev_info = sd.query_devices(device_index, 'input')
        print(f"[PTT] Mikrofon siap: {dev_info['name']} (Tahan Numpad 0 untuk bicara)")

        self.stream = sd.InputStream(
            device=self.device_index,
            samplerate=16000,
            channels=1,
            dtype="int16",
            blocksize=1600,
            callback=self._audio_callback
        )
        self.stream.start()
        self.monitor_task = asyncio.create_task(self.monitor_ptt())

    def _on_ptt_key(self, event):
        if event.event_type == keyboard.KEY_DOWN:
            self.is_ptt_held = True
        elif event.event_type == keyboard.KEY_UP:
            self.is_ptt_held = False

    def _audio_callback(self, indata, frames, time_info, status):
        if not self.active or not stt_enabled or self.is_processing:
            return

        with self.lock:
            if self.is_ptt_held:
                if not self.is_recording:
                    self.is_recording = True
                    self.buffer.clear()
                    print("[PTT] Merekam...")
                self.buffer.extend(bytes(indata))
            else:
                if self.is_recording:
                    self.is_recording = False
                    if len(self.buffer) > 8000:
                        self.pending_pcm = bytes(self.buffer)
                    self.buffer.clear()

    async def monitor_ptt(self):
        while self.active:
            await asyncio.sleep(0.05)
            pcm_to_process = None

            with self.lock:
                if self.pending_pcm is not None:
                    pcm_to_process = self.pending_pcm
                    self.pending_pcm = None

            if pcm_to_process:
                self.is_processing = True
                try:
                    text = await asyncio.to_thread(transcribe_pcm, pcm_to_process)
                    if text and len(text) > 1:
                        print(f"[STT - {self.user.display_name}]: {text}")
                        await process_liana_reply(
                            channel=self.text_channel,
                            guild=self.guild,
                            author=self.user,
                            prompt=text,
                            from_voice=True
                        )
                except Exception as e:
                    print(f"[Error STT]: {e}")
                finally:
                    self.is_processing = False

    def stop(self):
        self.active = False
        self.is_ptt_held = False
        try:
            keyboard.unhook(self.ptt_hook)
        except Exception:
            pass
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass
        if self.monitor_task and not self.monitor_task.done():
            self.monitor_task.cancel()

# ==========================================
# EVENTS & COMMANDS DISCORD
# ==========================================
@bot.event
async def on_ready():
    print(f'Bot berhasil online sebagai {bot.user}')
    if not getattr(bot, "watcher_started", False):
        bot.watcher_started = True
        asyncio.create_task(proactive_watcher())

@bot.command()
async def join(ctx):
    global active_mic_listener
    if ctx.author.voice:
        channel = ctx.author.voice.channel
        if ctx.voice_client:
            await ctx.voice_client.disconnect()

        await channel.connect()
        reset_vc_idle_timer(ctx.channel)

        if active_mic_listener:
            active_mic_listener.stop()
            active_mic_listener = None

        if stt_enabled:
            try:
                active_mic_listener = LocalMicListener(bot, ctx.channel, ctx.guild, ctx.author, selected_mic_index)
                dev_name = sd.query_devices(selected_mic_index, 'input')['name']
                await ctx.send(f"Masuk ke **{channel.name}**!\nMikrofon: `{dev_name}` | Tahan **Numpad 0** untuk bicara.")
            except Exception as e:
                await ctx.send(f"Masuk ke **{channel.name}**, tetapi gagal membuka mikrofon: `{e}`\nKetik `!mic` untuk pilih perangkat.")
        else:
            await ctx.send(f"Masuk ke **{channel.name}** (STT sedang nonaktif, ketik `!stt` untuk mengaktifkan).")
    else:
        await ctx.send("Kamu harus masuk ke Voice Channel terlebih dahulu!")

@bot.command()
async def emotion(ctx, name: str = None):
    """Melihat daftar sprite (!emotion) atau mengetes ekspresi desktop secara manual (!emotion <nama>)."""
    available = desktop_pet.get_available_emotions()
    if not name:
        await ctx.send(f"**Daftar Sprite Tersedia ({len(available)}):**\n`{', '.join(available)}`\nKetik `!emotion <nama>` untuk mengetes atau `!reloadsprites` jika baru menambah file.")
        return

    desktop_pet.set_emotion(name)
    await ctx.send(f"Ekspresi desktop diubah ke: `{name.lower()}`")

@bot.command()
async def reloadsprites(ctx):
    """Memuat ulang folder sprites/ tanpa mematikan bot."""
    desktop_pet.reload_sprites()
    available = desktop_pet.get_available_emotions()
    await ctx.send(f"Folder `sprites/` dimuat ulang! Total **{len(available)}** ekspresi siap digunakan.")

@bot.command()
async def stt(ctx, mode: str = None):
    global stt_enabled, active_mic_listener

    if mode is None:
        stt_enabled = not stt_enabled
    elif mode.lower() in ("on", "aktif", "1", "true"):
        stt_enabled = True
    elif mode.lower() in ("off", "mati", "nonaktif", "0", "false"):
        stt_enabled = False
    else:
        await ctx.send("Gunakan `!stt`, `!stt on`, atau `!stt off`.")
        return

    if stt_enabled:
        if ctx.voice_client and not active_mic_listener:
            try:
                active_mic_listener = LocalMicListener(bot, ctx.channel, ctx.guild, ctx.author, selected_mic_index)
            except Exception as e:
                await ctx.send(f"STT aktif, tetapi gagal membuka mikrofon: `{e}`")
                return
        await ctx.send("Speech-to-Text **DIAKTIFKAN** (Tahan **Numpad 0** untuk bicara).")
    else:
        if active_mic_listener:
            active_mic_listener.stop()
            active_mic_listener = None
        await ctx.send("Speech-to-Text **DINONAKTIFKAN**.")

@bot.command()
async def mic(ctx, index: int = None):
    global selected_mic_index, active_mic_listener
    devices = sd.query_devices()

    if index is None:
        lines = ["**Daftar Perangkat Mikrofon:**"]
        for i, dev in enumerate(devices):
            if dev['max_input_channels'] > 0:
                mark = " (Aktif)" if i == selected_mic_index else ""
                lines.append(f"`{i}` - {dev['name']}{mark}")
        lines.append("\nKetik `!mic <nomor>` untuk memilih mikrofon (contoh: `!mic 1`).")
        await ctx.send("\n".join(lines))
        return

    if 0 <= index < len(devices) and devices[index]['max_input_channels'] > 0:
        selected_mic_index = index
        await ctx.send(f"Mikrofon diubah ke: `{devices[index]['name']}`")
        if active_mic_listener and ctx.voice_client and stt_enabled:
            active_mic_listener.stop()
            active_mic_listener = LocalMicListener(bot, ctx.channel, ctx.guild, ctx.author, selected_mic_index)
    else:
        await ctx.send("Nomor mikrofon tidak valid! Ketik `!mic` untuk melihat daftar.")

@bot.command()
async def memory(ctx):
    l2_lines = read_existing_l2_profile()
    l2_text = "\n".join(l2_lines[-10:]) if l2_lines else "_Belum ada profil permanen._"

    today_l3 = os.path.join(KNOWLEDGE_DIR, f"L3_episodic_{datetime.now().strftime('%Y-%m-%d')}.txt")
    if os.path.exists(today_l3):
        with open(today_l3, "r", encoding="utf-8") as f:
            l3_lines = [line.strip() for line in f if line.strip() and not line.startswith("[")]
        l3_text = "\n".join(l3_lines[-10:]) if l3_lines else "_Belum ada kejadian penting hari ini._"
    else:
        l3_text = "_Belum ada kejadian penting hari ini._"

    l4_status = get_l4_working_status(ctx.channel.id) or "_Tidak ada aktivitas sementara._"

    msg = (
        f"**[L2 — User Profile (Jangka Panjang)]**\n{l2_text}\n\n"
        f"**[L3 — Episodic Memory (Hari Ini)]**\n{l3_text}\n\n"
        f"**[L4 — Working Status (Sementara)]**\n{l4_status}"
    )
    await ctx.send(msg[:1950])

@bot.command()
async def leave(ctx):
    global active_mic_listener, active_vc_text_channel
    if active_mic_listener:
        active_mic_listener.stop()
        active_mic_listener = None

    active_vc_text_channel = None
    if ctx.voice_client:
        await ctx.voice_client.disconnect()
        await ctx.send("Berhasil keluar dari voice channel.")
    else:
        await ctx.send("Bot sedang tidak berada di Voice Channel.")

@bot.command()
async def reset(ctx):
    channel_id = ctx.channel.id
    if channel_id in conversation_history:
        conversation_history[channel_id] = []
    if channel_id in working_status:
        del working_status[channel_id]
    await ctx.send("Working memory (L4) cleared! Let's start fresh~")

@bot.command()
async def syncrag(ctx):
    await ctx.send("Memeriksa file baru untuk database RAG...")
    await asyncio.to_thread(build_knowledge_base)
    await ctx.send("Database RAG selesai diperbarui!")

@bot.command()
async def search(ctx, *, arg: str = "on"):
    global search_enabled
    clean_arg = arg.strip().lower()

    if clean_arg == "on":
        search_enabled = True
        await ctx.send("🌐 **Web Search: ON** (Otomatis mencari info terkini saat trigger cocok).")
    elif clean_arg == "off":
        search_enabled = False
        if "web_search" in sys.modules:
            sys.modules["web_search"].unload_search_module()
        await ctx.send("💤 **Web Search: OFF** (Modul dihapus dari RAM).")
    else:
        await process_liana_reply(
            channel=ctx.channel,
            guild=ctx.guild,
            author=ctx.author,
            prompt=f"!search {arg}",
            from_voice=False
        )

@bot.event
async def on_message(message):
    if message.author == bot.user:
        return

    await bot.process_commands(message)

    if bot.user.mentioned_in(message):
        prompt = message.content.replace(f'<@{bot.user.id}>', '').strip()
        if not prompt:
            prompt = "Hello!"
        await process_liana_reply(
            channel=message.channel,
            guild=message.guild,
            author=message.author,
            prompt=prompt,
            from_voice=False
        )

@bot.event
async def on_command_error(ctx, error):
    if isinstance(error, commands.CommandNotFound):
        return
    raise error

# Jalankan bot Discord di background thread agar GUI Desktop tetap lancar di main thread
def start_discord_bot():
    bot.run(TOKEN)

discord_thread = threading.Thread(target=start_discord_bot, daemon=True)
discord_thread.start()

# Jalankan Desktop Companion di Main Thread Windows
desktop_pet.run()