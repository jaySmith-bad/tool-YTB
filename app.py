import os
print("Importing libraries...")
import cv2
import json
import torch
from faster_whisper import WhisperModel
import asyncio
import edge_tts
import shutil
import re
import time
import numpy as np
# --- PATCH NUMPY LOAD FOR PICKLE SUPPORT ---
# Fix lỗi "This file contains pickled (object) data" khi load voices.json/bin
original_load = np.load
np.load = lambda *args, **kwargs: original_load(*args, allow_pickle=True, **kwargs)

import gradio as gr
import requests # Thêm requests để gọi API ElevenLabs
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Import MoviePy SAU các thư viện ML để tránh conflict DLL
from moviepy.video.io.VideoFileClip import VideoFileClip
from moviepy.audio.io.AudioFileClip import AudioFileClip
from moviepy.audio.AudioClip import CompositeAudioClip
from moviepy.video.compositing.CompositeVideoClip import CompositeVideoClip
try:
    from moviepy.video.compositing.CompositeVideoClip import concatenate_videoclips
except ImportError:
    try:
        from moviepy.video.compositing.concatenate import concatenate_videoclips
    except ImportError:
        concatenate_videoclips = None

from moviepy.video.VideoClip import ColorClip

# Import FX thủ công để tránh lỗi
try:
    from moviepy.video.fx.TimeMirror import TimeMirror
    from moviepy.video.fx.MultiplySpeed import MultiplySpeed
    vfx = type('vfx', (), {'TimeMirror': TimeMirror, 'MultiplySpeed': MultiplySpeed})
except ImportError:
    try:
        import moviepy.video.fx.all as vfx
    except ImportError:
        print("Warning: Could not import vfx")
        vfx = None

try:
    from moviepy.video.VideoClip import TextClip
except ImportError:
    TextClip = None
import math
from mutagen.mp3 import MP3
from deep_translator import GoogleTranslator
import soundfile as sf
from kokoro_onnx import Kokoro
import urllib.request
from tqdm import tqdm

# Tắt cảnh báo Symlink của HuggingFace trên Windows
print("Libraries imported. Configuring environment...")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_OFFLINE"] = "0" # Đảm bảo vẫn có thể tải nếu cần

# Cấu hình đường dẫn
BASE_DIR = Path(__file__).parent.absolute()
CORRECTIONS_FILE = BASE_DIR / "corrections.json"

def load_corrections():
    """Tải từ điển sửa lỗi từ file JSON"""
    if not CORRECTIONS_FILE.exists():
        default_dict = {
            "gour": "Gargantua",
            "hố đen gour": "Gargantua",
            "Interstella": "Interstellar",
            "jayan Thomas": "Dylan Thomas",
            "MF": "Murph",
            "giáo sư John": "Professor Brand",
            "Imax": "IMAX"
        }
        with open(CORRECTIONS_FILE, "w", encoding="utf-8") as f:
            json.dump(default_dict, f, ensure_ascii=False, indent=4)
        return default_dict
    
    try:
        with open(CORRECTIONS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Lỗi khi tải {CORRECTIONS_FILE}: {e}")
        return {}

FIX_DICT = load_corrections()
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Đang sử dụng thiết bị: {device}")

# --- QUẢN LÝ MODEL WHISPER ---
WHISPER_MODELS = [
    "tiny", "base", "small", "medium", 
    "large-v1", "large-v2", "large-v3", "large-v3-turbo",
    "distil-large-v2", "distil-medium.en", "distil-small.en"
]
whisper_model = None
current_model_size = None

def get_whisper_model(model_size="medium"):
    global whisper_model, current_model_size
    
    # Nếu model đã tải đúng loại thì dùng luôn
    if whisper_model is not None and current_model_size == model_size:
        return whisper_model
        
    print(f"🔄 Đang tải model faster-whisper '{model_size}' (Device: {device})...")
    
    # compute_type: "float16" cho GPU, "int8" hoặc "float32" cho CPU
    compute_type = "float16" if device == "cuda" else "int8"
    
    try:
        # Giải phóng VRAM nếu đang có model cũ
        if whisper_model is not None:
            del whisper_model
            import gc
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
                
        whisper_model = WhisperModel(model_size, device=device, compute_type=compute_type)
        current_model_size = model_size
        print(f"✅ Đã tải xong model '{model_size}'!")
    except Exception as e:
        print(f"⚠️ Lỗi tải model {model_size}: {e}. Chuyển sang cấu hình CPU/int8 an toàn...")
        try:
            whisper_model = WhisperModel(model_size, device="cpu", compute_type="int8")
            current_model_size = model_size
            print(f"✅ Đã tải xong model '{model_size}' (CPU Mode)!")
        except Exception as e2:
            print(f"❌ Không thể tải model: {e2}")
            return None
            
    return whisper_model

# Khởi tạo model mặc định (Medium cho cân bằng)
# Không tải ngay lập tức để tiết kiệm RAM khi khởi động, chỉ tải khi cần
# whisper_model = get_whisper_model("medium")

print("Đang tải model Sentence-Transformer 'paraphrase-multilingual-MiniLM-L12-v2'...")
embed_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2', device=device)

# Cấu hình đường dẫn
OUTPUT_DIR = BASE_DIR / "exported_frames"
MATCH_OUTPUT_DIR = BASE_DIR / "ai_matched_output"
VIDEO_CLIPS_DIR = MATCH_OUTPUT_DIR / "video_clips" # Thư mục chứa các clip con
SCRIPT_FILE = BASE_DIR / "script.json"
AUDIO_FILE = BASE_DIR / "full_audio.mp3"
PROCESSED_VIDEO = BASE_DIR / "processed_video.mp4"
VOICE = "en-US-AndrewNeural" # Giọng Andrew của Mỹ
# Cấu hình EdgeTTS Presets (Giọng + Tốc độ + Cao độ)
VOICE_PRESETS = {
    "Andrew (Mặc định)": {
        "voice": "en-US-AndrewNeural",
        "rate": "+0%",
        "pitch": "+0Hz"
    },
    "Christopher (Vũ trụ/Kể chuyện - Trầm ấm)": {
        "voice": "en-US-ChristopherNeural",
        "rate": "-10%", # Đọc chậm rãi hơn
        "pitch": "-5Hz" # Giọng trầm hơn
    },
    "Eric (Tin tức/Mạnh mẽ)": {
        "voice": "en-US-EricNeural",
        "rate": "+0%",
        "pitch": "+0Hz"
    },
    "Guy (Đời thường/Nam tính)": {
        "voice": "en-US-GuyNeural",
        "rate": "+0%",
        "pitch": "-2Hz"
    },
    "Brian (Anh - Quý tộc/Tài liệu)": {
        "voice": "en-US-BrianNeural", # Brian thường được dùng cho phim tài liệu kiểu BBC
        "rate": "-5%",
        "pitch": "+0Hz"
    }
}

# Cấu hình ElevenLabs
ELEVENLABS_API_KEY = "" # Sẽ được nhập từ UI
ELEVENLABS_VOICE_ID = "JBFqnCBsd6RMkjVDRZzb" # Default voice (George)

# --- CẤU HÌNH ---
# Tắt các hiệu ứng hình ảnh né bản quyền theo logic mới
INTRO_MARGIN = 0 
OUTRO_MARGIN = 0 
ZOOM_CROP_FACTOR = 0.0
HORIZONTAL_FLIP = False

# Tự động hóa Speed Voice (WPM)
ENABLE_AUTO_WPM = True 
DEFAULT_ANDREW_WPM = 155 
WPM_SAFETY_MARGIN = 0.85  # Chỉnh về 0.85 để audio cố gắng lấp đầy 85% thời gian video (Safe Zone)
GLOBAL_VIDEO_RATE = "+0%" # Tốc độ chuẩn được học từ cảnh đầu tiên của video gốc

# --- CẤU HÌNH CẢM XÚC GIỌNG NÓI ---
VOICE_MODES = {
    "bình thường": {"rate": "+0%", "pitch": "+0Hz"},
    "trầm": {"rate": "-5%", "pitch": "-10Hz"},
    "nhanh": {"rate": "+15%", "pitch": "+0Hz"},
    "hào hứng": {"rate": "+10%", "pitch": "+5Hz"},
    "buồn": {"rate": "-10%", "pitch": "-5Hz"}
}
MANUAL_SKIP_RANGES = [
    # (start_seconds, end_seconds)
    # (600, 615), # Ví dụ: Né đoạn từ phút thứ 10 đến 10:15 có logo ẩn
]

def calculate_wpm_rate(text, target_duration):
    """
    Tính toán tham số 'rate' cho edge-tts dựa trên số chữ và thời gian mục tiêu.
    Target_duration là thời lượng visual của đoạn video đó.
    """
    if not ENABLE_AUTO_WPM or target_duration <= 0:
        return "+0%"
        
    word_count = len(text.split())
    if word_count == 0:
        return "+0%"
        
    # Tính WPM cần thiết để lấp đầy target_duration
    # Thêm WPM_SAFETY_MARGIN để audio ngắn hơn video một chút (mượt hơn)
    effective_duration = target_duration * WPM_SAFETY_MARGIN
    required_wpm = (word_count / effective_duration) * 60
    
    # Tính tỷ lệ % so với WPM mặc định
    rate_percent = ((required_wpm / DEFAULT_ANDREW_WPM) - 1) * 100
    
    # Giới hạn an toàn để giọng không bị biến dạng quá mức (-30% đến +50%)
    rate_percent = max(-30, min(50, rate_percent))
    
    sign = "+" if rate_percent >= 0 else ""
    return f"{sign}{int(rate_percent)}%"

def calculate_kokoro_speed(text, target_duration):
    """
    Tính toán tham số 'speed' cho Kokoro TTS dựa trên độ dài video.
    Sử dụng thuật toán WPM tương tự như EdgeTTS để đồng bộ.
    """
    if not ENABLE_AUTO_WPM or target_duration <= 0:
        return 1.0
        
    word_count = len(text.split())
    if word_count == 0:
        return 1.0
        
    # Tính WPM cần thiết để lấp đầy target_duration (tương tự logic cũ)
    effective_duration = target_duration * WPM_SAFETY_MARGIN
    required_wpm = (word_count / effective_duration) * 60
    
    # Sử dụng Base WPM chung (155) để đồng nhất với EdgeTTS
    base_wpm = DEFAULT_ANDREW_WPM 
    
    # Tính tỷ lệ Speed (Required / Base)
    # Ví dụ: Cần 200 WPM, Base 150 WPM -> Speed = 1.33x
    speed = required_wpm / base_wpm
    
    # Giới hạn speed an toàn (0.8x - 1.25x) để giọng không bị méo
    # Nếu cần nhanh hơn 1.25x -> Sẽ dùng Video Slow Motion để bù lại
    # Nếu cần chậm hơn 0.8x -> Sẽ dùng Video Speed Up để bù lại
    return max(0.8, min(1.25, speed))

def generate_elevenlabs_audio(text, output_path, api_key, voice_id):
    """
    Tạo audio bằng ElevenLabs API.
    """
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    headers = {
        "Accept": "audio/mpeg",
        "Content-Type": "application/json",
        "xi-api-key": api_key
    }
    data = {
        "text": text,
        "model_id": "eleven_multilingual_v2",
        "voice_settings": {
            "stability": 0.5,
            "similarity_boost": 0.75
        }
    }
    
    response = requests.post(url, json=data, headers=headers)
    
    if response.status_code == 200:
        with open(output_path, 'wb') as f:
            f.write(response.content)
        return True
    else:
        print(f"Lỗi ElevenLabs: {response.status_code} - {response.text}")
        return False

def ensure_dir_exists(directory, cleanup=True):
    directory = Path(directory)
    if cleanup and directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)

# --- KHỞI TẠO ---
# Mã màu Terminal
class Colors:
    RED = '\033[91m'
    RESET = '\033[0m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'

def is_mostly_english(text):
    """Kiểm tra xem văn bản có phải chủ yếu là tiếng Anh (ASCII) không"""
    try:
        text.encode('ascii')
        return True
    except UnicodeEncodeError:
        return False

def safe_translate_for_tts(text, target_voice):
    """
    Dịch thông minh cho TTS:
    - Nếu Giọng Đọc là Tiếng Anh: Tự động dịch MỌI ngôn ngữ (Việt, Trung, Nhật...) sang Anh.
    - Nếu Văn bản đã là Tiếng Anh (ASCII): Giữ nguyên.
    - Fallback: Nếu lỗi thì dùng text gốc.
    """
    # Các giọng Kokoro đều là tiếng Anh (Mỹ/Anh)
    is_en_voice = target_voice.startswith("en-") or target_voice in ["af_sky", "af_bella", "af_nicole", "af_sarah", "am_adam", "am_michael", "bm_george", "bm_lewis"]

    # Nếu giọng đọc là Tiếng Anh
    if is_en_voice:
        # Nếu văn bản đã là tiếng Anh (chỉ chứa ký tự ASCII cơ bản) -> Không cần dịch
        if is_mostly_english(text):
            return text
            
        # Nếu có ký tự lạ (Việt, Trung, Nhật...) -> DỊCH SANG TIẾNG ANH
        try:
            # Source='auto' để tự động nhận diện ngôn ngữ nguồn
            translator = GoogleTranslator(source='auto', target='en')
            translated = translator.translate(text)
            return apply_fixes(translated)
        except Exception as e:
            print(f"{Colors.RED}[LỖI DỊCH THUẬT]{Colors.RESET} Không thể dịch câu: \"{text[:50]}...\"")
            print(f"Chi tiết: {e}")
            print(f"{Colors.YELLOW}[FALLBACK]{Colors.RESET} Sử dụng bản gốc để tránh dừng tool.")
            return text

    # Mặc định trả về bản gốc nếu không thuộc các trường hợp trên
    return text

# --- CẤU HÌNH KOKORO TTS ---
KOKORO_MODEL_PATH = BASE_DIR / "kokoro-v0_19.onnx"
KOKORO_VOICES_BIN_PATH = BASE_DIR / "voices.bin"
KOKORO_VOICES_JSON_PATH = BASE_DIR / "voices.json"
kokoro_pipeline = None

def download_file(url, output_path):
    print(f"Đang tải {output_path.name} từ {url}...")
    try:
        urllib.request.urlretrieve(url, output_path)
        print("Tải xong!")
        return True
    except Exception as e:
        print(f"Lỗi tải file: {e}")
        return False

def get_kokoro_pipeline():
    global kokoro_pipeline
    if kokoro_pipeline is None:
        if not KOKORO_MODEL_PATH.exists():
            print("Model Kokoro chưa tồn tại. Đang tải...")
            download_file("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/kokoro-v0_19.onnx", KOKORO_MODEL_PATH)
        
        # Ưu tiên voices.bin, nếu không có thì thử voices.json
        voices_path = None
        if not KOKORO_VOICES_BIN_PATH.exists() and not KOKORO_VOICES_JSON_PATH.exists():
            print("Chưa có file voices. Đang tải voices.bin...")
            download_file("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/voices.bin", KOKORO_VOICES_BIN_PATH)
        
        if KOKORO_VOICES_BIN_PATH.exists():
            voices_path = KOKORO_VOICES_BIN_PATH
        elif KOKORO_VOICES_JSON_PATH.exists():
            voices_path = KOKORO_VOICES_JSON_PATH
        else:
            print("Không tìm thấy file voices.bin hoặc voices.json.")
            return None
            
        print(f"Đang khởi tạo Kokoro Pipeline với {voices_path.name}...")
        try:
            kokoro_pipeline = Kokoro(str(KOKORO_MODEL_PATH), str(voices_path))
            print("Kokoro Pipeline đã sẵn sàng!")
        except Exception as e:
            print(f"Lỗi khởi tạo Kokoro: {e}")
            return None
    return kokoro_pipeline

# --- TIỆN ÍCH SRT & DỊCH ---
async def calculate_clips_needed(line_text, line_id, target_duration=0, tts_provider="EdgeTTS", elevenlabs_key="", elevenlabs_voice_id="", voice_preset="Andrew (Mặc định)", kokoro_voice="af_sky"):
    """
    Tạo Audio cho một câu thoại.
    Hỗ trợ EdgeTTS, ElevenLabs và Kokoro TTS.
    """
    # Xử lý text (Bỏ ID nếu có dạng 'ID|Nội dung')
    clean_text = line_text
    if "|" in line_text:
        clean_text = line_text.split("|", 1)[1].strip()
    
    # 0. XỬ LÝ TỐC ĐỘ (RATE) - Chỉ áp dụng cho EdgeTTS
    current_rate = "+0%"
    current_pitch = "+0Hz"
    selected_voice = VOICE # Default
    
    if tts_provider == "EdgeTTS":
        # Lấy thông tin Preset
        if voice_preset in VOICE_PRESETS:
            preset = VOICE_PRESETS[voice_preset]
            selected_voice = preset["voice"]
            current_rate = preset["rate"]
            current_pitch = preset["pitch"]
        
        # Ưu tiên 1: Tag cảm xúc thủ công [nhanh], [trầm]...
        match_tag = re.search(r"\[(.*?)\]", clean_text)
        if match_tag:
            tag_name = match_tag.group(1).lower().strip()
            if tag_name in VOICE_MODES:
                current_rate = VOICE_MODES[tag_name]["rate"]
                current_pitch = VOICE_MODES[tag_name]["pitch"]
                clean_text = clean_text.replace(match_tag.group(0), "").strip()
                print(f"Câu {line_id}: Tag thủ công '{tag_name}' -> Rate: {current_rate}")
        # Ưu tiên 2: Tự động tính toán theo WPM cho TỪNG CÂU để khớp 100% thời lượng video
        elif ENABLE_AUTO_WPM and target_duration > 0:
            # Lưu ý: WPM cần tính dựa trên tốc độ cơ bản của giọng đã chọn
            # Tuy nhiên để đơn giản, ta tính delta so với chuẩn
            current_rate = calculate_wpm_rate(clean_text, target_duration)
            print(f"Câu {line_id}: Tự động WPM theo từng đoạn (Target: {target_duration:.2f}s) -> Rate: {current_rate}")

    # 1. Tạo Audio TTS
    audio_filename = f"ai_audio_{line_id:03d}.mp3"
    audio_path = MATCH_OUTPUT_DIR / audio_filename
    
    # Dùng selected_voice thay vì VOICE mặc định
    tts_text = safe_translate_for_tts(clean_text, selected_voice)
    
    # --- KOKORO TTS ---
    if tts_provider == "KokoroTTS":
        # Tự động tính toán speed nếu ENABLE_AUTO_WPM được bật
        current_speed = 1.0
        if ENABLE_AUTO_WPM and target_duration > 0:
            current_speed = calculate_kokoro_speed(tts_text, target_duration)
            print(f"Câu {line_id}: Kokoro Auto-Speed -> {current_speed:.2f}x (Target: {target_duration:.2f}s)")
            
        print(f"Câu {line_id}: Đang tạo Kokoro TTS ({kokoro_voice}) - Speed: {current_speed:.2f}x...")
        pipeline = get_kokoro_pipeline()
        if pipeline:
            try:
                # Kokoro sinh ra (audio_data, sample_rate)
                # audio_data là numpy array float32
                audio_data, sample_rate = pipeline.create(tts_text, voice=kokoro_voice, speed=current_speed, lang="en-us")
                
                # Lưu file .mp3 hoặc .wav
                # soundfile thường lưu wav, ta có thể lưu wav rồi convert mp3 hoặc để moviepy tự xử
                # Để đồng bộ, ta lưu wav trước
                wav_path = str(audio_path).replace(".mp3", ".wav")
                sf.write(wav_path, audio_data, sample_rate)
                
                # Convert sang MP3 nếu cần (hoặc dùng luôn wav)
                # MoviePy đọc được wav, nhưng ta đã đặt tên mp3 ở trên
                # Ta sẽ dùng wav luôn cho chất lượng
                audio_path = Path(wav_path) 
            except Exception as e:
                print(f"Lỗi Kokoro TTS: {e}. Fallback về EdgeTTS.")
                tts_provider = "EdgeTTS"
        else:
            print("Không tải được Kokoro Pipeline. Fallback về EdgeTTS.")
            tts_provider = "EdgeTTS"

    # --- ELEVENLABS ---
    if tts_provider == "ElevenLabs" and elevenlabs_key:
        print(f"Câu {line_id}: Đang gọi API ElevenLabs...")
        success = generate_elevenlabs_audio(tts_text, str(audio_path), elevenlabs_key, elevenlabs_voice_id)
        if not success:
            print(f"Fallback về EdgeTTS cho câu {line_id} do lỗi ElevenLabs.")
            tts_provider = "EdgeTTS" # Fallback
    
    if tts_provider == "EdgeTTS":
        # Nghỉ ngắn giữa các yêu cầu để tránh bị server chặn (Rate Limit)
        await asyncio.sleep(0.5)
        
        max_retries = 3
        for attempt in range(max_retries):
            try:
                communicate = edge_tts.Communicate(tts_text, selected_voice, rate=current_rate, pitch=current_pitch)
                await communicate.save(str(audio_path))
                break # Thành công
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 2
                    print(f"{Colors.YELLOW}Câu {line_id}: Lỗi kết nối TTS (Lần {attempt+1}/{max_retries}). Thử lại sau {wait_time}s...{Colors.RESET}")
                    await asyncio.sleep(wait_time)
                else:
                    print(f"{Colors.RED}Câu {line_id}: Thất bại hoàn toàn sau {max_retries} lần thử.{Colors.RESET}")
                    raise e
    
    # 2. Lấy độ dài thực tế
    duration_audio = get_audio_duration(str(audio_path))
    
    print(f"Câu {line_id}: Audio ({tts_provider}) {duration_audio:.2f}s.")
    
    return audio_path, duration_audio, 1

def apply_fixes(text):
    """Thay thế các từ sai bằng từ chuẩn theo dictionary"""
    fixed_text = text
    for wrong, right in FIX_DICT.items():
        pattern = re.compile(re.escape(wrong), re.IGNORECASE)
        fixed_text = pattern.sub(right, fixed_text)
    return fixed_text

def add_kokoro_emotion(text):
    """
    Tự động thêm dấu câu để tăng cảm xúc cho Kokoro TTS.
    - Thêm dấu chấm lửng (...) vào các cụm từ ngắn.
    - Ngắt nhịp các câu dài bằng dấu phẩy.
    """
    # Nếu câu quá ngắn (< 5 từ), thêm dấu chấm lửng để tạo độ sâu
    if len(text.split()) < 5 and not text.endswith("..."):
        if text.endswith("."):
            return text[:-1] + "..."
        return text + "..."
        
    # Thay thế dấu phẩy thường bằng dấu chấm lửng nếu câu dài để ngắt nhịp rõ hơn
    if len(text.split()) > 15:
        text = text.replace(", ", "... ")
        
    return text

# --- QUẢN LÝ QUY TẮC RÚT GỌN ---
SHORTEN_RULES_FILE = BASE_DIR / "shorten_rules.json"

def load_shorten_rules():
    """Tải từ điển rút gọn từ file JSON"""
    if not SHORTEN_RULES_FILE.exists():
        # Fallback to hardcoded defaults if file missing
        return SAFE_REPLACEMENTS
    
    try:
        with open(SHORTEN_RULES_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Lỗi khi tải {SHORTEN_RULES_FILE}: {e}")
        return SAFE_REPLACEMENTS

# Default hardcoded rules (fallback)
SAFE_REPLACEMENTS = {
    "in order to": "to",
    "is able to": "can",
    "are able to": "can",
    "was able to": "could",
    "were able to": "could",
    "smashed out": "created",
    "knocked out": "created",
    "miniature baby": "micro", 
    "thought they found": "expected",
    "thought they had discovered": "expected",
    "unexpectedly discovered": "found",
    "a couple of": "some",
    "a lot of": "many",
    "plenty of": "many",
    "as a result of": "due to",
    "at the present time": "now",
    "at this point in time": "now",
    "in the event that": "if",
    "on the occasion of": "when",
    "by means of": "by",
    "for the purpose of": "for",
    "with the exception of": "except",
    "in the near future": "soon",
    "at that time": "then",
    "prior to": "before",
    "subsequent to": "after",
    "utilized": "used",
    "utilize": "use",
    "demonstrate": "show",
    "approximately": "about",
    "consequently": "so",
    "furthermore": "also",
    "moreover": "also",
    "nevertheless": "however",
    "therefore": "so",
    "initially": "first",
    "ultimately": "finally",
    "verify": "check",
    "purchase": "buy",
    "attempt": "try",
    "participate": "join",
    "provide": "give",
    "require": "need",
    "regarding": "about",
    "concerning": "about",
    "an even more terrifying": "a scarier",
    "even more terrifying": "scarier",
    "has been filled with": "is full of",
    "since the day it was born": "since birth",
    "tens of billions of": "billions of",
    "produce no gravity": "have no gravity",
    "distort space and time": "warp spacetime",
    "an scarier": "a scarier"
}

USELESS_FILLERS = [
    "very", "really", "just", "actually", "basically", "literally", "totally", 
    "completely", "absolutely", "essentially", "seriously", "honestly", "frankly",
    "somewhat", "kind of", "sort of", "pretty", "quite", "rather", "fairly",
    "definitely", "certainly", "indeed", "anyway", "anyhow", "well", "so", 
    "you know", "i mean", "like", "okay", "right", "look", "listen"
]

def translate_vi_to_en_script(vi_srt_content):
    """
    Dịch nội dung SRT Tiếng Việt sang kịch bản Tiếng Anh chuẩn, giữ nguyên 1-1 theo từng dòng SRT.
    Không còn tự động cắt giảm từ, user sẽ tự chỉnh sửa script thủ công để khớp visual.
    """
    global FIX_DICT
    FIX_DICT = load_corrections()
    
    if not vi_srt_content or len(vi_srt_content.strip()) < 10:
        return "", "Lỗi: Nội dung Tiếng Việt quá ngắn hoặc trống."
    
    try:
        segments = parse_srt(vi_srt_content)
        if not segments:
            return "", "Lỗi: Không thể phân tích định dạng SRT Tiếng Việt."
        
        # Không dùng AI chuẩn hóa để tránh làm lệch visual
        # Dịch trực tiếp từng segment để đảm bảo 1-1 mapping
        translator = GoogleTranslator(source='auto', target='en')
        translated_sentences = []
        
        print(f"Đang dịch {len(segments)} đoạn SRT sang Tiếng Anh (Mapping 1-1 & Manual Mode)...")
        for seg in tqdm(segments):
            text = seg["text"].strip()
            if not text: 
                translated_sentences.append("")
                continue
            
            # Tính thời lượng để tính tốc độ đọc
            duration = seg["end"] - seg["start"]
            word_budget = int(duration * 2.5) # Chỉ dùng để tham khảo cảnh báo
            
            try:
                # 1. Sửa lỗi tên riêng trước khi dịch
                fixed_vi = apply_fixes(text)
                
                # 2. Dịch thô
                raw_en = translator.translate(fixed_vi)
                
                # 3. KHÔNG CÒN TỰ ĐỘNG THAY THẾ TỪ (Theo yêu cầu user)
                final_en = raw_en
                
                # 4. Thêm cảm xúc cho Kokoro (Vẫn giữ để giọng đọc hay hơn)
                en_text_emotional = add_kokoro_emotion(final_en)
                
                # CẢNH BÁO TỐC ĐỘ: Nếu vẫn quá dài, tính toán tốc độ cần thiết
                final_words = len(en_text_emotional.split())
                if final_words > word_budget:
                    # Tốc độ đọc cần thiết để khớp (WPM chuẩn ~ 150 -> 2.5 words/s)
                    needed_speed = (final_words / duration) / 2.5
                    if needed_speed > 1.25:
                        print(f"⚠️ Cảnh báo: Câu '{final_en[:30]}...' vẫn quá dài ({final_words} từ / {duration}s). Tốc độ đọc sẽ tăng lên {needed_speed:.2f}x.")
                
                translated_sentences.append(en_text_emotional)
            except Exception as e:
                print(f"Lỗi dịch đoạn: {e}")
                translated_sentences.append(text) # Fallback giữ nguyên
        
        final_script = "\n\n".join(translated_sentences)
        return final_script, f"Thành công! Đã tạo kịch bản với {len(translated_sentences)} câu (Khớp 1-1 với SRT)."
        
    except Exception as e:
        return "", f"Lỗi hệ thống: {str(e)}"

def format_time(seconds):
    """Chuyển đổi giây (float) sang định dạng SRT: HH:MM:SS,mmm"""
    td = float(seconds)
    hours = int(td // 3600)
    minutes = int((td % 3600) // 60)
    seconds_int = int(td % 60)
    milliseconds = int((td % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds_int:02d},{milliseconds:03d}"

def convert_to_srt(segments):
    """Chuyển đổi danh sách segments từ Whisper sang chuỗi văn bản SRT"""
    srt_output = ""
    for i, seg in enumerate(segments):
        start = format_time(seg["start"])
        end = format_time(seg["end"])
        text = seg["text"].strip()
        srt_output += f"{i+1}\n{start} --> {end}\n{text}\n\n"
    return srt_output

def time_to_seconds(time_str):
    """Chuyển đổi định dạng SRT HH:MM:SS,mmm hoặc HH:MM:SS.mmm sang số giây (float)"""
    time_str = time_str.replace(',', '.') # Chấp nhận cả dấu phẩy và dấu chấm
    parts = time_str.split(':')
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    return 0.0

def parse_srt(srt_content):
    """Dùng Regex mạnh mẽ để tách Start Time, End Time, và Text từ nội dung SRT"""
    segments = []
    # Pattern: HH:MM:SS,mmm --> HH:MM:SS,mmm theo sau là text
    # Pattern này chấp nhận cả dấu phẩy và dấu chấm, và lấy text cho đến block tiếp theo
    pattern = re.compile(r"(\d{2}:\d{2}:\d{2}[,.]\d{3}) --> (\d{2}:\d{2}:\d{2}[,.]\d{3})\s*(.*?)(?=\n\s*\n\d+\n\d{2}:|\n\d{2}:|\Z)", re.DOTALL)
    
    matches = pattern.findall(srt_content)
    
    for i, match in enumerate(matches):
        start_str, end_str, text = match
        try:
            segments.append({
                "id": i + 1,
                "start": time_to_seconds(start_str),
                "end": time_to_seconds(end_str),
                "text": text.strip()
            })
        except Exception as e:
            print(f"Lỗi khi parse block thứ {i+1}: {e}")
            
    return segments

def preprocess_subtitles(segments):
    """
    Semantic-Aware Subtitle Merger: Gộp các segment dựa trên ngữ cảnh, từ ghép và logic câu hoàn chỉnh.
    Đặc biệt xử lý các trường hợp từ bị cắt đôi (như "phát" ... "hiện") và các đoạn overlap.
    """
    if not segments:
        return []
    
    merged_segments = []
    current_seg = None
    
    # Cấu hình ngưỡng thông minh hơn cho câu dài
    MAX_DURATION = 25.0      # Cho phép câu dài tối đa 25s để lấy trọn ý như phim Recap
    MAX_WORDS = 60           # Cho phép tối đa 60 từ
    SILENCE_THRESHOLD = 1.2  # Chỉ tách khi khoảng lặng > 1.2s
    
    # Danh sách các từ nối hoặc từ thường đứng đầu/giữa cụm từ (không nên đứng cuối câu)
    CONNECTING_WORDS = {
        "và", "với", "của", "là", "đã", "đang", "sẽ", "phát", "vừa", "nhưng", 
        "vì", "nên", "cho", "để", "ở", "tại", "khi", "mà", "cùng", "từ", "ra",
        "thì", "đó", "này", "những", "các", "một", "vào", "lên", "xuống"
    }

    for i, seg in enumerate(segments):
        text = seg["text"].strip()
        if not text: continue
        
        start = seg["start"]
        end = seg["end"]
        
        if current_seg is None:
            current_seg = {
                "start": start,
                "end": end,
                "text": text
            }
        else:
            # 1. Tính toán các thông số
            gap = start - current_seg["end"]
            combined_text = current_seg["text"] + " " + text
            word_count = len(combined_text.split())
            duration = end - current_seg["start"]
            
            # Lấy từ cuối cùng của đoạn hiện tại (để check từ ghép bị cắt)
            last_word = current_seg["text"].split()[-1].lower().strip(".,!?") if current_seg["text"].split() else ""
            
            # 2. Logic quyết định gộp hay tách (Ưu tiên câu dài)
            # Chỉ tách khi có dấu chấm kết thúc câu (. ! ?) HOẶC khoảng lặng quá lớn
            has_full_stop = re.search(r'[.!?]\s*$', current_seg["text"])
            
            # Kiểm tra xem có phải là từ nối không
            is_connecting = last_word in CONNECTING_WORDS
            
            # Kiểm tra overlap (gap âm hoặc rất nhỏ)
            is_overlap = gap < 0.2
            
            # ĐIỀU KIỆN TÁCH MỚI:
            # 1. Phải có dấu chấm kết thúc (.!?)
            # 2. VÀ (Khoảng lặng đủ lớn HOẶC câu tiếp theo viết hoa)
            # 3. VÀ Không phải từ nối, không overlap
            should_split = (
                has_full_stop and 
                (gap > 0.5 or (text[0].isupper() if text else False)) and 
                not is_connecting and 
                not is_overlap
            )
            
            # Bổ sung: Nếu không có dấu chấm nhưng im lặng quá lâu (ngắt cảnh) thì vẫn tách
            if gap > SILENCE_THRESHOLD:
                should_split = True
                
            # Cưỡng ép tách nếu câu đã quá dài (bảo vệ bộ nhớ render)
            if duration > MAX_DURATION or word_count > MAX_WORDS:
                should_split = True

            if should_split:
                merged_segments.append(current_seg)
                current_seg = {
                    "start": start,
                    "end": end,
                    "text": text
                }
            else:
                # Gộp tiếp: Cập nhật text và lấy end xa nhất (xử lý cả overlap)
                current_seg["text"] = combined_text
                current_seg["end"] = max(current_seg["end"], end)
                
    if current_seg:
        merged_segments.append(current_seg)
        
    return merged_segments

# --- GIAI ĐOẠN 1: PHÂN TÍCH VIDEO (WHISPER) ---
def analyze_video_with_whisper(video_path, context_keywords="", model_size="medium"):
    if not video_path or not os.path.exists(video_path):
        return "", "Lỗi: Đường dẫn video không hợp lệ hoặc không tồn tại."
    
    # Chuẩn hóa đường dẫn
    video_path = video_path.strip().strip('"')
    
    ensure_dir_exists(OUTPUT_DIR)
    
    # Transcribe bằng faster-whisper
    print(f"Đang phân tích lời thoại từ: {video_path}...")
    if context_keywords:
        print(f"Ngữ cảnh bổ trợ: {context_keywords}")
        
    try:
        # Tải model Whisper (Dynamic)
        # Sử dụng get_whisper_model để quản lý VRAM hiệu quả
        model = get_whisper_model(model_size)
        if model is None:
            return "", "Lỗi: Không thể tải Whisper Model (Kiểm tra VRAM/CPU)."

        # beam_size=5 để cải thiện kết quả, language=None để tự động nhận diện
        # initial_prompt giúp AI định hướng từ vựng và chính tả theo ngữ cảnh
        segments_gen, info = model.transcribe(
            video_path, 
            beam_size=5, 
            initial_prompt=context_keywords if context_keywords else "Đây là một đoạn phim có lời thoại chuẩn tiếng Việt."
        )
        
        duration = info.duration
        print(f"Tổng thời lượng video: {duration:.2f}s (Ngôn ngữ detected: {info.language})")
        
        raw_segments = []
        with tqdm(total=duration, unit="s", desc="Whisper Transcribing") as pbar:
            last_pos = 0
            for s in segments_gen:
                raw_segments.append({
                    "start": s.start,
                    "end": s.end,
                    "text": s.text
                })
                # Cập nhật progress bar theo thời điểm kết thúc của segment
                pbar.update(s.end - last_pos)
                last_pos = s.end
            
            # Đảm bảo pbar đạt 100% nếu segment cuối chưa tới duration
            if last_pos < duration:
                pbar.update(duration - last_pos)
                last_pos = duration

        # Áp dụng Smart Subtitle Merger (Cách A) để gộp các câu vụn thành câu hoàn chỉnh
        merged_segments = preprocess_subtitles(raw_segments)
        
    except Exception as e:
        return "", f"Lỗi khi transcribe: {str(e)}"
    
    # Chuyển đổi sang định dạng SRT
    srt_content = convert_to_srt(merged_segments)
    
    return srt_content, f"Thành công! Phát hiện {len(merged_segments)} câu thoại."

def load_existing_srt(video_path, srt_file):
    if not video_path or not os.path.exists(video_path):
        return "", "Lỗi: Đường dẫn video không hợp lệ hoặc không tồn tại."
    
    if srt_file is None:
        return "", "Lỗi: Vui lòng upload file .SRT."
    
    try:
        with open(srt_file.name, "r", encoding="utf-8") as f:
            srt_content = f.read()
        
        # Parse SRT để xử lý gộp câu
        raw_segments = parse_srt(srt_content)
        if not raw_segments:
            return "", "Lỗi: File SRT không đúng định dạng hoặc trống."
            
        # Áp dụng Context-Aware Merger: Tự động gộp các câu vụn dựa trên khoảng lặng và độ dài
        # Ngay cả khi không có dấu câu, nó vẫn gộp được dựa trên Time Gap
        merged_segments = preprocess_subtitles(raw_segments)
        
        if len(merged_segments) < len(raw_segments):
            status_msg = f"Đã load {len(raw_segments)} câu, gộp thông minh thành {len(merged_segments)} câu dựa trên ngữ cảnh và khoảng lặng."
        else:
            status_msg = f"Đã load {len(raw_segments)} câu (Giữ nguyên định dạng gốc)."
            
        srt_content_merged = convert_to_srt(merged_segments)
            
        return srt_content_merged, status_msg
    except Exception as e:
        return "", f"Lỗi khi xử lý file SRT: {str(e)}"

def get_audio_duration(file_path):
    """Lấy thời lượng chính xác của file audio (Hỗ trợ MP3 & WAV)."""
    try:
        # Nếu là WAV (từ Kokoro), dùng soundfile
        if str(file_path).lower().endswith(".wav"):
            return sf.info(str(file_path)).duration
            
        # Nếu là MP3, dùng mutagen
        audio = MP3(file_path)
        return audio.info.length
    except Exception as e:
        print(f"Lỗi lấy thời lượng audio {file_path}: {e}")
        # Fallback dùng moviepy
        try:
            audio = AudioFileClip(str(file_path))
            duration = audio.duration
            audio.close()
            return duration
        except:
            return 0

def render_video_segment(video_path, segment_info, audio_path, output_path, video_format="Original"):
    """
    Natural Sync (Strict Perfection): Lấy đúng đoạn visual từ SRT (start -> end).
    Chỉ cho phép co giãn VIDEO trong khoảng [0.90 - 1.10] để đảm bảo độ hoàn hảo.
    Nếu vượt quá khoảng này sẽ báo lỗi để người dùng điều chỉnh Script.
    """
    try:
        full_video = VideoFileClip(video_path)
        start_t = segment_info["start"]
        end_t = segment_info["end"]
        original_duration = end_t - start_t
        
        # --- CẤU HÌNH KHOẢNG LẶNG (PADDING) ---
        PADDING_START = 0.5  # Khoảng lặng đầu video (giây)
        PADDING_END = 0.5    # Khoảng lặng cuối video (giây)
        
        # 1. Lấy độ dài tự nhiên của Audio gốc
        raw_audio_clip = AudioFileClip(str(audio_path))
        raw_audio_duration = raw_audio_clip.duration
        
        # Tổng thời lượng mục tiêu = Audio Gốc + Padding đầu + Padding cuối
        target_duration = raw_audio_duration + PADDING_START + PADDING_END

        if target_duration <= 0 or original_duration <= 0:
             print(f"Lỗi: Duration không hợp lệ (Target: {target_duration}, Original: {original_duration})")
             return None
        
        # Tạo Audio mới có khoảng lặng
        # Đặt audio gốc bắt đầu tại thời điểm PADDING_START
        final_audio_clip = CompositeAudioClip([raw_audio_clip.with_start(PADDING_START)])
        # Đảm bảo audio clip có đúng duration (để khớp với video sau này)
        final_audio_clip = final_audio_clip.with_duration(target_duration)
        
        # 2. Xử lý Video để khớp với target_duration bằng cách co giãn (MultiplySpeed)
        # Lấy đúng đoạn visual gốc
        base_clip = full_video.subclipped(start_t, end_t).without_audio()
        
        # --- Xử lý định dạng Shorts (9:16) ---
        if video_format == "YouTube Shorts (9:16)":
            w, h = base_clip.size
            target_ratio = 9/16
            current_ratio = w/h
            
            if current_ratio > target_ratio:
                # Video ngang -> Cắt 2 bên để lấy ở giữa
                new_w = h * target_ratio
                x_center = w / 2
                base_clip = base_clip.cropped(
                    x1=x_center - new_w/2, 
                    y1=0, 
                    x2=x_center + new_w/2, 
                    y2=h
                )
            else:
                # Video quá dọc -> Cắt trên dưới
                new_h = w / target_ratio
                y_center = h / 2
                base_clip = base_clip.cropped(
                    x1=0, 
                    y1=y_center - new_h/2, 
                    x2=w, 
                    y2=y_center + new_h/2
                )
            # Resize về kích chuẩn Shorts (ví dụ 1080x1920)
            base_clip = base_clip.resized(height=1920) if h < 1920 else base_clip.resized(height=1920)

        # Tính toán tỷ lệ co giãn video
        # Video gốc sẽ được co/giãn để phủ kín toàn bộ thời lượng (bao gồm cả padding)
        video_speed_multiplier = original_duration / target_duration
        
        # --- LOGIC CO GIÃN TỰ DO (Flexible Sync) ---
        # Đã gỡ bỏ giới hạn nghiêm ngặt 1.10x theo yêu cầu. 
        # Video sẽ tự động co giãn để khớp 100% với Audio (đã có padding).
        
        print(f"DEBUG: vfx object: {vfx}")
        if vfx and hasattr(vfx, 'MultiplySpeed'):
             print(f"Applying MultiplySpeed: {video_speed_multiplier}")
             video_clip = base_clip.with_effects([vfx.MultiplySpeed(video_speed_multiplier)])
        elif hasattr(base_clip, 'speedx'):
             print(f"Applying speedx (fallback): {video_speed_multiplier}")
             video_clip = base_clip.speedx(video_speed_multiplier)
        else:
             print("Error: Cannot change video speed (No vfx.MultiplySpeed or clip.speedx)")
             # Fallback: Just resize duration (may drop frames or freeze)
             video_clip = base_clip.with_duration(target_duration)

        # Ép duration cho chính xác tuyệt đối
        video_clip = video_clip.with_duration(target_duration)
        
        # 3. Ghép và xuất file
        # Sử dụng final_audio_clip (đã có padding) thay vì audio gốc
        final_video = video_clip.with_audio(final_audio_clip).with_duration(target_duration)
        
        render_params = {
            "codec": "libx264",
            "preset": "ultrafast",
            "threads": 8,
            "audio_codec": "aac",
            "fps": 24,
            "logger": None
        }

        try:
            final_video.write_videofile(str(output_path), **render_params, ffmpeg_params=['-c:v', 'h264_nvenc'])
        except:
            final_video.write_videofile(str(output_path), **render_params)
        
        # Giải phóng bộ nhớ
        full_video.close()
        raw_audio_clip.close()
        final_audio_clip.close()
        video_clip.close()
        final_video.close()
        
        return str(output_path)
    
    except Exception as e:
        print(f"Lỗi render video strict visual sync: {e}")
        return None

async def render_final_video(video_clips_list, output_final_path):
    """Ghép tất cả các đoạn clip con thành video hoàn chỉnh."""
    try:
        print(f"\n--- Bắt đầu quy trình Assembly (Ghép {len(video_clips_list)} clips) ---")
        clips = []
        for i, clip_path in enumerate(video_clips_list):
            print(f"[{i+1}/{len(video_clips_list)}] Đang load clip: {os.path.basename(clip_path)}")
            clips.append(VideoFileClip(clip_path))
            
        final_clip = concatenate_videoclips(clips, method="compose")
        
        print(f"Đang render file cuối cùng: {output_final_path}...")
        
        # Tận dụng sức mạnh phần cứng cho file cuối
        render_params = {
            "codec": "libx264",
            "preset": "ultrafast", # Theo yêu cầu của user
            "threads": 8,
            "audio_codec": "aac",
            "fps": 24,
            "logger": "bar"
        }

        try:
            print(f"Thử render file cuối bằng NVENC...")
            final_clip.write_videofile(
                str(output_final_path),
                **render_params,
                ffmpeg_params=['-c:v', 'h264_nvenc']
            )
        except Exception as gpu_e:
            print(f"NVENC không khả dụng hoặc lỗi: {gpu_e}. Fallback về CPU (libx264)...")
            final_clip.write_videofile(
                str(output_final_path),
                **render_params
            )
        
        # Giải phóng bộ nhớ
        for c in clips:
            c.close()
        final_clip.close()
        
        return str(output_final_path)
    except Exception as e:
        print(f"Lỗi khi ghép video cuối cùng: {e}")
        return None

def parse_script_input(script_text):
    """
    Thông minh tách kịch bản đầu vào:
    - Nếu là định dạng SRT: Chỉ lấy phần text của từng block.
    - Nếu là text thuần: Tách theo dòng.
    """
    if not script_text:
        return []
        
    # Thử parse theo kiểu SRT trước (Check xem có pattern ' --> ' không)
    if " --> " in script_text:
        srt_segments = parse_srt(script_text)
        if srt_segments:
            return [seg["text"] for seg in srt_segments]
    
    # Nếu không phải SRT, tách theo dòng
    return [s.strip() for s in script_text.split("\n") if s.strip()]

# --- GIAI ĐOẠN 2: PROCESSING LOGIC (VIDEO REMIX AUTOMATION) ---
async def process_video_remix(user_script, srt_content, video_path, video_format="Original", tts_provider="EdgeTTS", elevenlabs_key="", elevenlabs_voice_id="", voice_preset="Andrew (Mặc định)", kokoro_voice="af_sky", force_rerender=False):
    """
    Quy trình Video Remix Automation:
    1. Direct Mapping 1-1 giữa Script mới và SRT gốc.
    2. Tạo Audio TTS cho từng câu script.
    3. Cắt ghép video theo logic Elastic Trimming.
    """
    if not user_script or not srt_content:
        return None, "Lỗi: Thiếu Kịch bản hoặc dữ liệu SRT.", []

    if not video_path or not os.path.exists(video_path):
        return None, "Lỗi: Đường dẫn video không hợp lệ hoặc không tồn tại.", []
    
    # Kiểm tra ElevenLabs
    if tts_provider == "ElevenLabs" and not elevenlabs_key:
        return None, "Lỗi: Bạn đã chọn ElevenLabs nhưng chưa nhập API Key.", []

    video_path = video_path.strip().strip('"')
    ensure_dir_exists(MATCH_OUTPUT_DIR)
    ensure_dir_exists(VIDEO_CLIPS_DIR)
    
    # --- 1. LẤY DỮ LIỆU SRT ---
    # Ưu tiên sử dụng SRT từ ô nhập liệu (nếu có), nếu không mới chạy Whisper
    if srt_content and len(srt_content.strip()) > 50:
        print("Sử dụng SRT có sẵn từ ô nhập liệu...")
        source_srt = srt_content
    else:
        print("Ô SRT trống hoặc không hợp lệ. Đang chạy Whisper để lấy dữ liệu gốc...")
        source_srt, msg = analyze_video_with_whisper(video_path)
        if "Lỗi" in msg:
            return None, msg, []
    
    source_segments = parse_srt(source_srt)

    # Bước 2: Tách script người dùng thành từng câu (Mục tiêu mới)
    target_sentences = parse_script_input(user_script)
    
    # Bước 3: Direct Mapping 1-1
    num_to_process = min(len(target_sentences), len(source_segments))
    
    print(f"Bắt đầu quy trình Video Remix Automation cho {num_to_process} câu... Định dạng: {video_format}")

    updated_script_json = []
    video_previews = []
    final_files = []
    
    # --- RESUME LOGIC (Tự động tiếp tục) ---
    start_index = 0
    
    if force_rerender:
        print("Force Re-render được kích hoạt. Xóa cache cũ...")
        if SCRIPT_FILE.exists():
            try:
                os.remove(SCRIPT_FILE)
            except:
                pass
    elif SCRIPT_FILE.exists():
        try:
            with open(SCRIPT_FILE, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
            
            # Kiểm tra xem file script.json hiện tại có khớp với input không
            # 1. Nếu user nhập script mới -> Reset chạy lại từ đầu
            # 2. Nếu script giống hệt cũ -> Resume
            
            should_reset = False
            
            if isinstance(existing_data, list) and len(existing_data) > 0:
                # Logic Reset: Nếu độ dài Script Mới KHÁC độ dài Script Cũ -> Chắc chắn là Script mới -> Reset
                # Hoặc nếu độ dài bằng nhau nhưng nội dung câu đầu tiên khác nhau -> Reset
                
                # Check độ dài
                # existing_data chứa các câu đã xong + có thể chứa các câu chưa xong (tùy logic lưu)
                # Tuy nhiên, existing_data thường là danh sách các câu ĐÃ HOÀN THÀNH.
                # Nên ta so sánh với số lượng câu user muốn làm (num_to_process)
                
                # Để chắc ăn nhất: Kiểm tra nội dung câu đầu tiên
                first_processed_text = existing_data[0].get("text", "").strip()
                first_input_text = target_sentences[0].strip()
                
                if first_processed_text != first_input_text:
                    print(f"🔄 Phát hiện Script Mới (Câu đầu khác nhau). Reset tiến trình cũ...")
                    should_reset = True
                
                elif not should_reset:
                     # Validate lại toàn bộ danh sách đã lưu để đảm bảo file video tồn tại và đúng định dạng
                     valid_items = []
                     for item in existing_data:
                         v_path = item.get("video_path", "")
                         # Chỉ chấp nhận file MP4 và phải tồn tại
                         if v_path and os.path.exists(v_path) and v_path.lower().endswith(".mp4"):
                             valid_items.append(item)
                             video_previews.append(v_path)
                         else:
                             print(f"⚠️ Phát hiện file lỗi hoặc thiếu tại ID {item.get('id')}: {v_path}. Dừng Resume tại đây.")
                             break # Gặp lỗi thì dừng resume tại đây để chạy lại từ điểm này
                     
                     if len(valid_items) > 0:
                         updated_script_json = valid_items
                         start_index = len(valid_items)
                         print(f"🔄 Tiếp tục tiến trình từ câu {start_index + 1}/{num_to_process}...")
                     else:
                         print("⚠️ Dữ liệu cũ không hợp lệ hoặc rỗng. Chạy lại từ đầu.")
                         should_reset = True

            if should_reset:
                updated_script_json = []
                start_index = 0
                video_previews = []
                # Xóa file cũ để tránh conflict
                if SCRIPT_FILE.exists():
                    try:
                        os.remove(SCRIPT_FILE)
                    except:
                        pass
        except Exception as e:
            print(f"Lỗi đọc file resume: {e}. Chạy lại từ đầu.")
            updated_script_json = []
            start_index = 0

    for i in range(start_index, num_to_process):
        user_text = target_sentences[i]
        segment_info = source_segments[i]
        
        # 1. Tạo Audio TTS trước để lấy chính xác độ dài (audio_duration)
        # Truyền thêm segment_info["end"] - segment_info["start"] để auto-WPM
        visual_duration = segment_info["end"] - segment_info["start"]
        audio_path, target_duration, _ = await calculate_clips_needed(
            user_text, 
            i + 1, 
            target_duration=visual_duration,
            tts_provider=tts_provider,
            elevenlabs_key=elevenlabs_key,
            elevenlabs_voice_id=elevenlabs_voice_id,
            voice_preset=voice_preset,
            kokoro_voice=kokoro_voice
        )
        
        if target_duration == 0:
            print(f"Cảnh báo: Không lấy được thời lượng cho {audio_path}, bỏ qua.")
            continue

        montage_filename = f"remix_{i+1:03d}.mp4"
        montage_path = VIDEO_CLIPS_DIR / montage_filename
        
        # 2. Render với Natural Sync
        try:
            final_video_path = render_video_segment(
                video_path, 
                segment_info, 
                audio_path, 
                montage_path,
                video_format=video_format
            )
        except ValueError as ve:
            return None, f"Dừng quy trình! Câu số {i+1} không đạt độ hoàn hảo: {str(ve)} \n\nNội dung: {user_text}", []
        except Exception as e:
            print(f"Lỗi không xác định tại câu {i+1}: {e}")
            continue
        
        if final_video_path:
            video_previews.append(final_video_path)
            
            # Lưu vào JSON để quản lý
            result_item = {
                "id": i + 1,
                "text": user_text,
                "video_path": str(final_video_path),
                "audio_path": str(audio_path),
                "duration": round(target_duration, 2),
                "original_time": f"{segment_info['start']:.2f}s - {segment_info['end']:.2f}s",
                "format": video_format
            }
            updated_script_json.append(result_item)
            
            # Lưu script.json SAU MỖI CÂU để đảm bảo an toàn nếu crash
            with open(SCRIPT_FILE, "w", encoding="utf-8") as f:
                json.dump(updated_script_json, f, ensure_ascii=False, indent=4)
                
            print(f"Đã xử lý xong và lưu câu {i+1}/{num_to_process}")

    # Bước 4: Trả về danh sách clips đơn lẻ (Không ghép nối video tổng)
    return video_previews, f"Remix hoàn tất ({video_format})! Đã xử lý {num_to_process} đoạn video đơn lẻ.", video_previews + [str(SCRIPT_FILE)]

def remix_match_wrapper(user_script, srt_content, video_path, video_format, tts_provider, elevenlabs_key, elevenlabs_voice_id, voice_preset, kokoro_voice, force_rerender):
    return asyncio.run(process_video_remix(user_script, srt_content, video_path, video_format, tts_provider, elevenlabs_key, elevenlabs_voice_id, voice_preset, kokoro_voice, force_rerender))

# --- GIAO DIỆN GRADIO ---
with gr.Blocks(title="Video Remix Automation - Pro Workflow") as demo:
    gr.Markdown("""
    # 🎬 Video Remix Automation (Pro Workflow)
    *Quy trình: Video Recap Gốc -> Sub Việt -> Script Anh Mới -> Remix Video.*
    """)
    
    with gr.Tabs() as tabs:
        with gr.TabItem("Bước 1: Input & Subtitle", id=0):
            with gr.Row():
                with gr.Column():
                    video_path_input = gr.Textbox(
                        label="1. Đường dẫn file Video Gốc", 
                        placeholder="Ví dụ: D:\\Movies\\Avatar.mp4"
                    )
                    context_input = gr.Textbox(
                        label="2. Từ khóa ngữ cảnh (Whisper)", 
                        placeholder="Ví dụ: tên nhân vật, thuật ngữ...",
                        lines=2
                    )

                    whisper_model_input = gr.Dropdown(
                        choices=WHISPER_MODELS,
                        value="medium",
                        label="3. Chọn Model Whisper (Độ chính xác vs Tốc độ)",
                        info="Medium: Cân bằng. Large-v3-turbo: Nhanh & Chính xác. Tiny/Base: Siêu tốc nhưng kém chính xác."
                    )

                    srt_file_input = gr.File(label="4. Upload file .SRT (Nếu đã có)", file_types=[".srt"])
                    
                    with gr.Row():
                        whisper_btn = gr.Button("🔍 Lấy Sub từ Video (Whisper)", variant="secondary")
                        load_srt_btn = gr.Button("📂 Load Sub từ File", variant="primary")
                    
                with gr.Column():
                    srt_text_output = gr.Textbox(
                        label="Phụ đề Gốc (SRT)", 
                        lines=20, 
                        interactive=True
                    )
                    status_1 = gr.Textbox(label="Trạng thái", interactive=False)
                    
                    gr.Markdown("---")
                    gr.Markdown("### 🌍 Chuyển đổi sang Script Mới")
                    translate_btn = gr.Button("🔄 Dịch Sub Việt -> Script Anh (1-1 Mapping)", variant="stop", size="lg")

        with gr.TabItem("Bước 2: Video Remix Automation", id=1):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### ✍️ Script Mới (Tiếng Anh):")
                    user_script_input = gr.Textbox(
                        label="Script Mới (Tự động từ Bước 1)", 
                        lines=15
                    )
                    
                    video_format_input = gr.Radio(
                        choices=["Original", "YouTube Shorts (9:16)"],
                        value="Original",
                        label="🎬 Định dạng Video đầu ra"
                    )

                    gr.Markdown("### 🎙️ Cấu hình Giọng nói (TTS)")
                    tts_provider = gr.Radio(
                        choices=["EdgeTTS", "KokoroTTS", "ElevenLabs"], 
                        label="Dịch vụ TTS", 
                        value="KokoroTTS",
                        info="KokoroTTS (Khuyên dùng): Nhanh, nhẹ, cảm xúc. EdgeTTS: Free. ElevenLabs: VIP."
                    )
                    
                    # Cấu hình EdgeTTS
                    voice_preset = gr.Dropdown(
                        choices=list(VOICE_PRESETS.keys()),
                        value="Christopher (Vũ trụ/Kể chuyện - Trầm ấm)",
                        label="Chọn Giọng EdgeTTS",
                        visible=False
                    )

                    # Cấu hình Kokoro
                    kokoro_voice = gr.Dropdown(
                        choices=[
                            "bm_lewis", # Đưa Lewis lên đầu
                            "bm_george",
                            "af_sky", "af_bella", "af_nicole", "af_sarah",
                            "am_adam", "am_michael"
                        ],
                        value="bm_lewis", # Mặc định là Lewis
                        label="Chọn Giọng Kokoro",
                        info="bm_lewis: Giọng trầm ấm, kể chuyện vũ trụ (Khuyên dùng).",
                        visible=True
                    )

                    # Cấu hình ElevenLabs
                    elevenlabs_key = gr.Textbox(
                        label="ElevenLabs API Key", 
                        placeholder="Nhập API Key của bạn (bắt buộc nếu chọn ElevenLabs)",
                        type="password",
                        visible=False
                    )
                    elevenlabs_voice_id = gr.Textbox(
                        label="Voice ID", 
                        value="JBFqnCBsd6RMkjVDRZzb",
                        placeholder="Nhập Voice ID (Mặc định: George)",
                        visible=False
                    )
                    
                    def toggle_tts_options(provider):
                        is_edge = (provider == "EdgeTTS")
                        is_kokoro = (provider == "KokoroTTS")
                        is_eleven = (provider == "ElevenLabs")
                        return (
                            gr.update(visible=is_edge),   # voice_preset
                            gr.update(visible=is_kokoro), # kokoro_voice
                            gr.update(visible=is_eleven), # eleven_key
                            gr.update(visible=is_eleven)  # eleven_id
                        )

                    tts_provider.change(
                        toggle_tts_options, 
                        inputs=[tts_provider], 
                        outputs=[voice_preset, kokoro_voice, elevenlabs_key, elevenlabs_voice_id]
                    )
                    
                    force_rerender_checkbox = gr.Checkbox(
                        label="Force Re-render (Chạy lại từ đầu, không dùng cache)", 
                        value=False,
                        info="Chọn nếu bạn muốn xóa dữ liệu cũ và chạy lại toàn bộ."
                    )
                    match_btn = gr.Button("🚀 Chạy Remix Video Automation", variant="primary", size="lg")
                
                with gr.Column(scale=1):
                    status_2 = gr.Textbox(label="Trạng thái Remix", interactive=False)
                    video_output = gr.Video(label="Xem trước Clip")
                    gallery_output = gr.Gallery(label="Danh sách Clips", columns=2, height=400)
                    file_output = gr.File(label="Tải về kết quả", file_count="multiple")

    # --- SỰ KIỆN ---
    whisper_btn.click(
        fn=analyze_video_with_whisper,
        inputs=[video_path_input, context_input, whisper_model_input],
        outputs=[srt_text_output, status_1]
    )
    
    load_srt_btn.click(
        fn=load_existing_srt,
        inputs=[video_path_input, srt_file_input],
        outputs=[srt_text_output, status_1]
    )

    translate_btn.click(
        fn=translate_vi_to_en_script,
        inputs=[srt_text_output],
        outputs=[user_script_input, status_1]
    ).then(
        fn=lambda: gr.Tabs(selected=1),
        outputs=tabs
    )
    
    match_btn.click(
        fn=remix_match_wrapper,
        inputs=[
            user_script_input, 
            srt_text_output, 
            video_path_input, 
            video_format_input,
            tts_provider,
            elevenlabs_key,
            elevenlabs_voice_id,
            voice_preset,
            kokoro_voice,
            force_rerender_checkbox
        ],
        outputs=[gallery_output, status_2, file_output]
    )
    
    gallery_output.select(fn=lambda x: x.value, inputs=None, outputs=video_output)

if __name__ == "__main__":
    print("Khởi động Gradio...")
    demo.launch(share=False)
