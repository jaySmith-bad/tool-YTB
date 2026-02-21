import numpy as np
# Fix lỗi pickle khi load voices.json
original_load = np.load
np.load = lambda *args, **kwargs: original_load(*args, allow_pickle=True, **kwargs)

import soundfile as sf
from kokoro_onnx import Kokoro
import time
from pathlib import Path
import os

# Cấu hình
VOICE = "bm_lewis"
OUTPUT_DIR = Path("voice_samples")
MODEL_PATH = "kokoro-v0_19.onnx"
VOICES_BIN = "voices.bin"
VOICES_JSON = "voices.json"

# Kiểm tra file voices
if os.path.exists(VOICES_BIN):
    voices_file = VOICES_BIN
elif os.path.exists(VOICES_JSON):
    voices_file = VOICES_JSON
else:
    print("❌ Lỗi: Không tìm thấy file voices.bin hoặc voices.json!")
    exit()

print(f"🚀 Đang khởi tạo Kokoro với giọng {VOICE}...")
kokoro = Kokoro(MODEL_PATH, voices_file)
OUTPUT_DIR.mkdir(exist_ok=True)

# Hàm hỗ trợ thêm emotion
def add_emotion(text):
    # Thêm emotion bằng cách chèn dấu chấm lửng
    if len(text.split()) > 15:
        text = text.replace(", ", "... ")
    if not text.endswith("..."):
         text += "..."
    return text

# Nội dung mẫu (Vũ trụ/Triết lý - Dài khoảng 30s khi đọc chậm)
text_content = """
The universe is vast and silent... filled with mysteries that we have yet to understand. 
Every star in the sky tells a story of birth and destruction... a cycle that has been repeating for billions of years.
We are but a small speck in this infinite cosmic ocean... drifting through time and space... searching for meaning in the darkness.
"""

# 1. Mẫu Chuẩn (Normal Speed + Emotion)
print("\n🎙️ Đang tạo mẫu 1: Chuẩn (Emotion)...")
emotional_text = add_emotion(text_content.strip())
audio1, rate1 = kokoro.create(emotional_text, voice=VOICE, speed=1.0, lang="en-us")
sf.write(OUTPUT_DIR / "sample_lewis_normal_emotion.wav", audio1, rate1)
print("✅ Đã xong mẫu 1.")

# 2. Mẫu Nhanh (Speed 1.2x + Emotion)
print("\n🎙️ Đang tạo mẫu 2: Nhanh (Speed 1.2x + Emotion)...")
audio2, rate2 = kokoro.create(emotional_text, voice=VOICE, speed=1.2, lang="en-us")
sf.write(OUTPUT_DIR / "sample_lewis_fast_emotion.wav", audio2, rate2)
print("✅ Đã xong mẫu 2.")

# 3. Mẫu Chậm (Speed 0.8x + Emotion - Deep Voice)
print("\n🎙️ Đang tạo mẫu 3: Chậm (Speed 0.8x + Emotion)...")
audio3, rate3 = kokoro.create(emotional_text, voice=VOICE, speed=0.8, lang="en-us")
sf.write(OUTPUT_DIR / "sample_lewis_slow_emotion.wav", audio3, rate3)
print("✅ Đã xong mẫu 3.")

print(f"\n🎉 Hoàn tất! Hãy kiểm tra thư mục '{OUTPUT_DIR.absolute()}'")
