import numpy as np
import soundfile as sf
import urllib.request
import json
import os
from pathlib import Path

# --- PATCH NUMPY LOAD FOR PICKLE SUPPORT ---
# Fix lỗi "This file contains pickled (object) data" khi load voices.json/bin
# Kokoro ONNX có thể sử dụng numpy.load để load file voices (dạng pickle)
# nhưng mặc định allow_pickle=False. Ta patch nó để cho phép.
original_load = np.load
np.load = lambda *args, **kwargs: original_load(*args, allow_pickle=True, **kwargs)

# Import sau khi patch
from kokoro_onnx import Kokoro

# Cấu hình đường dẫn
BASE_DIR = Path(__file__).parent.absolute()
KOKORO_MODEL_PATH = BASE_DIR / "kokoro-v0_19.onnx"
KOKORO_VOICES_BIN_PATH = BASE_DIR / "voices.bin" # Ưu tiên dùng .bin (pickle format chuẩn)
KOKORO_VOICES_JSON_PATH = BASE_DIR / "voices.json"
SAMPLES_DIR = BASE_DIR / "voice_samples"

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
        # 1. Kiểm tra Model ONNX
        if not KOKORO_MODEL_PATH.exists():
            print("Model Kokoro chưa tồn tại. Đang tải...")
            if not download_file("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/kokoro-v0_19.onnx", KOKORO_MODEL_PATH):
                return None
        
        # 2. Kiểm tra Voices File
        # Ưu tiên voices.bin, nếu không có thì thử voices.json
        voices_path = None
        
        # Thử tải voices.bin nếu chưa có
        if not KOKORO_VOICES_BIN_PATH.exists() and not KOKORO_VOICES_JSON_PATH.exists():
            print("Chưa có file voices. Đang tải voices.bin...")
            download_file("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/voices.bin", KOKORO_VOICES_BIN_PATH)
        
        if KOKORO_VOICES_BIN_PATH.exists():
            voices_path = KOKORO_VOICES_BIN_PATH
            print(f"Sử dụng voices database: {voices_path.name}")
        elif KOKORO_VOICES_JSON_PATH.exists():
            voices_path = KOKORO_VOICES_JSON_PATH
            print(f"Sử dụng voices database: {voices_path.name}")
        else:
            print("Không tìm thấy file voices.bin hoặc voices.json.")
            return None

        # 3. Khởi tạo Pipeline
        print("Đang khởi tạo Kokoro Pipeline...")
        try:
            # Lưu ý: Class Kokoro nhận path là string
            kokoro_pipeline = Kokoro(str(KOKORO_MODEL_PATH), str(voices_path))
            print("Kokoro Pipeline đã sẵn sàng!")
        except Exception as e:
            print(f"Lỗi khởi tạo Kokoro: {e}")
            # Thử xóa file voices và tải lại nếu lỗi (có thể file hỏng)
            print("Thử tải lại file voices.bin...")
            try:
                if voices_path.exists():
                    os.remove(voices_path)
                download_file("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/voices.bin", KOKORO_VOICES_BIN_PATH)
                kokoro_pipeline = Kokoro(str(KOKORO_MODEL_PATH), str(KOKORO_VOICES_BIN_PATH))
                print("Khởi tạo lại thành công!")
            except Exception as e2:
                print(f"Vẫn lỗi sau khi tải lại: {e2}")
                return None
            
    return kokoro_pipeline

def generate_samples():
    SAMPLES_DIR.mkdir(exist_ok=True)
    
    pipeline = get_kokoro_pipeline()
    if not pipeline:
        print("Không thể khởi tạo Kokoro Pipeline. Hủy tạo mẫu.")
        return

    # Text mẫu (vũ trụ/kể chuyện)
    sample_text = "In the vast expanse of the universe, stars are born and die in a cosmic dance of creation and destruction. We are but stardust looking back at the heavens."
    
    voices = [
        ("bm_lewis", "Lewis (Trầm ấm, Kể chuyện)"),
        ("bm_george", "George (Nam tính, Sâu lắng)"),
        ("af_sky", "Sky (Nữ, Nhẹ nhàng)"),
        ("af_bella", "Bella (Nữ, Tự nhiên)"),
        ("am_adam", "Adam (Nam Mỹ, Chuẩn mực)")
    ]

    print(f"\nĐang tạo {len(voices)} mẫu giọng vào thư mục '{SAMPLES_DIR}'...")
    print("Nội dung: " + sample_text)
    
    for voice_id, desc in voices:
        print(f"--- Đang tạo mẫu cho giọng: {desc} ({voice_id}) ---")
        try:
            # Kokoro create trả về (audio, sample_rate)
            audio_data, sample_rate = pipeline.create(sample_text, voice=voice_id, speed=1.0, lang="en-us")
            
            output_file = SAMPLES_DIR / f"sample_{voice_id}.wav"
            sf.write(str(output_file), audio_data, sample_rate)
            print(f"-> Đã lưu: {output_file.name}")
        except Exception as e:
            print(f"Lỗi khi tạo mẫu {voice_id}: {e}")

    print("\nHoàn tất! Hãy kiểm tra thư mục 'voice_samples'.")

if __name__ == "__main__":
    generate_samples()
