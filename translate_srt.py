import re
import os
import time
from deep_translator import GoogleTranslator

# --- CẤU HÌNH ---
# Bạn có thể đặt tên file là "input.srt" để script tự nhận diện
# Hoặc copy file vào thư mục D:\audio_tool rồi script sẽ tìm file .srt đầu tiên nó thấy
INPUT_FILE = "input.srt" 
OUTPUT_FILE = "Interstellar_English_Recap.srt"

# Dictionary sửa lỗi (Từ sai từ Whisper -> Từ chuẩn Tiếng Anh)
FIX_DICT = {
    "gour": "Gargantua",
    "hố đen gour": "Gargantua",
    "Interstella": "Interstellar",
    "jayan Thomas": "Dylan Thomas",
    "MF": "Murph",
    "giáo sư John": "Professor Brand",
    "Imax": "IMAX"
}

def apply_fixes(text):
    """Thay thế các từ sai bằng từ chuẩn theo dictionary"""
    fixed_text = text
    for wrong, right in FIX_DICT.items():
        pattern = re.compile(re.escape(wrong), re.IGNORECASE)
        fixed_text = pattern.sub(right, fixed_text)
    return fixed_text

def translate_srt():
    global INPUT_FILE
    
    # 1. Tự động tìm file SRT nếu file "input.srt" không tồn tại
    if not os.path.exists(INPUT_FILE):
        srt_files = [f for f in os.listdir('.') if f.endswith('.srt') and f != OUTPUT_FILE]
        if srt_files:
            # Ưu tiên tìm file có chữ "INTERSTELLAR" trong tên
            interstellar_files = [f for f in srt_files if "INTERSTELLAR" in f.upper()]
            if interstellar_files:
                INPUT_FILE = interstellar_files[0]
            else:
                INPUT_FILE = srt_files[0] # Lấy file srt đầu tiên tìm thấy
            print(f"Tự động chọn file đầu vào: {INPUT_FILE}")
        else:
            print(f"Lỗi: Không tìm thấy file .srt nào trong thư mục {os.getcwd()}")
            print("Vui lòng copy file phụ đề vào đây hoặc đổi tên thành 'input.srt'")
            return

    print(f"Đang đọc file: {INPUT_FILE}")
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        content = f.read()

    # Regex để tách các block SRT: Số thứ tự, Timecode, và Văn bản
    # Pattern này lấy 3 phần: (Index), (Timecode), (Text)
    pattern = re.compile(r"(\d+)\n(\d{2}:\d{2}:\d{2}[,.]\d{3} --> \d{2}:\d{2}:\d{2}[,.]\d{3})\n(.*?)(?=\n\n\d+\n|\n\Z)", re.DOTALL)
    blocks = pattern.findall(content)
    
    total = len(blocks)
    if total == 0:
        print("Không tìm thấy dữ liệu SRT hợp lệ. Vui lòng kiểm tra định dạng file.")
        return

    print(f"Tìm thấy {total} câu cần dịch.")
    
    translator = GoogleTranslator(source='vi', target='en')
    translated_content = []

    for i, (idx, timecode, text) in enumerate(blocks):
        current_num = i + 1
        print(f"Đang dịch câu {current_num}/{total}...", end='\r')
        
        try:
            # 1. Làm sạch text
            original_text = text.strip()
            
            # 2. Dịch sang tiếng Anh
            if original_text:
                translated_text = translator.translate(original_text)
            else:
                translated_text = ""
                
            # 3. Áp dụng Dictionary sửa lỗi
            final_text = apply_fixes(translated_text)
            
            # 4. Lưu block mới
            new_block = f"{idx}\n{timecode}\n{final_text}\n\n"
            translated_content.append(new_block)
            
            # Tránh bị Google chặn nếu dịch quá nhanh (tùy chọn)
            # time.sleep(0.1) 
            
        except Exception as e:
            print(f"\nLỗi tại câu {current_num}: {e}")
            # Nếu lỗi, giữ nguyên text gốc nhưng vẫn lưu block để không mất dữ liệu
            translated_content.append(f"{idx}\n{timecode}\n{text.strip()}\n\n")

    # Ghi file output
    print(f"\nĐang lưu kết quả vào: {OUTPUT_FILE}")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.writelines(translated_content)

    print("--- HOÀN THÀNH ---")
    print(f"File đã được dịch và sửa lỗi thành công!")

if __name__ == "__main__":
    translate_srt()
