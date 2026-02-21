import asyncio
import edge_tts

TEXT = """
Vào năm 1983... CERN đã tạo ra một vũ trụ tí hon. Các nhà khoa học mong đợi hạt của Chúa... nhưng lại tìm thấy một sự thật đáng sợ hơn. Vũ trụ của chúng ta... đầy rẫy những vết nứt vô hình từ thuở sơ khai. Hãy tin điều này: những vết nứt mỏng hơn cả proton... kéo dài hàng tỷ năm ánh sáng. Không có trọng lực... nhưng chúng bẻ cong không thời gian.
"""

async def gen_voice(text, voice, rate, pitch, filename):
    print(f"Generating {filename}...")
    communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
    await communicate.save(filename)
    print(f"Done: {filename}")

async def main():
    # 1. HoaiMy (Gốc - Nữ Miền Nam)
    await gen_voice(TEXT, "vi-VN-HoaiMyNeural", "+0%", "+0Hz", "vn_south_1_goc.mp3")
    
    # 2. HoaiMy (Giả Nam - Trầm ấm) -> Hy vọng giống Lewis miền Nam
    # Hạ pitch sâu để biến giọng nữ thành giọng trầm
    await gen_voice(TEXT, "vi-VN-HoaiMyNeural", "-10%", "-25Hz", "vn_south_2_gia_nam.mp3")

    # 3. HoaiMy (Deep Space - Rất trầm)
    await gen_voice(TEXT, "vi-VN-HoaiMyNeural", "-15%", "-35Hz", "vn_south_3_deep.mp3")

if __name__ == "__main__":
    loop = asyncio.get_event_loop_policy().get_event_loop()
    loop.run_until_complete(main())
