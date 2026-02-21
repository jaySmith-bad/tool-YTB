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
    # 1. NamMinhNeural (Gốc)
    await gen_voice(TEXT, "vi-VN-NamMinhNeural", "+0%", "+0Hz", "vn_sample_1_goc.mp3")
    
    # 2. NamMinhNeural (Trầm ấm - Kể chuyện) -> Ứng cử viên số 1 cho style Lewis
    await gen_voice(TEXT, "vi-VN-NamMinhNeural", "-10%", "-5Hz", "vn_sample_2_tram_am.mp3")

    # 3. NamMinhNeural (Deep - Vũ trụ sâu thẳm)
    await gen_voice(TEXT, "vi-VN-NamMinhNeural", "-15%", "-10Hz", "vn_sample_3_deep_space.mp3")

if __name__ == "__main__":
    loop = asyncio.get_event_loop_policy().get_event_loop()
    loop.run_until_complete(main())
