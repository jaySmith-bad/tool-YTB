from deep_translator import GoogleTranslator
import re

# Mock Constants
ENABLE_AUTO_WPM = True
DEFAULT_ANDREW_WPM = 155
WPM_SAFETY_MARGIN = 0.85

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
    "even more terrifying": "scarier",
    "an scarier": "a scarier",
    "has been filled with": "is full of",
    "since the day it was born": "since birth",
    "tens of billions of": "billions of",
    "produce no gravity": "have no gravity",
    "distort space and time": "warp spacetime"
}

def calculate_kokoro_speed(text, target_duration):
    """
    Tính toán tham số 'speed' cho Kokoro TTS dựa trên độ dài video.
    """
    if not ENABLE_AUTO_WPM or target_duration <= 0:
        return 1.0
        
    word_count = len(text.split())
    if word_count == 0:
        return 1.0
        
    # Tính WPM cần thiết để lấp đầy target_duration (Safe Zone 85%)
    effective_duration = target_duration * WPM_SAFETY_MARGIN
    required_wpm = (word_count / effective_duration) * 60
    
    # Sử dụng Base WPM chung (155)
    base_wpm = DEFAULT_ANDREW_WPM 
    
    # Tính tỷ lệ Speed (Required / Base)
    speed = required_wpm / base_wpm
    
    # Giới hạn speed an toàn (0.8x - 1.25x)
    return max(0.8, min(1.25, speed))

def add_kokoro_emotion(text):
    if len(text.split()) < 5 and not text.endswith("..."):
        if text.endswith("."):
            return text[:-1] + "..."
        return text + "..."
    # Replace comma with ellipsis for pause effect if sentence is long
    if len(text.split()) > 15:
        text = text.replace(", ", "... ")
    return text

# Sample Input
text_vi = "1983 年 欧洲核子中心撞出了一个微型婴儿宇宙 科学家本以为发现了上帝粒子 却意外挖出了一个更恐怖的真相 我们的宇宙 从诞生那天起 就布满了看不见的裂痕 你敢信 这些裂痕比质子还细 却能横跨百亿光年 不产生引力 却能扭曲时空"
duration = 22.58

print(f"--- TEST SCENARIO ---")
print(f"Input Text (VI/ZH): {text_vi}")
print(f"Video Duration: {duration}s")
print(f"Safe Zone Target (85%): {duration * WPM_SAFETY_MARGIN:.2f}s")

try:
    # 1. Translate
    translator = GoogleTranslator(source='auto', target='en')
    raw_en = translator.translate(text_vi)
    print(f"\n[Step 1] Raw Translation:\n{raw_en}")
    
    # 2. Apply Safe Replacements
    final_en = raw_en
    for long_phrase, short_word in SAFE_REPLACEMENTS.items():
        pattern = re.compile(re.escape(long_phrase), re.IGNORECASE)
        final_en = pattern.sub(short_word, final_en)
        
    print(f"\n[Step 2] After Safe Replacements:\n{final_en}")
    
    # 3. Add Emotion
    final_en_emotional = add_kokoro_emotion(final_en)
    print(f"\n[Step 3] With Emotion:\n{final_en_emotional}")
    
    # 4. Calculate Speed
    word_count = len(final_en_emotional.split())
    speed = calculate_kokoro_speed(final_en_emotional, duration)
    
    print(f"\n--- RESULT ---")
    print(f"Final Word Count: {word_count}")
    print(f"Calculated Speed: {speed:.2f}x")
    
    # Analysis
    if 1.0 <= speed <= 1.05:
        print("✅ Speed is Natural (1.0-1.05x)")
    elif speed > 1.05:
        print(f"⚠️ Speed is faster than natural ({speed:.2f}x) to fit in Safe Zone.")
        if speed == 1.25:
            print("⚠️ Speed CAPPED at 1.25x. Audio might exceed Safe Zone!")
    else:
        print(f"⚠️ Speed is slower than natural ({speed:.2f}x).")

    # Estimated Audio Duration
    base_wpm = DEFAULT_ANDREW_WPM
    estimated_duration = (word_count / (base_wpm * speed)) * 60
    print(f"Estimated Audio Duration: {estimated_duration:.2f}s")
    print(f"Target Safe Zone: {duration * WPM_SAFETY_MARGIN:.2f}s")
    
    if estimated_duration <= duration * WPM_SAFETY_MARGIN + 0.5: # +0.5s tolerance
        print("✅ Fits in Safe Zone!")
    elif estimated_duration <= duration:
        print("⚠️ Exceeds Safe Zone but fits in Video Duration.")
    else:
        print("❌ Audio exceeds Video Duration!")

except Exception as e:
    print(f"Error: {e}")
