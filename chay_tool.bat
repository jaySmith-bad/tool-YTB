@echo off
title Tool Audio Recap - Tu dong sua loi
color 0A

:: 1. Di chuyen den dung thu muc
cd /d %~dp0

:: 2. Kiem tra xem da co Pip chua, neu chua co thi cai lai
if not exist "venv\Scripts\pip.exe" (
    echo [CANH BAO] Phat hien thieu Pip. Dang tien hanh cai dat lai...
    python -m ensurepip
    echo Da cai xong Pip!
)

:: 3. Kich hoat moi truong
call venv\Scripts\activate

:: 4. Tu dong tai cac thu vien con thieu (neu co roi no se bo qua rat nhanh)
echo Dang kiem tra thu vien...
pip install opencv-python faster-whisper gradio moviepy numpy torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install sentence-transformers scikit-learn edge-tts deep-translator

:: 5. Tu dong dich file SRT neu co input.srt
if exist "input.srt" (
    echo.
    echo [THONG BAO] Tim thay file input.srt. Dang tien hanh dich sang Tieng Anh...
    python translate_srt.py
    echo [OK] Da dich xong!
)

:: 6. Chay Tool
echo.
echo =================================================
echo   TOOL DANG KHOI DONG... (Dung tat bang den nay)
echo =================================================
python app.py

pause