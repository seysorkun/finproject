@echo off
ECHO --- 1. Sanal Ortami Etkinlestirme ---
call venv\Scripts\activate.bat

ECHO --- 2. API Anahtarini Ayarlama ---
set GEMINI_API_KEY=AIzaSyBYILPayOlIAZbj5iwXJovHHKJW8_pp9Ls

ECHO --- 3. Kutuphaneleri Kurma ---
pip install -r requirements.txt

ECHO --- 4. Uygulamayi Baslatma ---
streamlit run finproject.py

PAUSE