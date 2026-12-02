@echo off
REM ============================================================
REM  SPECTRA AI-TB -- Skrip Permulaan Semua Perkhidmatan
REM  Memulakan semua pelayan backend dan aplikasi frontend
REM  Unit Tibi/Kusta, Pejabat Kesihatan Daerah Kuala Nerus (KKM)
REM
REM  Port 5001 : backend-chat            (Pembantu Klinikal AI + RAG)
REM  Port 5002 : backend-validate-xrays  (Pengesahan Imej X-Ray CLIP)
REM  Port 10000: backend-cnn             (Inferens TFLite + Laporan HTML)
REM  Port 8100 : frontend                (Aplikasi Web/Mudah Alih Ionic Angular)
REM
REM  KEPERLUAN:
REM    - backend-chat\.env mempunyai OPENROUTER_API_KEY=sk-or-... (pilihan, ada mod sandaran CPG KKM)
REM ============================================================

set "PYTHON_EXE=python"
if exist "%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe" (
    set "PYTHON_EXE=%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe"
)

echo.
echo  ========================================================
echo   SPECTRA AI-TB -- Memulakan Semua Perkhidmatan Sistem...
echo   Unit Tibi/Kusta, PKD Kuala Nerus (KKM)
echo  ========================================================
echo   Menggunakan Python: "%PYTHON_EXE%"
echo.

REM -- 1. backend-validate-xrays (port 5002) --
echo [1/4] Memulakan perkhidmatan pengesahan X-Ray (port 5002)...
start "SPECTRA - Pengesahan X-Ray (5002)" cmd /k "cd /d "%~dp0backend-validate-xrays" && "%PYTHON_EXE%" server.py"

REM Beri masa sebelum perkhidmatan seterusnya dimulakan
timeout /t 2 /nobreak > nul

REM -- 2. backend-cnn (port 10000) --
echo [2/4] Memulakan perkhidmatan analisis CNN TFLite (port 10000)...
start "SPECTRA - Analisis CNN (10000)" cmd /k "cd /d "%~dp0backend-cnn" && "%PYTHON_EXE%" server.py"

REM -- 3. backend-chat (port 5001) --
echo [3/4] Memulakan perkhidmatan Pembantu Klinikal AI (port 5001)...
start "SPECTRA - Pembantu Klinikal AI (5001)" cmd /k "cd /d "%~dp0backend-chat" && "%PYTHON_EXE%" server.py"

REM -- 4. Frontend Angular/Ionic (port 8100) --
echo [4/4] Memulakan antara muka pengguna Frontend Angular (port 8100)...
start "SPECTRA - Antara Muka Pengguna (8100)" cmd /k "cd /d "%~dp0frontend" && npx --no ng serve --host 0.0.0.0 --port 8100"

echo.
echo  ========================================================
echo   Semua perkhidmatan sedang dimulakan di tetingkap berasingan.
echo.
echo   Pembantu AI   : http://localhost:5001/ping
echo   Pengesahan    : http://localhost:5002/ping
echo   Analisis CNN  : http://localhost:10000/ping
echo   Aplikasi Web  : http://localhost:8100
echo  ========================================================
echo.
echo   Sila tunggu kira-kira 20-30 saat untuk semua model selesai dimuatkan:
echo   - SentenceTransformer ^& FAISS (backend-chat)
echo   - Model CLIP (backend-validate-xrays)
echo   - Model DenseNet121 TFLite (backend-cnn)
echo   - Pelayan pembangunan Angular (frontend)
echo.
echo   Untuk menjalankan ujian aliran kerja penuh:
echo   "%PYTHON_EXE%" test_pipeline.py [laluan\ke\imej_xray.jpg]
echo  ========================================================
echo.
pause
