@echo off
title CropAI Server
echo ========================================
echo        Starting CropAI Application
echo ========================================
echo.

:: 1. Check Python Dependencies
echo [1/6] Checking Python Dependencies...
pip install flask flask-cors PyPDF2 ollama ultralytics fpdf2 --quiet

:: 1b. Auto-generate rules.pdf from rules.txt
echo [1b] Generating rules.pdf from rules.txt...
python make_pdf.py


:: 2. Start Ollama
echo [2/6] Starting Ollama...
start "Ollama" /min ollama serve
timeout /t 5 >nul

:: 3. Start YOLO Server (port 5002)
echo [3/6] Starting YOLO Image Recognition Server...
start "YOLO Server" cmd /k "cd /d C:\Users\aravi\Downloads\CropAI\CropAI && python app.py"
timeout /t 5 >nul

:: 4. Start Python AI Server (RAG + Translation)
echo [4/6] Starting AI Server (RAG + Translation)...
start "AI Server" /min cmd /c "python ai_server.py"
timeout /t 5 >nul

:: 5. Start Node Backend
echo [5/6] Starting Node Backend...
cd backend
start "Node Backend" /min cmd /c "node server.js"
cd ..

:: 6. Start Frontend
echo [6/6] Launching Frontend (127.0.0.1:5174)...
cd frontend
start "Frontend" /min cmd /c "npm run dev"
cd ..

echo.
echo Waiting for servers to initialize...
timeout /t 10 >nul

echo ========================================
echo   SUCCESS: CropAI is now running!
echo   Frontend:    http://127.0.0.1:5174
echo   Backend:     http://127.0.0.1:5000
echo   AI Server:   http://127.0.0.1:5001
echo   YOLO Server: http://127.0.0.1:5002
echo ========================================
echo.
echo Opening browser...
start http://127.0.0.1:5174

echo Keep this window open while using the app.
pause
