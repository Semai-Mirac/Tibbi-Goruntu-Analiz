@echo off
rem Uygulamayi acar. Ilk calistirmada Python ortamini kurar (internet gerekir).
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "ORTAM=%USERPROFILE%\tibbi-triyaj-data\venv"
if not defined PORT set "PORT=8010"
if not exist "%ORTAM%\Scripts\python.exe" (
  echo Ilk kurulum yapiliyor, birkac dakika surebilir...
  python -m venv "%ORTAM%" || goto hata
  "%ORTAM%\Scripts\python.exe" -m pip install -r requirements.txt || goto hata
)
echo Adres: http://localhost:%PORT%   (kapatmak icin Ctrl+C)
if not defined TARAYICI_ACMA start "" /min cmd /c "timeout /t 6 >nul & start http://localhost:%PORT%"
"%ORTAM%\Scripts\python.exe" -m uvicorn app.main:app --port %PORT%
if errorlevel 1 goto hata
exit /b 0
:hata
echo Baslatilamadi. Python 3.13 kurulu mu, models klasoru dolu mu kontrol edin.
pause
exit /b 1
