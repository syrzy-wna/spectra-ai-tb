@echo off
echo Memadamkan persekitaran maya (.venv) terdahulu jika wujud...
if exist .venv rmdir /s /q .venv

echo Mencipta persekitaran maya baharu...
python -m venv .venv

echo Mengaktifkan persekitaran maya...
call .venv\Scripts\activate.bat

echo Memasang pakej keperluan (dependencies)...
pip install --upgrade pip
pip install -r requirements.txt

echo Menguji pemasangan modul utama...
python -c "import flask, faiss, sentence_transformers; print('Pengesahan pemasangan berjaya!')"

echo Persekitaran maya sedia digunakan. Anda kini boleh menjalankan: python server.py
pause
