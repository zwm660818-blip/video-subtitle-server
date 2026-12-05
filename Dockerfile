FROM python:3.12-slim

# ffmpeg is needed for audio extraction (ffprobe + ffmpeg)
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server.py .
# CJK font for the manual PDF export (ReportLab needs a real TTF file;
# the server has no system Chinese fonts). The file is 17.7 MB, over the
# push connector's ~16.5 MB snapshot limit, so it is downloaded at build
# time instead of living in the repo. Same file as fonts/NotoSansSC-VF.ttf
# used for local testing.
RUN mkdir -p fonts && curl -sL -o fonts/NotoSansSC-VF.ttf "https://github.com/google/fonts/raw/main/ofl/notosanssc/NotoSansSC%5Bwght%5D.ttf" && test -s fonts/NotoSansSC-VF.ttf

# Render sets $PORT; default to 8000 for local runs
CMD uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000}
