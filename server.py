"""Local server for GRAMA SAHAYA with Microsoft Neural TTS (/api/tts)."""

import asyncio
from collections import OrderedDict
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
import threading

try:
    import edge_tts
    HAS_EDGE_TTS = True
except ImportError:
    HAS_EDGE_TTS = False

VOICE_MAP = {
    ('kn', 'female'): 'kn-IN-SapnaNeural',
    ('kn', 'male'): 'kn-IN-GaganNeural',
    ('en', 'female'): 'en-IN-NeerjaNeural',
    ('en', 'male'): 'en-IN-PrabhatNeural',
    ('hi', 'female'): 'hi-IN-SwaraNeural',
    ('hi', 'male'): 'hi-IN-MadhurNeural',
}

AUDIO_CACHE = OrderedDict()
CACHE_LOCK = threading.Lock()
MAX_CACHE_ITEMS = 120


def format_rate(rate_val: float) -> str:
    """Convert multiplier (e.g., 0.92, 1.0, 1.15) into edge-tts percentage string."""
    try:
        pct = round((float(rate_val) - 1.0) * 100)
    except (TypeError, ValueError):
        pct = -4
    pct = max(-40, min(40, pct))
    return f'+{pct}%' if pct >= 0 else f'{pct}%'


async def _synthesize_async(text: str, voice: str, rate_str: str) -> bytes:
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate_str, pitch='+1Hz')
    audio_chunks = bytearray()
    async for chunk in communicate.stream():
        if chunk.get('type') == 'audio':
            audio_chunks.extend(chunk['data'])
    return bytes(audio_chunks)


def synthesize_speech(text: str, lang: str, gender: str, rate_val: float) -> tuple[bytes, str]:
    """Generate or fetch cached neural MP3 audio for the given text."""
    voice = VOICE_MAP.get((lang, gender), VOICE_MAP.get((lang, 'female'), 'kn-IN-SapnaNeural'))
    rate_str = format_rate(rate_val)
    cache_key = (text, voice, rate_str)

    with CACHE_LOCK:
        if cache_key in AUDIO_CACHE:
            AUDIO_CACHE.move_to_end(cache_key)
            return AUDIO_CACHE[cache_key], voice

    audio_bytes = asyncio.run(_synthesize_async(text, voice, rate_str))

    with CACHE_LOCK:
        AUDIO_CACHE[cache_key] = audio_bytes
        if len(AUDIO_CACHE) > MAX_CACHE_ITEMS:
            AUDIO_CACHE.popitem(last=False)

    return audio_bytes, voice


class GramaSahayaHandler(SimpleHTTPRequestHandler):
    """Serves static files and the /api/tts neural voice endpoint."""

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def do_GET(self):
        if self.path == '/api/tts/health':
            payload = json.dumps({
                'ok': HAS_EDGE_TTS,
                'voices': {f'{k[0]}_{k[1]}': v for k, v in VOICE_MAP.items()},
            }).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        super().do_GET()

    def do_POST(self):
        if self.path != '/api/tts':
            self.send_error(404, 'Not found')
            return

        if not HAS_EDGE_TTS:
            self.send_error(501, 'edge-tts not installed')
            return

        try:
            length = int(self.headers.get('Content-Length', '0'))
            raw_body = self.rfile.read(min(length, 32768))
            data = json.loads(raw_body.decode('utf-8'))
            text = (data.get('text') or '').strip()
            lang = data.get('lang', 'kn')
            gender = data.get('gender', 'female')
            rate = float(data.get('rate', 0.96))

            if not text:
                self.send_error(400, 'Empty text')
                return

            # Limit overly long payloads cleanly
            text = text[:2500]
            audio_bytes, voice = synthesize_speech(text, lang, gender, rate)
            self.send_response(200)
            self.send_header('Content-Type', 'audio/mpeg')
            self.send_header('X-Neural-Voice', voice)
            self.send_header('Content-Length', str(len(audio_bytes)))
            self.end_headers()
            self.wfile.write(audio_bytes)
        except Exception as exc:
            err = json.dumps({'error': str(exc)}).encode('utf-8')
            self.send_response(500)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(err)))
            self.end_headers()
            self.wfile.write(err)

    def log_message(self, format, *args):
        # Quiet concise logs
        sys.stderr.write(f'[server] {format % args}\n')


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    server = ThreadingHTTPServer(('127.0.0.1', 8080), GramaSahayaHandler)
    print(f'GRAMA SAHAYA server running at http://127.0.0.1:8080 (Neural TTS: {HAS_EDGE_TTS})', flush=True)
    server.serve_forever()
