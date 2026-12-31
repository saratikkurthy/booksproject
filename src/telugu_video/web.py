"""Local Web UI: upload Telugu .docx, choose length/aspect/style/voice, get MP4.
Stdlib only, binds 127.0.0.1 (this computer only)."""
from __future__ import annotations
import json, re, threading, traceback, uuid, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from . import BUILD, ai_images, tts
from .pipeline import Options, make_video

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "web-data"
JOBS: dict[str, dict] = {}

PAGE = """<!doctype html><html lang="te"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Telugu Real-Motion Video</title>
<style>
body{font-family:system-ui,'Noto Sans Telugu',sans-serif;background:#141432;color:#f5f0e0;margin:0}
main{max-width:760px;margin:0 auto;padding:24px}
h1{color:#ffcd5c} .card{background:#1e1e46;border-radius:14px;padding:20px;margin:16px 0}
label{display:block;margin:12px 0 4px;font-weight:600}
select,input[type=number],input[type=text]{width:100%;padding:10px;border-radius:8px;border:1px solid #555;background:#12122e;color:#fff}
.row{display:grid;grid-template-columns:1fr 1fr;gap:14px}
button{background:#f5a642;border:0;padding:14px 22px;border-radius:10px;font-size:17px;font-weight:700;cursor:pointer;width:100%}
pre{background:#0c0c22;padding:12px;border-radius:8px;white-space:pre-wrap;max-height:240px;overflow:auto}
video{width:100%;border-radius:10px} a.dl{display:inline-block;background:#3fae6a;color:#fff;padding:12px 20px;border-radius:10px;text-decoration:none;font-weight:700}
small{color:#bbb}
</style></head><body><main>
<h1>🎬 తెలుగు వీడియో</h1>
<p>Telugu Word (.docx) script → <b>real-motion video (photorealistic, not cartoon)</b>. Everything runs on this computer.</p>
<div class="card">
<label>1. Script file (.docx / .txt)</label>
<input type="file" id="file" accept=".docx,.txt,.md">
<div class="row">
<div><label>2. Video length (seconds)</label><input type="number" id="duration" value="60" min="10" max="1800">
<small>30 = Short teaser · 60 = 1 min · 180 = 3 min</small></div>
<div><label>Aspect</label><select id="aspect">
<option value="16:9">16:9 — YouTube</option><option value="9:16">9:16 — Shorts / Reels</option>
<option value="1:1">1:1 — Square</option><option value="4:5">4:5 — Portrait post</option></select></div>
</div>
<div class="row">
<div><label>Visual (default: real motion)</label><select id="visual">
<option value="real">🎥 Real motion — photorealistic (photos → local AI → backdrop)</option>
<option value="photos">🖼️ My photos only (photos/ folder)</option>
<option value="ai">🤖 AI photoreal images (local model)</option>
<option value="backdrop">🌄 Photographic backdrop only</option>
<option value="cartoon">🎨 Cartoon illustration (only if you want it)</option></select>
<small id="visuals"></small></div>
<div><label>Mood / colour</label><select id="style">
<option value="cinematic">🎬 Cinematic golden</option><option value="temple">🛕 Temple gold</option>
<option value="nature">🌿 Nature</option><option value="night">🌙 Night</option>
<option value="minimal">📜 Minimal</option></select></div>
<div><label>Telugu voice</label><select id="voice">
<option value="auto">Auto (best local voice)</option><option value="none">No voice — subtitles + music</option>
<option value="piper">Piper (local neural)</option><option value="say">Mac voice (Lekha)</option>
<option value="windows">Windows voice</option><option value="espeak">eSpeak (offline, robotic)</option>
<option value="edge">Edge online voice (internet)</option></select>
<small id="voices"></small></div>
</div>
<div class="row">
<div><label>Quality</label><select id="quality"><option value="720">720p (fast)</option>
<option value="1080">1080p</option></select></div>
<div><label>Options</label>
<label style="font-weight:400"><input type="checkbox" id="subtitles" checked> Telugu subtitles</label>
<label style="font-weight:400"><input type="checkbox" id="music" checked> Background drone music</label></div>
</div>
<p><button id="go">▶ Make video</button></p>
<pre id="log">Ready.</pre>
<div id="result"></div>
</div>
<small>BUILD_PLACEHOLDER · Script tips: Heading 1 = title, Heading 2 or "దృశ్యం 1:" = new scene,
"[దృశ్య వివరణ: ...]" = visual note, "పేరు: మాటలు" = speaker line.</small>
</main><script>
fetch('/api/visuals').then(r=>r.json()).then(v=>{
 document.getElementById('visuals').textContent='Here: '+v.summary;});
fetch('/api/voices').then(r=>r.json()).then(v=>{
 document.getElementById('voices').textContent='Available here: '+
  Object.entries(v).filter(([k,ok])=>ok).map(([k])=>k).join(', ');});
document.getElementById('go').onclick=async()=>{
 const f=document.getElementById('file').files[0];
 const log=document.getElementById('log'), res=document.getElementById('result');
 if(!f){log.textContent='Please choose a .docx script file first.';return;}
 const fd=new FormData(); fd.append('file',f);
 for(const id of ['duration','aspect','style','visual','voice','quality'])
   fd.append(id,document.getElementById(id).value);
 fd.append('subtitles',document.getElementById('subtitles').checked?'1':'0');
 fd.append('music',document.getElementById('music').checked?'1':'0');
 log.textContent='Uploading…'; res.innerHTML='';
 const r=await fetch('/api/make',{method:'POST',body:fd}); const j=await r.json();
 if(!j.job){log.textContent='Error: '+JSON.stringify(j);return;}
 const poll=setInterval(async()=>{
  const s=await (await fetch('/api/job/'+j.job)).json();
  log.textContent=s.log.join('\\n');
  if(s.status==='done'){clearInterval(poll);
    res.innerHTML='<video controls src="/api/video/'+j.job+'"></video><p>'+
     '<a class="dl" href="/api/video/'+j.job+'" download="telugu-video.mp4">⬇ Download MP4</a></p>'+
     '<p>'+s.result.actual_seconds+'s · '+s.result.scenes+' scenes · visual '+s.result.visual+'/'+s.result.visual_source+' · voice '+s.result.voice+'</p>';}
  if(s.status==='error'){clearInterval(poll);}
 },1200);
};
</script></body></html>"""


def _parse_multipart(handler):
    """Minimal multipart/form-data parser (cgi module removed in Python 3.13+)."""
    ctype = handler.headers.get("Content-Type", "")
    m = re.search(r"boundary=(.+)$", ctype)
    if not m:
        return {}, {}
    boundary = m.group(1).strip().strip('"').encode()
    body = handler.rfile.read(int(handler.headers.get("Content-Length", 0)))
    fields, files = {}, {}
    for part in body.split(b"--" + boundary):
        if b"\r\n\r\n" not in part:
            continue
        head, data = part.split(b"\r\n\r\n", 1)
        data = data.rstrip(b"\r\n")
        if data.endswith(b"--"):
            data = data[:-2].rstrip(b"\r\n")
        name_m = re.search(rb'name="([^"]+)"', head)
        if not name_m:
            continue
        name = name_m.group(1).decode()
        file_m = re.search(rb'filename="([^"]*)"', head)
        if file_m:
            files[name] = (file_m.group(1).decode("utf-8", "replace"), data)
        else:
            fields[name] = data.decode("utf-8", "replace")
    return fields, files


def _run_job(job_id: str, script_path: Path, opts: Options):
    job = JOBS[job_id]
    try:
        out = DATA / f"{job_id}.mp4"
        job["result"] = make_video(script_path, out, opts,
                                   log=lambda m: job["log"].append(str(m)))
        job["status"] = "done"
    except Exception as exc:  # show plain error in UI
        job["log"].append("ERROR: " + str(exc))
        job["log"].append(traceback.format_exc()[-800:])
        job["status"] = "error"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self._send(200, PAGE.replace("BUILD_PLACEHOLDER", BUILD), "text/html; charset=utf-8")
        elif path == "/api/voices":
            self._send(200, tts.available())
        elif path == "/api/visuals":
            photos = ai_images.photos_in(None)
            ai_ok, ai_detail = ai_images.available()
            summary = (f"{len(photos)} photo(s) in photos/ · AI photoreal "
                       f"{'available' if ai_ok else 'not installed (run once with --ai)'}"
                       " · photographic backdrop ready")
            self._send(200, {"photos": len(photos), "ai": ai_ok,
                             "ai_detail": ai_detail, "summary": summary})
        elif path.startswith("/api/job/"):
            job = JOBS.get(path.rsplit("/", 1)[-1])
            self._send(200 if job else 404, job or {"error": "unknown job"})
        elif path.startswith("/api/video/"):
            f = DATA / (path.rsplit("/", 1)[-1] + ".mp4")
            if f.exists():
                self._send(200, f.read_bytes(), "video/mp4")
            else:
                self._send(404, {"error": "video not ready"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if urlparse(self.path).path != "/api/make":
            self._send(404, {"error": "not found"}); return
        DATA.mkdir(parents=True, exist_ok=True)
        fields, files = _parse_multipart(self)
        if "file" not in files:
            self._send(400, {"error": "No file uploaded."}); return
        name, data = files["file"]
        name = Path(name or "script.docx").name
        if Path(name).suffix.lower() not in (".docx", ".txt", ".md"):
            self._send(400, {"error": "Please upload a .docx (Word) Telugu script."}); return
        job_id = uuid.uuid4().hex[:12]
        script_path = DATA / f"{job_id}-{name}"
        script_path.write_bytes(data)
        def val(k, d=""):
            return fields.get(k) or d
        opts = Options(duration=float(val("duration", "60")), aspect=val("aspect", "16:9"),
                       style=val("style", "cinematic"), visual=val("visual", "real"),
                       voice=val("voice", "auto"),
                       quality=val("quality", "720"),
                       subtitles=val("subtitles", "1") == "1", music=val("music", "1") == "1")
        JOBS[job_id] = {"status": "running", "log": [f"Received {name}"], "result": None}
        threading.Thread(target=_run_job, args=(job_id, script_path, opts), daemon=True).start()
        self._send(200, {"job": job_id})


def serve(port: int = 8770):
    DATA.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{port}"
    print(f"Telugu Real-Motion Video {BUILD}\nWeb UI: {url}  (leave this window open, Ctrl+C to stop)")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
