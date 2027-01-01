import importlib.util, json, re, shutil, subprocess, sys, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from telugu_book import APP_BUILD
spec = importlib.util.spec_from_file_location('vapp67', ROOT / 'video/app.py')
app = importlib.util.module_from_spec(spec); sys.modules['vapp67'] = app
spec.loader.exec_module(app)

def _docx(path, title, body="ఆత్మ జ్ఞానం గురువు నేర్పాడు."):
    xml = ('<?xml version="1.0"?><w:document xmlns:w='
           '"http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
           f'<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>{title}</w:t></w:r></w:p>'
           f'<w:p><w:r><w:t>{body}</w:t></w:r></w:p></w:body></w:document>')
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('word/document.xml', xml)
    return path

def _checkpoint(data, name, meta, done=1):
    ck = data / 'video-checkpoints' / name
    ck.mkdir(parents=True)
    (ck / 'job.json').write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')
    for i in range(done):
        (ck / f'seg-{i:03d}.mp4').write_bytes(b'x' * 20000)
    return ck

def _meta(script, build, **kw):
    return {"title": "ఆత్మ జ్ఞానం", "scenes": 12, "duration": 120, "aspect": "9:16",
            "preset": "balanced", "model": app.DEFAULT_MODEL_KEY, "subtitles": True,
            "music": True, "script": str(script), "build": build, **kw}

def test_build_and_checkpoint_key_unchanged():
    assert APP_BUILD == '2027-01-01.67-video-resume-honesty' == app.BUILD
    # .66 checkpoints must still reuse in .67: key format is unchanged.
    assert app.CHECKPOINT_FORMAT == 'v66-video-speed'
    assert app.is_current_checkpoint({"build": "2027-01-01.66-video-speed"})
    assert app.is_current_checkpoint({"build": app.BUILD})
    assert not app.is_current_checkpoint({"build": "2027-01-01.65-video-crash-recovery"})
    assert not app.is_current_checkpoint({})
    assert not app.is_current_checkpoint(None)

def test_previous_old_checkpoint_never_claims_reuse(tmp_path):
    data = tmp_path / 'web-data'; data.mkdir()
    script = _docx(data / 'abc123-script.docx', 'ఆత్మ జ్ఞానం')
    _checkpoint(data, 'oldck', _meta(script, '2027-01-01.65-video-crash-recovery'), done=11)
    prev = app.previous_videos(data)
    assert len(prev) == 1
    v = prev[0]
    assert v['current_format'] is False and v['resume_mode'] == 'preview'
    assert 'Start fresh' in v['resume_label'] and 'preview one shot first' in v['resume_label']
    assert 'old scenes not reused' in v['resume_label']
    assert 'will NOT be reused' in v['status']
    assert 'without regenerating' not in v['status']
    assert 'Resume / finish' not in v['resume_label']

def test_previous_current_checkpoint_resume_reuses(tmp_path):
    data = tmp_path / 'web-data'; data.mkdir()
    script = _docx(data / 'abc123-script.docx', 'ఆత్మ జ్ఞానం')
    _checkpoint(data, 'newck', _meta(script, '2027-01-01.66-video-speed'), done=5)
    _checkpoint(data, 'prevck', _meta(script, app.BUILD, preview_only=True), done=1)
    by = {v['checkpoint']: v for v in app.previous_videos(data)}
    assert by['newck']['current_format'] is True
    assert by['newck']['resume_mode'] == 'reuse'
    assert 'reuses done scenes' in by['newck']['resume_label']
    # Preview done but unapproved: button is the explicit approval.
    assert by['prevck']['resume_mode'] == 'approve'
    assert 'Approve preview' in by['prevck']['resume_label']

def test_resume_old_starts_preview_only_not_full(tmp_path, monkeypatch):
    data = tmp_path / 'web-data'; data.mkdir()
    script = _docx(data / 'abc123-script.docx', 'ఆత్మ జ్ఞానం')
    _checkpoint(data, 'oldck', _meta(script, '2027-01-01.65-video-crash-recovery'), done=11)
    calls = []
    monkeypatch.setattr(app, 'start_job', lambda *a, **k: calls.append((a, k)) or 'job1')
    code, body = app.resume_checkpoint('oldck', data)
    assert code == 200 and body['preview'] is True and body['resume_mode'] == 'preview'
    assert calls[0][1]['preview_only'] is True          # NOT a full generation
    assert calls[0][1]['checkpoint_root'] is None       # fresh current-format folder
    assert 'NOT' in calls[0][1]['label'] and 'reused' in calls[0][1]['label']

def test_resume_current_passes_checkpoint_root(tmp_path, monkeypatch):
    data = tmp_path / 'web-data'; data.mkdir()
    script = _docx(data / 'abc123-script.docx', 'ఆత్మ జ్ఞానం')
    ck = _checkpoint(data, 'newck', _meta(script, '2027-01-01.66-video-speed'), done=5)
    calls = []
    monkeypatch.setattr(app, 'start_job', lambda *a, **k: calls.append((a, k)) or 'job2')
    code, body = app.resume_checkpoint('newck', data)
    assert code == 200 and body['preview'] is False and body['resume_mode'] == 'reuse'
    assert calls[0][1]['preview_only'] is False
    assert calls[0][1]['checkpoint_root'] == ck         # reuse guaranteed, not recomputed

def test_find_script_old_checkpoint_fallbacks(tmp_path):
    data = tmp_path / 'web-data'; data.mkdir()
    # Filename fallback: recorded path gone, upload kept as <jobid>-<name>.
    script = _docx(data / 'xyz789-myscript.docx', 'వేరే శీర్షిక')
    meta = _meta('/old/machine/myscript.docx', '2027-01-01.65-x', title='nomatch')
    assert app.find_script_for_checkpoint(data / 'video-checkpoints' / 'oldck', meta, data) == script
    # Title fallback: no recorded path/filename match, title inside .docx.
    script2 = _docx(data / 'qqq111-other.docx', 'ఆత్మ జ్ఞానం')
    meta2 = _meta('', '2027-01-01.65-x')
    assert app.find_script_for_checkpoint(data / 'video-checkpoints' / 'oldck', meta2, data) == script2

def test_resume_missing_script_error_is_honest(tmp_path):
    data = tmp_path / 'web-data'; data.mkdir()
    _checkpoint(data, 'oldck', _meta('/gone/script.docx', '2027-01-01.65-x', title='nope'), done=3)
    code, body = app.resume_checkpoint('oldck', data)
    assert code == 404
    assert 'NOT reused' in body['error'] and 'preview' in body['error']
    assert 'still reused' not in body['error']

def test_start_job_and_worker_carry_checkpoint_root(tmp_path, monkeypatch):
    monkeypatch.setattr(app, 'DATA', tmp_path)
    monkeypatch.setattr(app, 'JOBS_DIR', tmp_path / 'video-jobs')
    monkeypatch.setattr(app, '_spawn_worker', lambda job: None)
    app.JOBS.clear()
    script = tmp_path / 's.txt'; script.write_text('hello', encoding='utf-8')
    ck = tmp_path / 'ck'; ck.mkdir()
    job_id = app.start_job(script, 120, '9:16', 'balanced', True, checkpoint_root=ck)
    job = app.load_job(job_id)
    assert job['checkpoint_root'] == str(ck) and job['build'] == app.BUILD
    seen = {}
    monkeypatch.setattr(app, 'make_video', lambda *a, **k: seen.update(k) or {'ok': True})
    assert app.run_worker(job_id) == 0
    assert seen['checkpoint_root'] == str(ck)

def test_old_full_job_not_auto_resumed(tmp_path, monkeypatch):
    monkeypatch.setattr(app, 'DATA', tmp_path)
    monkeypatch.setattr(app, 'JOBS_DIR', tmp_path / 'video-jobs')
    spawned = []
    monkeypatch.setattr(app, '_spawn_worker', lambda job: spawned.append(job['id']))
    app.JOBS.clear()
    script = tmp_path / 's.txt'; script.write_text('hello', encoding='utf-8')
    job = {'id': 'oldjob', 'status': 'running', 'script': str(script), 'duration': 120,
           'aspect': '9:16', 'preset': 'balanced', 'subtitles': True, 'music': True,
           'model': 'wan2.2-5b', 'preview_only': False, 'auto_restarts': 0,
           'worker_pid': 999999, 'log': [], 'result': None, 'progress': {}}
    app.save_job(job)  # no build stamp = older-build job
    app.recover_jobs(auto_resume=True)
    got = app.load_job('oldjob')
    assert spawned == [] and got['status'] == 'error'
    assert 'not reused' in got['progress']['detail']

def test_page_js_uses_server_label_and_preview_flag():
    js = re.search(r'<script>(.*)</script>', app.PAGE, re.S).group(1)
    assert 'v.resume_label' in js and 'pollJob(j.job,!!j.preview)' in js
    # Button text is no longer hard-coded to claim reuse for every checkpoint.
    assert 'Resume / finish this video (reuses done scenes)' not in app.PAGE
    assert 'old scenes not reused' in js
    node = shutil.which('node')
    if node:
        f = ROOT / 'tests' / '_v67.js'; f.write_text(js)
        try:
            r = subprocess.run([node, '--check', str(f)], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
        finally:
            f.unlink(missing_ok=True)
