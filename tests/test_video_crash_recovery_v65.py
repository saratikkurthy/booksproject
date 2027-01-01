import importlib.util, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from telugu_book import APP_BUILD
spec=importlib.util.spec_from_file_location('vapp',ROOT/'video/app.py'); app=importlib.util.module_from_spec(spec); sys.modules['vapp']=app; spec.loader.exec_module(app)

def test_build():
    assert APP_BUILD=='2027-01-01.67-video-resume-honesty'==app.BUILD

def test_worker_isolated_persisted_recovery(tmp_path,monkeypatch):
    monkeypatch.setattr(app,'DATA',tmp_path); monkeypatch.setattr(app,'JOBS_DIR',tmp_path/'video-jobs')
    app.JOBS.clear()
    script=tmp_path/'s.txt'; script.write_text('hello')
    ck=tmp_path/'ck'; ck.mkdir(); (ck/'progress.json').write_text(json.dumps({'percent':42,'stage':'Generating scene','scene':2,'scenes':5}))
    job={'id':'abc123','status':'running','script':str(script),'duration':60,'aspect':'9:16','preset':'balanced','subtitles':True,'music':True,'model':'wan2.2-5b','preview_only':False,'auto_restarts':1,'worker_pid':999999,'log':[],'result':None,'progress':{'log_file':str(ck/'video.log'),'percent':1}}
    app.save_job(job)
    # dead worker, already auto-restarted once -> interrupted, progress from disk
    app.recover_jobs(auto_resume=True)
    got=app.load_job('abc123')
    assert got['status']=='error' and got['progress']['percent']==42
    assert 'Previous videos' in got['progress']['stage']
    # start_job spawns subprocess worker, not thread generation
    src=(ROOT/'video/app.py').read_text()
    assert '"--worker", job["id"]' in src and 'start_new_session=True' in src
    assert 'PYTORCH_MPS_HIGH_WATERMARK_RATIO' in src
    'failures>=60' in src

def test_proxy_autorestart():
    src=(ROOT/'src/telugu_book/web.py').read_text()
    assert '_restart_video_server' in src and 'auto-restart failed' in src
    assert 'for attempt in range(2)' in src
    for f in ['run.sh','Start Telugu Book.command']:
        assert 'while true' in (ROOT/f).read_text()
