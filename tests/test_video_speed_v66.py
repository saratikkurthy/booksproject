import importlib.util, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from telugu_book import APP_BUILD
spec=importlib.util.spec_from_file_location('vapp66',ROOT/'video/app.py'); app=importlib.util.module_from_spec(spec); sys.modules['vapp66']=app; spec.loader.exec_module(app)

def test_build():
    assert APP_BUILD=='2027-01-01.67-video-resume-honesty'==app.BUILD

def test_presets_much_less_work_than_7h_run():
    # old balanced: 20 shots,32 steps,97 frames,432x768 = 7+ h for 120s
    old=20*32*97*432*768
    for name,cfg in app.PRESETS.items():
        w,h=app.preset_dims('9:16',name)
        shots=round(120/cfg['shot_seconds'])
        work=shots*cfg['steps']*cfg['frames']*w*h
        assert work < old, name
    b=app.PRESETS['balanced']
    assert (b['steps'],b['frames'],b['shot_seconds'])==(20,49,10.0)
    assert app.preset_dims('9:16','balanced')==(288,512)
    assert app.PRESETS['fast']['shot_seconds']==12.0
    assert app.PRESETS['quality']['steps']==32

def test_honest_estimates():
    shots,mins=app.estimate_minutes(120,'balanced')
    assert shots==12 and 25<mins<70, mins
    assert app.estimate_minutes(120,'fast')[1] < mins
    assert app.estimate_minutes(120,'quality')[1] > 180
    # bigger model honestly slower
    assert app.estimate_minutes(120,'balanced','wan-14b')[1] > mins*2
    src=(ROOT/'video/app.py').read_text()
    assert 'Honest estimate on M2 Max' in src and '7+ hour' in src
    assert 'mi_mode=blend' in src and 'mi_mode=mci' not in src
    assert 'v66-video-speed' in src
