"""Next book creation/processing pack UI/endpoints, build .6."""
import base64, http.client, json, sys, tempfile, threading, unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from telugu_book import APP_BUILD
from telugu_book.web import INDEX_HTML, WebApp
from tests.test_productive_ui import make_book

class Studio2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.app=WebApp(Path(self.tmp.name)/"web-data", pipeline_runner=lambda c,progress_callback=None:{})
        self.server=ThreadingHTTPServer(("127.0.0.1",0),self.app.handler_class())
        self.port=self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever,daemon=True).start()
        self.job=make_book(self.app)
        self.app.role_store.set_code("viewer","VIEW-ERCO-DE12")
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.tmp.cleanup()
    def req(self,method,path,payload=None,role=None,raw=None,ctype="application/json"):
        h={"Content-Type":ctype}
        if role:
            self.app._client_ip_override="192.168.1.50"
            h["Cookie"]="telugu_book_access="+self.app.cookie_for_role(role)
        else: self.app._client_ip_override=None
        body=raw if raw is not None else (json.dumps(payload).encode() if payload is not None else None)
        c=http.client.HTTPConnection("127.0.0.1",self.port,timeout=10)
        c.request(method,path,body=body,headers=h);r=c.getresponse();d=r.read();c.close()
        return r.status,json.loads(d or b"{}")
    def action(self,a,p=None,role=None):
        return self.req("POST","/api/studio/action",{"job_id":self.job["id"],"action":a,"payload":p or {}},role=role)
    def test_ui_build(self):
        self.assertEqual(APP_BUILD,"2026-12-28.53-windows-surya-auto-install")
        for t in ("EPUB / DOCX / text","importFile","Versions &amp; editorial",
                  "Proof &amp; Sanskrit","Matter &amp; profiles","Image prompts",
                  "Save version snapshot","Export parallel Markdown","Apply export profile"):
            self.assertIn(t,INDEX_HTML,t)
    def test_import_txt_creates_job(self):
        boundary="----tbtest"
        parts=[]
        def field(name,val):
            return f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n".encode()
        body=field("source_language","english")+field("model","gemma4:31b")+field("images","0")
        body+=f"--{boundary}\r\nContent-Disposition: form-data; name=\"import_file\"; filename=\"book.txt\"\r\nContent-Type: text/plain\r\n\r\n".encode()
        body+="My Book\nby Someone\n\nChapter 1\nHello world paragraph.\n".encode()
        body+=f"\r\n--{boundary}--\r\n".encode()
        status,data=self.req("POST","/api/jobs",raw=body,ctype=f"multipart/form-data; boundary={boundary}")
        self.assertEqual(status,201,data)
        job=data["job"]; self.assertEqual(job["source_type"],"import")
        jd=self.app.manager.job_dir(job["id"])
        self.assertTrue((jd/"website.json").exists())
        self.assertIn("Hello world",(jd/"website.json").read_text(encoding="utf-8"))
    def test_editorial_analysis_matter_image(self):
        s,d=self.action("version_snapshot",{"label":"v1","mark_build":True});self.assertEqual(s,200,d)
        vid=d["version"]["id"]
        s,d=self.action("version_diff",{"version_id":vid});self.assertEqual(s,200,d)
        s,d=self.action("workflow_transition",{"status":"review","actor":"Ed"});self.assertEqual(s,200,d)
        s,d=self.action("comment_add",{"text":"Check","target":"1.1","actor":"Ed"});self.assertEqual(s,200,d)
        cid=d["workflow"]["comments"][-1]["id"]
        s,d=self.action("comment_resolve",{"comment_id":cid,"actor":"Ed"});self.assertEqual(s,200,d)
        s,d=self.action("annotations_import",{"text":'[{"target":"1.1","text":"note"}]'});self.assertEqual(s,200,d)
        s,d=self.action("annotations_export",{"format":"csv"});self.assertIn("note",d["text"])
        s,d=self.action("change_list");self.assertEqual(s,200,d)
        s,d=self.action("proofread");self.assertEqual(s,200,d)
        s,d=self.action("sanskrit_analysis");self.assertEqual(s,200,d)
        s,d=self.action("parallel_export",{"format":"markdown"});self.assertEqual(s,200,d);self.assertIn("text",d)
        s,d=self.action("front_back_save",{"front_back":{"dedication":"For family","isbn":"978-0-306-40615-7"}})
        self.assertEqual(s,200,d)
        s,d=self.action("export_profile_apply",{"profile":"kindle"});self.assertEqual(s,200,d)
        s,d=self.action("image_prompt_save",{"image_id":"cover","prompt":"Ancient Hindu temple miniature painting, Varuna on makara, gold border, no text"})
        self.assertEqual(s,200,d)
        png=base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode()
        s,d=self.action("image_replace_upload",{"image_id":"cover","data_base64":png});self.assertEqual(s,200,d)
        ck=self.app.manager._checkpoint_dir(self.job)
        self.assertTrue((ck/"images"/"cover.png").exists())
        s,d=self.action("version_restore",{"version_id":vid});self.assertEqual(s,200,d)
    def test_viewer(self):
        s,_=self.action("proofread",role="viewer");self.assertEqual(s,200)
        s,_=self.action("version_snapshot",{"label":"x"},role="viewer");self.assertEqual(s,403)
        s,_=self.action("image_prompt_save",{"image_id":"cover","prompt":"x y z w"},role="viewer");self.assertEqual(s,403)
if __name__=="__main__": unittest.main()
