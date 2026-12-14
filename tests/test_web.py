import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.web import (
    load_review_overrides,
    save_review_override,
    INDEX_HTML,
    WebApp,
    available_models,
    default_model,
    _workers_from,
    archive_leaf_hint,
    choose_archive_pdf,
    merge_page_specs,
    parse_multipart,
    parse_progress,
    retrieve,
)


class FakeLLM:
    def generate(self, system, prompt, json_mode=False, temperature=0.2, max_tokens=None):
        assert "Verse 5" in prompt
        return "కర్మ చేయకుండా ఎవరూ ఉండలేరు. [Verse 5 (PDF page 107)]"


PIPELINE_CONFIGS = []


def fake_pipeline(config, progress_callback=None):
    PIPELINE_CONFIGS.append(config)
    for message in [
        "page 1/2 (PDF page 107): rendering/OCR",
        "page 1/2: OCR correction (local LLM)",
        "Segmentation: 1 chapter(s), 1 verse(s)/segment(s), 0 unreadable",
        "verse 1/1: pratipadartha/tatparyam/vivaranam/bhavam",
        "verse 1 done (tatparyam 5 words, summary 9 words)",
        "Word book written: x.docx",
        "PDF book written: x.pdf",
        "Done: 1 verses, 0 unreadable, 0 failed, 0 images.",
    ]:
        if progress_callback:
            progress_callback(message)
    output = config.output_dir
    checkpoint = output / ".checkpoint-telugu-book" / "verses"
    checkpoint.mkdir(parents=True, exist_ok=True)
    (checkpoint / "v000001.json").write_text(json.dumps({
        "id": "v000001", "number": "5", "global_index": 1, "source_page": 107,
        "devanagari": "न हि कश्चित्क्षणमपि जातु तिष्ठत्यकर्मकृत्",
        "telugu": "న హి కశ్చిత్క్షణమపి జాతు తిష్ఠత్యకర్మకృత్",
        "pratipadartha": [{"word": "కర్మ", "meaning": "పని"}],
        "tatparyam": "కర్మ చేయకుండా ఎవరూ ఒక్క క్షణం కూడా ఉండలేరు.",
        "summary": "ప్రతి మనిషి ఏదో ఒక పని చేస్తూనే ఉంటాడు.",
    }, ensure_ascii=False), encoding="utf-8")
    output.mkdir(parents=True, exist_ok=True)
    (output / "telugu-book.pdf").write_bytes(b"%PDF-fake")
    (output / "telugu-book.docx").write_bytes(b"fake-docx")
    (output / "telugu-book.corrected.txt").write_text(
        "--- page 107 ---\nन हि कश्चित्क्षणमपि", encoding="utf-8")
    return {"pages_processed": [107], "chapters": 1, "verses_found": 1,
            "unreadable_verses": 0, "failed_verses": 0,
            "images_generated_or_reused": 0, "images_skipped": 0}


class WebUnitTests(unittest.TestCase):
    def test_default_workers_is_eight(self):
        self.assertEqual(_workers_from(None), 8)
        self.assertEqual(_workers_from("bad"), 8)

    def test_web_choices_are_installed_ollama_models_only(self):
        from unittest.mock import patch

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"models": [
                    {"name": "gemma3:27b-it-q8_0"},
                    {"name": "custom:latest"},
                    {"name": "gemma3:27b-it-q8_0"},
                ]}).encode()

        with patch("telugu_book.web.urllib.request.urlopen",
                   return_value=Response()):
            self.assertEqual(available_models(),
                             ["gemma3:27b-it-q8_0", "custom:latest"])

    def test_default_model_is_not_simply_first_installed(self):
        # A newly pulled benchmark model must not silently become the
        # new-job default just because Ollama lists it first.
        self.assertEqual(
            default_model(["gemma3:27b-it-q8_0",
                           "qwen2.5:32b-instruct-q4_K_M",
                           "qwen3:32b-q4_K_M"]),
            "qwen3:32b-q4_K_M")
        self.assertEqual(
            default_model(["gemma3:27b-it-q8_0", "custom:latest"]),
            "gemma3:27b-it-q8_0")
        # The browser remembers the user's own last choice.
        self.assertIn("teluguBookModel", INDEX_HTML)
        self.assertIn("d.default_model", INDEX_HTML)

    def test_archive_helpers(self):
        self.assertEqual(
            archive_leaf_hint(
                "https://archive.org/details/gita-ananda-bhashya-tika/page/n106/mode/1up"),
            107,
        )
        chosen = choose_archive_pdf([
            {"name": "book_text.pdf", "source": "derivative", "size": "900"},
            {"name": "Gita Ananda Bhashya Tika.pdf",
             "source": "original", "size": "91661363"},
        ])
        self.assertEqual(chosen["name"], "Gita Ananda Bhashya Tika.pdf")

    def test_merge_page_specs_for_same_job(self):
        self.assertEqual(merge_page_specs("30-34", "35-39"), "30-39")
        self.assertEqual(merge_page_specs("30-34", "40,38-39"), "30-34,38-40")
        self.assertEqual(merge_page_specs("30-34", "32-36"), "30-36")
        self.assertIsNone(merge_page_specs("30-34", ""))
        self.assertIsNone(merge_page_specs(None, "35-39"))
        with self.assertRaises(ValueError):
            merge_page_specs("30-34", "39-35")

    def test_multipart_and_progress(self):
        body = (
            b"--BOUND\r\nContent-Disposition: form-data; name=\"pages\"\r\n\r\n"
            b"107-111\r\n--BOUND\r\nContent-Disposition: form-data; "
            b"name=\"pdf\"; filename=\"book.pdf\"\r\n"
            b"Content-Type: application/pdf\r\n\r\n%PDF-1.4 fake\r\n--BOUND--\r\n"
        )
        fields, files = parse_multipart(body, "multipart/form-data; boundary=BOUND")
        self.assertEqual(fields["pages"], "107-111")
        self.assertEqual(files["pdf"][0], "book.pdf")
        self.assertTrue(files["pdf"][1].startswith(b"%PDF-"))
        self.assertEqual(parse_progress("page 1/2 (PDF page 107): rendering/OCR")[0], "ocr")
        self.assertEqual(parse_progress("verse 1/1: pratipadartha/tatparyam/vivaranam/bhavam")[0],
                         "generation")
        # Page index is not a completed count (parallel correction
        # finishes out of order), so no percent is derived from it.
        self.assertEqual(
            parse_progress("page 2/4: correction complete"),
            ("correction", None))
        self.assertEqual(
            parse_progress("verse 9 done (2/4 generation complete; x)"),
            ("generation", 67.0))

    def test_retrieval_prefers_matching_verse(self):
        chunks = [
            {"id": "a", "label": "Verse 1", "text": "ధర్మక్షేత్రే కురుక్షేత్రే"},
            {"id": "b", "label": "Verse 5", "text": "కర్మ చేయకుండా ఎవరూ ఉండలేరు"},
        ]
        self.assertEqual(retrieve(chunks, "కర్మ గురించి ఏమిటి?")[0]["id"], "b")


class WebIntegrationTests(unittest.TestCase):
    def test_upload_process_progress_and_chat(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = WebApp(Path(tmp), pipeline_runner=fake_pipeline,
                         llm_factory=lambda model: FakeLLM())
            server = ThreadingHTTPServer(("127.0.0.1", 0), app.handler_class())
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                with urllib.request.urlopen(base + "/") as resp:
                    html = resp.read().decode("utf-8")
                self.assertIn("Chat with the processed file", html)
                self.assertIn("jobSentence", html)
                self.assertIn("Local model (new jobs only)", html)
                self.assertIn("Model for resume / new / unfinished pages", html)
                self.assertIn("Parallel workers", html)

                boundary = "----testboundary"
                body = b""
                for name, value in [("pages", "107-111"),
                                    ("model", "qwen3:32b-q4_K_M"),
                                    ("images", "0"), ("ocr_correction", "1"), ("workers", "12")]:
                    body += (f"--{boundary}\r\nContent-Disposition: form-data; "
                             f'name="{name}"\r\n\r\n{value}\r\n').encode()
                body += (f"--{boundary}\r\nContent-Disposition: form-data; "
                         'name="pdf"; filename="book.pdf"\r\n'
                         "Content-Type: application/pdf\r\n\r\n").encode()
                body += b"%PDF-1.4 fake\r\n" + f"--{boundary}--\r\n".encode()
                request = urllib.request.Request(
                    base + "/api/jobs", data=body, method="POST",
                    headers={"Content-Type":
                             f"multipart/form-data; boundary={boundary}"})
                with urllib.request.urlopen(request) as resp:
                    job = json.loads(resp.read())["job"]

                deadline = time.time() + 10
                while time.time() < deadline:
                    with urllib.request.urlopen(
                            f"{base}/api/jobs/{job['id']}") as resp:
                        detail = json.loads(resp.read())
                    if detail["job"]["status"] == "done":
                        break
                    time.sleep(0.05)
                self.assertEqual(detail["job"]["status"], "done")
                self.assertEqual(detail["job"]["progress"], 100)
                self.assertTrue(any("rendering/OCR" in e["message"]
                                    for e in detail["events"]))
                self.assertTrue(detail["job"]["downloads"])

                request = urllib.request.Request(
                    f"{base}/api/jobs/{job['id']}/chat",
                    data=json.dumps({"question": "కర్మ గురించి ఏమిటి?"})
                    .encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request) as resp:
                    chat = json.loads(resp.read())
                self.assertIn("కర్మ", chat["answer"])
                self.assertEqual(chat["sources"][0]["label"],
                                 "Verse 5 (PDF page 107)")
                self.assertIn("search_seconds", chat["timing"])
                self.assertIn("model_seconds", chat["timing"])
                self.assertIn("total_seconds", chat["timing"])

                request = urllib.request.Request(
                    f"{base}/api/jobs/{job['id']}/add-pages",
                    data=json.dumps({
                        "pages": "112-113",
                        "model": "qwen3:30b-a3b-instruct-2507-q4_K_M",
                        "workers": 64,
                    }).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request) as resp:
                    updated = json.loads(resp.read())["job"]
                self.assertEqual(updated["options"]["pages"], "107-113")
                # Model switch applies to new/unfinished work only, with
                # completed checkpoints from the old model kept.
                self.assertEqual(
                    updated["options"]["model"],
                    "qwen3:30b-a3b-instruct-2507-q4_K_M")
                self.assertEqual(
                    updated["options"]["checkpoint_models"],
                    ["qwen3:32b-q4_K_M"])
                self.assertTrue(
                    updated["options"]["keep_completed_on_model_change"])
                deadline = time.time() + 10
                while time.time() < deadline:
                    with urllib.request.urlopen(
                            f"{base}/api/jobs/{job['id']}") as resp:
                        detail = json.loads(resp.read())
                    if detail["job"]["status"] == "done":
                        break
                    time.sleep(0.05)
                self.assertEqual(detail["job"]["status"], "done")
                config = PIPELINE_CONFIGS[-1]
                self.assertEqual(
                    config.llm_model,
                    "qwen3:30b-a3b-instruct-2507-q4_K_M")
                self.assertEqual(
                    config.previous_llm_models, ("qwen3:32b-q4_K_M",))
                self.assertTrue(config.keep_completed_on_model_change)
                self.assertEqual(config.workers, 64)
                # Resume can also switch model/workers for unfinished work.
                request = urllib.request.Request(
                    f"{base}/api/jobs/{job['id']}/resume",
                    data=json.dumps({
                        "model": "qwen2.5:32b-instruct-q4_K_M",
                        "workers": 32,
                    }).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request) as resp:
                    resumed = json.loads(resp.read())["job"]
                self.assertEqual(
                    resumed["options"]["model"],
                    "qwen2.5:32b-instruct-q4_K_M")
                self.assertEqual(resumed["options"]["workers"], 32)
                self.assertIn(
                    "qwen3:30b-a3b-instruct-2507-q4_K_M",
                    resumed["options"]["checkpoint_models"])
                deadline = time.time() + 10
                while time.time() < deadline:
                    with urllib.request.urlopen(
                            f"{base}/api/jobs/{job['id']}") as resp:
                        detail = json.loads(resp.read())
                    if detail["job"]["status"] == "done":
                        break
                    time.sleep(0.05)
                self.assertEqual(detail["job"]["status"], "done")
                self.assertEqual(PIPELINE_CONFIGS[-1].workers, 32)
            finally:
                server.shutdown()
                server.server_close()


class ReviewWorkflowTests(unittest.TestCase):
    def test_save_and_load_override(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            job_dir = Path(tmp)
            save_review_override(job_dir, "v000001", {
                "tatparyam": "సరిచేసిన తాత్పర్యం", "reviewed": True})
            data = load_review_overrides(job_dir)
            self.assertEqual(data["v000001"]["tatparyam"], "సరిచేసిన తాత్పర్యం")
            self.assertTrue(data["v000001"]["reviewed"])


if __name__ == "__main__":
    unittest.main()
