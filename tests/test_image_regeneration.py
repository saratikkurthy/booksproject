import json
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import pipeline, prompts
from telugu_book.config import (
    DEFAULT_IMAGE_MODEL, DEFAULT_IMAGE_STYLE, LEGACY_IMAGE_STYLE, Config)
from telugu_book.images import (
    IMAGE_QUALITY_VERSION, NEGATIVE_PROMPT, ImageBackendError,
    LocalImageGenerator, image_model_settings)
from telugu_book.models import Chapter, Verse, WordMeaning
from telugu_book.web import INDEX_HTML, JobManager, WebApp, _options_from


class FakeImage:
    def save(self, path):
        Path(path).write_bytes(b"fake-png")


class FakePipe:
    calls = []
    loads = []
    scheduler = types.SimpleNamespace(config={"scheduler": "default"})

    @classmethod
    def from_pretrained(cls, model, **kwargs):
        cls.loads.append((cls.__name__, model, kwargs))
        return cls()

    def enable_attention_slicing(self):
        self.attention_slicing = True

    def enable_vae_tiling(self):
        self.vae_tiling = True

    def to(self, device):
        self.device = device
        return self

    def __call__(self, prompt, width, height, num_inference_steps,
                 guidance_scale=None, negative_prompt=None,
                 true_cfg_scale=None, max_sequence_length=None):
        type(self).calls.append({
            "prompt": prompt, "width": width, "height": height,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "negative_prompt": negative_prompt,
            "true_cfg_scale": true_cfg_scale,
            "max_sequence_length": max_sequence_length,
        })
        return types.SimpleNamespace(images=[FakeImage()])


def fake_modules(pipeline_names):
    torch = types.ModuleType("torch")
    torch.float16 = "fp16"
    torch.bfloat16 = "bf16"
    torch.float32 = "fp32"
    torch.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: True))
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    diffusers = types.ModuleType("diffusers")
    for name in pipeline_names:
        cls = type(name, (FakePipe,), {"calls": [], "loads": []})
        setattr(diffusers, name, cls)

    class Scheduler:
        @classmethod
        def from_config(cls, config, **kwargs):
            return types.SimpleNamespace(config=config, kwargs=kwargs)

    diffusers.DPMSolverMultistepScheduler = Scheduler
    return {"torch": torch, "diffusers": diffusers}


class ImageRoutingTests(unittest.TestCase):
    def generate_with_fake(self, model):
        settings = image_model_settings(model)
        modules = fake_modules([settings.pipeline_name])
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                sys.modules, modules):
            gen = LocalImageGenerator(model, style="Hindu miniature")
            gen.generate("A rishi at a Hindu temple", Path(tmp) / "x.png",
                         width=1216, height=832)
            pipe_cls = getattr(modules["diffusers"], settings.pipeline_name)
            return settings, pipe_cls.loads[-1], pipe_cls.calls[-1]

    def test_preset_routing_and_settings(self):
        cases = {
            "Tongyi-MAI/Z-Image-Turbo": ("ZImagePipeline", 9, 0.0, None),
            "black-forest-labs/FLUX.2-klein-4B": (
                "Flux2KleinPipeline", 4, 1.0, None),
            "Qwen/Qwen-Image-2512": ("QwenImagePipeline", 50, None, 4.0),
            "stabilityai/stable-diffusion-xl-base-1.0": (
                "StableDiffusionXLPipeline", 40, 6.0, None),
            "black-forest-labs/FLUX.1-schnell": ("FluxPipeline", 4, 0.0, None),
            "black-forest-labs/FLUX.1-dev": ("FluxPipeline", 28, 3.5, None),
            "example/custom-model": ("DiffusionPipeline", 40, 6.0, None),
        }
        for model, expected in cases.items():
            with self.subTest(model=model):
                settings, load, call = self.generate_with_fake(model)
                self.assertEqual(
                    (settings.pipeline_name, settings.steps,
                     settings.guidance_scale, settings.true_cfg_scale),
                    expected)
                self.assertEqual(load[0], expected[0])
                self.assertEqual(call["num_inference_steps"], expected[1])
                self.assertEqual(call["guidance_scale"], expected[2])
                self.assertEqual(call["true_cfg_scale"], expected[3])
        self.assertEqual(
            image_model_settings("black-forest-labs/FLUX.1-schnell")
            .max_sequence_length, 256)
        self.assertEqual(
            image_model_settings("black-forest-labs/FLUX.1-dev")
            .max_sequence_length, 512)

    def test_no_negative_prompt_to_zimage_or_flux_and_dtype(self):
        for model in ("Tongyi-MAI/Z-Image-Turbo",
                      "black-forest-labs/FLUX.2-klein-4B",
                      "black-forest-labs/FLUX.1-schnell"):
            _settings, load, call = self.generate_with_fake(model)
            self.assertIsNone(call["negative_prompt"], model)
            self.assertEqual(load[2]["torch_dtype"], "bf16", model)
        _settings, load, call = self.generate_with_fake(
            "stabilityai/stable-diffusion-xl-base-1.0")
        self.assertEqual(load[2]["torch_dtype"], "fp16")
        self.assertEqual(load[2]["variant"], "fp16")
        for word in ("mosque", "minaret", "church", "cathedral", "cross",
                     "crescent", "stained glass", "hijab", "burqa",
                     "priest robe", "angel wings", "Middle Eastern",
                     "Buddhist monk robes", "Jain statue"):
            self.assertIn(word, NEGATIVE_PROMPT)
            self.assertIn(word, call["negative_prompt"])
        _settings, _load, qwen_call = self.generate_with_fake(
            "Qwen/Qwen-Image-2512")
        self.assertEqual(qwen_call["true_cfg_scale"], 4.0)
        self.assertIn("mosque", qwen_call["negative_prompt"])

    def test_missing_pipeline_class_has_clear_backend_error(self):
        modules = fake_modules([])
        with patch.dict(sys.modules, modules):
            gen = LocalImageGenerator("Tongyi-MAI/Z-Image-Turbo")
            with self.assertRaises(ImageBackendError) as caught:
                gen.generate("scene", Path("unused.png"))
        message = str(caught.exception)
        self.assertIn("too old", message)
        self.assertIn("ZImagePipeline", message)
        self.assertIn("existing setup flow", message)
        self.assertIn("no text is regenerated", message)

    def test_hindu_style_and_prompts_source_aware(self):
        config = Config()
        self.assertEqual(config.image_model, DEFAULT_IMAGE_MODEL)
        self.assertEqual(config.image_style, DEFAULT_IMAGE_STYLE)
        for phrase in ("authentic Hindu", "Pahari/Rajput", "vahana",
                       "dhoti", "angavastram", "tilak", "sacred thread",
                       "rudraksha", "shikhara", "gopuram", "diya",
                       "lotus", "conch", "kamandalu", "floral border"):
            self.assertIn(phrase, config.image_style)
        _system, scene = prompts.image_prompt("అర్థం", "వివరణ", "sanskrit")
        self.assertIn("2-3 detailed English sentences", scene)
        self.assertIn("ancient Hindu/Indian sacred", scene)
        self.assertIn("do not invent deity attributes", scene)
        self.assertIn("no other-religion", scene)
        _system, cover = prompts.cover_prompt("Title", "Intro", "telugu")
        self.assertIn("ancient Hindu/Indian sacred", cover)
        _system, english = prompts.image_prompt(
            "meaning", "summary", "english")
        self.assertIn("Preserve the source's own tradition", english)
        self.assertIn("Do not force Hindu elements", english)
        self.assertNotIn("State explicitly that this is an ancient Hindu",
                         english)
        english_config = Config(source_language="english")
        self.assertNotIn("Hindu", english_config.effective_image_style)
        self.assertIn("source's own", english_config.effective_image_style)
        self.assertNotEqual(IMAGE_QUALITY_VERSION,
                            "miniature-dpmpp-karras-28-guidance-6.5-v3")


class PromptLLM:
    def __init__(self):
        self.prompts = []

    def generate(self, system, prompt, **kwargs):
        self.prompts.append(prompt)
        if "book-cover" in prompt:
            return "Varuna in an ancient Hindu temple by the sea."
        if "visual scene" in prompt:
            return "Shaunaka and rishis in dhoti at a Hindu ashram."
        if "caption" in prompt:
            return "ఋషులు ఆశ్రమంలో ఉన్నారు."
        raise AssertionError(f"unexpected text-generation prompt: {prompt}")


class FakeImageGenerator:
    def __init__(self, fail=False, on_generate=None):
        self.fail = fail
        self.on_generate = on_generate
        self.prompts = []

    def generate(self, prompt, output_path, width=None, height=None):
        self.prompts.append(prompt)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        if self.fail:
            Path(output_path).write_bytes(b"partial-new-image")
            raise ImageBackendError("image model failed to load")
        Path(output_path).write_bytes(b"new-image:" + prompt.encode())
        if self.on_generate:
            self.on_generate()
        return output_path


class RegeneratePipelineTests(unittest.TestCase):
    def make_book(self, root: Path):
        output = root / "output"
        checkpoint = output / ".checkpoint-telugu-book"
        (checkpoint / "verses").mkdir(parents=True)
        (checkpoint / "images").mkdir(parents=True)
        chapter = Chapter(1, "प्रथमोऽध्यायः", "ప్రథమోఽధ్యాయః", 1)
        verse = Verse(
            id="v000004", global_index=4, chapter_index=1, number="4",
            devanagari="शौनकाद्या ऋषयः", telugu="శౌనకాద్యా ఋషయః",
            pratipadartha=[WordMeaning("శౌనకాద్యాః", "శౌనకాది ఋషులు")],
            tatparyam="శౌనకాది ఋషులు ఆశ్రమంలో ఉన్నారు.",
            summary="శౌనకాది ఋషులు పవిత్ర ఆశ్రమంలో కూర్చుని ధర్మం గురించి వింటున్నారు.",
            bhavam="ఋషుల సమావేశం.", status="done",
            image_path=str(checkpoint / "images" / "v000004.png"),
            image_prompt="old mixed-religion prompt",
            image_caption="old caption", image_fingerprint="old-fingerprint")
        (checkpoint / "segmentation.json").write_text(json.dumps({
            "chapters": [chapter.to_dict()],
            "verses": [verse.to_dict()],
        }, ensure_ascii=False), encoding="utf-8")
        (checkpoint / "verses" / "v000004.json").write_text(
            json.dumps(verse.to_dict(), ensure_ascii=False),
            encoding="utf-8")
        (checkpoint / "introduction.json").write_text(json.dumps(
            {"fingerprint": "old", "text": "పుస్తక పరిచయం."},
            ensure_ascii=False), encoding="utf-8")
        (checkpoint / "images" / "cover.png").write_bytes(b"old-cover")
        (checkpoint / "images" / "v000004.png").write_bytes(b"old-scene")
        output.mkdir(parents=True, exist_ok=True)
        (output / "telugu-book.docx").write_bytes(b"old-docx")
        (output / "telugu-book.pdf").write_bytes(b"old-pdf")
        return output, checkpoint, verse

    def run_images(self, root, generator, llm=None, target=None,
                   cancel_event=None):
        output = root / "output"
        config = Config(
            output_dir=output, title="వారుణోపపురాణం", images_only=True,
            force_regenerate_images=True, regenerate_image_target=target,
            image_model="Tongyi-MAI/Z-Image-Turbo",
            cancel_event=cancel_event)
        originals = {name: getattr(pipeline, name) for name in (
            "build_docx", "convert_docx_to_pdf", "pdf_outline_pages")}

        def build_docx(chapters, verses, path, *args, **kwargs):
            Path(path).write_bytes(
                b"new-docx:" + str(kwargs.get("cover_image")).encode()
                + b":" + ",".join(v.image_path or "" for v in verses).encode())

        def convert(docx, pdf, **kwargs):
            Path(pdf).write_bytes(b"new-pdf:" + Path(docx).read_bytes())

        pipeline.build_docx = build_docx
        pipeline.convert_docx_to_pdf = convert
        pipeline.pdf_outline_pages = lambda _path: {}
        try:
            return pipeline.run_pipeline(
                config, llm=llm or PromptLLM(), image_generator=generator)
        finally:
            for name, value in originals.items():
                setattr(pipeline, name, value)

    def test_completed_book_regenerates_images_reusing_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output, checkpoint, verse = self.make_book(root)
            llm = PromptLLM()
            generator = FakeImageGenerator()
            report = self.run_images(root, generator, llm=llm)
            self.assertEqual(report["images_regenerated"], 2)
            self.assertEqual(report["images_generated_or_reused"], 2)
            self.assertEqual(report["images_skipped"], 0)
            self.assertTrue((checkpoint / "images" / "cover.png")
                            .read_bytes().startswith(b"new-image:"))
            self.assertTrue((checkpoint / "images" / "v000004.png")
                            .read_bytes().startswith(b"new-image:"))
            saved = json.loads((checkpoint / "verses" / "v000004.json")
                               .read_text(encoding="utf-8"))
            self.assertEqual(saved["tatparyam"], verse.tatparyam)
            self.assertEqual(saved["summary"], verse.summary)
            self.assertNotEqual(saved["image_prompt"],
                                "old mixed-religion prompt")
            self.assertNotEqual(saved["image_fingerprint"], "old-fingerprint")
            self.assertTrue((output / "telugu-book.docx")
                            .read_bytes().startswith(b"new-docx:"))
            self.assertTrue((output / "telugu-book.pdf")
                            .read_bytes().startswith(b"new-pdf:"))
            self.assertTrue(all("pratipadartha" not in p.lower()
                                for p in llm.prompts))
            self.assertTrue(any("ancient Hindu" in p for p in llm.prompts))

    def test_backend_failure_keeps_old_images_and_book(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output, checkpoint, _verse = self.make_book(root)
            with self.assertRaises(RuntimeError) as caught:
                self.run_images(root, FakeImageGenerator(fail=True))
            self.assertIn("previous images and book are kept",
                          str(caught.exception))
            self.assertEqual((checkpoint / "images" / "cover.png")
                             .read_bytes(), b"old-cover")
            self.assertEqual((checkpoint / "images" / "v000004.png")
                             .read_bytes(), b"old-scene")
            self.assertEqual((output / "telugu-book.docx").read_bytes(),
                             b"old-docx")
            self.assertEqual((output / "telugu-book.pdf").read_bytes(),
                             b"old-pdf")
            # Fixing the backend and clicking again completes the run.
            report = self.run_images(root, FakeImageGenerator())
            self.assertEqual(report["images_regenerated"], 2)

    def test_single_cover_and_scene_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _output, checkpoint, _verse = self.make_book(root)
            report = self.run_images(
                root, FakeImageGenerator(), target="cover")
            self.assertEqual(report["images_regenerated"], 1)
            self.assertTrue((checkpoint / "images" / "cover.png")
                            .read_bytes().startswith(b"new-image:"))
            self.assertEqual((checkpoint / "images" / "v000004.png")
                             .read_bytes(), b"old-scene")
            report = self.run_images(
                root, FakeImageGenerator(), target="v000004")
            self.assertEqual(report["images_regenerated"], 1)
            self.assertTrue((checkpoint / "images" / "v000004.png")
                            .read_bytes().startswith(b"new-image:"))

    def test_stop_then_regenerate_resumes_remaining_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output, checkpoint, _verse = self.make_book(root)
            cancel = threading.Event()
            generator = FakeImageGenerator(on_generate=cancel.set)
            with self.assertRaises(pipeline.PipelineCancelled):
                self.run_images(root, generator, cancel_event=cancel)
            self.assertTrue((checkpoint / "images" / "cover.png")
                            .read_bytes().startswith(b"new-image:"))
            self.assertEqual((checkpoint / "images" / "v000004.png")
                             .read_bytes(), b"old-scene")
            self.assertEqual((output / "telugu-book.pdf").read_bytes(),
                             b"old-pdf")
            second = FakeImageGenerator()
            report = self.run_images(root, second)
            self.assertEqual(len(second.prompts), 1)  # scene only
            self.assertEqual(report["images_regenerated"], 1)
            self.assertTrue((output / "telugu-book.pdf")
                            .read_bytes().startswith(b"new-pdf:"))


class RegenerateWebTests(unittest.TestCase):
    def test_presets_defaults_existing_job_and_ui(self):
        options = _options_from({})
        self.assertEqual(options["image_model"], DEFAULT_IMAGE_MODEL)
        self.assertEqual(options["image_style"], DEFAULT_IMAGE_STYLE)
        existing = _options_from({}, existing={
            "image_model": "stabilityai/stable-diffusion-xl-base-1.0",
            "image_style": LEGACY_IMAGE_STYLE,
            "model": "gemma4:31b",
        })
        self.assertEqual(existing["image_model"],
                         "stabilityai/stable-diffusion-xl-base-1.0")
        self.assertEqual(existing["image_style"], DEFAULT_IMAGE_STYLE)
        custom = _options_from({"image_model": "example/custom-image"})
        self.assertEqual(custom["image_model"], "example/custom-image")
        for text in ("High quality (recommended)", "~33 GB", "~24 GB",
                     "~58 GB", "Balanced/current", "Custom model ID",
                     "Regenerate images for this processed book",
                     "Regenerate all images", "Regenerate cover only",
                     "Regenerate this image", "Stop image regeneration",
                     "no text is regenerated"):
            self.assertIn(text, INDEX_HTML)

    def test_manager_and_endpoint_regenerate_images(self):
        configs = []

        def fake_pipeline(config, progress_callback=None):
            configs.append(config)
            if progress_callback:
                progress_callback("Regenerate images 1/1: generating cover")
            config.output_dir.mkdir(parents=True, exist_ok=True)
            (config.output_dir / "telugu-book.pdf").write_bytes(b"%PDF-new")
            (config.output_dir / "telugu-book.docx").write_bytes(b"new-docx")
            return {"images_generated_or_reused": 1,
                    "images_regenerated": 1, "images_skipped": 0}

        with tempfile.TemporaryDirectory() as tmp:
            app = WebApp(Path(tmp), pipeline_runner=fake_pipeline)
            manager = app.manager
            job = manager.create_job(
                {"model": "gemma4:31b",
                 "image_model": "stabilityai/stable-diffusion-xl-base-1.0"},
                {"type": "upload", "name": "book.pdf", "title": "Book"})
            checkpoint = (manager.job_dir(job["id"]) / "output"
                          / ".checkpoint-telugu-book")
            (checkpoint / "images").mkdir(parents=True)
            (checkpoint / "segmentation.json").write_text(json.dumps({
                "chapters": [], "verses": [{
                    "id": "v000004", "number": "4", "global_index": 4}]}),
                encoding="utf-8")
            (checkpoint / "images" / "cover.png").write_bytes(b"old")
            job["status"] = "done"
            job["report"] = {"verses_found": 1, "chapters": 1}
            server = ThreadingHTTPServer(("127.0.0.1", 0), app.handler_class())
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                request = urllib.request.Request(
                    f"{base}/api/jobs/{job['id']}/regenerate-images",
                    data=json.dumps({
                        "target": "cover",
                        "options": {
                            "image_model": "Tongyi-MAI/Z-Image-Turbo",
                            "image_frequency": "scene",
                            "image_every": 12,
                            "image_size": 1024,
                            "image_style": DEFAULT_IMAGE_STYLE,
                            # Must be ignored: image regeneration cannot
                            # change text/model settings.
                            "model": "should-not-apply",
                        }}).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request) as resp:
                    payload = json.loads(resp.read())
                self.assertEqual(payload["job"]["operation"],
                                 "regenerate-images")
                deadline = time.time() + 10
                while time.time() < deadline and job["status"] not in {
                        "done", "failed"}:
                    time.sleep(0.02)
                self.assertEqual(job["status"], "done", job.get("error"))
                config = configs[-1]
                self.assertTrue(config.images_only)
                self.assertTrue(config.force_regenerate_images)
                self.assertEqual(config.regenerate_image_target, "cover")
                self.assertEqual(config.image_model,
                                 "Tongyi-MAI/Z-Image-Turbo")
                self.assertEqual(job["options"]["model"], "gemma4:31b")
                self.assertEqual(job["report"]["verses_found"], 1)
                with urllib.request.urlopen(
                        f"{base}/api/jobs/{job['id']}/images") as resp:
                    images = json.loads(resp.read())["images"]
                self.assertEqual(images[0]["id"], "cover")
                self.assertTrue(images[0]["exists"])
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
