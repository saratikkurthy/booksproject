import io
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import zipfile
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.checkpoint import CheckpointStore, fingerprint
from telugu_book.docx_book import build_docx
from telugu_book.generation import (
    correct_ocr_page,
    correct_verse_text,
    ensure_bhavam,
    ensure_pratipadartha,
    ensure_summary,
    ensure_tatparyam,
    generate_verse,
    review_verse_fields,
    summary_target_words,
)
from telugu_book.config import Config
from telugu_book.images import ImageBackendError, LocalImageGenerator, should_generate
from telugu_book.llm import LLMUnavailableError, LocalLLM, parse_json_response
from telugu_book.models import UNREADABLE, Chapter, Verse, WordMeaning
from telugu_book.pdf_pages import (
    extraction_damage, normalize_digital_text, parse_page_range, preprocess)
from telugu_book.segmentation import segment_pages
from telugu_book.transliteration import devanagari_to_telugu, word_count


DETAILED_BHAVAM = " ".join(
    [f"భావవివరణపదం{i}" for i in range(90)]) + "."

class FakeLLM:
    """Deterministic stand-in: proves validation/re-ask without a real model."""

    def __init__(self):
        self.calls = []
        self.summary_attempts = 0

    def generate(self, system, prompt, json_mode=False, temperature=0.2,
                 max_tokens=None, context_tokens=None):
        self.calls.append(prompt)
        if json_mode and "bhavam" in prompt:
            return json.dumps({"bhavam": DETAILED_BHAVAM, "note": ""}, ensure_ascii=False)
        if json_mode:
            return json.dumps({"w": [
                [1, "ధర్మక్షేత్రే", "ధర్మక్షేత్రంలో"],
                [2, "కురుక్షేత్రే", "కురుక్షేత్రంలో"],
            ]}, ensure_ascii=False)
        if "vivaranam" in prompt or "expanded explanation" in prompt:
            self.summary_attempts += 1
            if self.summary_attempts == 1:
                return "చిన్న వివరణ."  # too short: must be regenerated
            return ("ఇది సామాన్య పాఠకుడికి సులభంగా అర్థమయ్యే వివరణ. "
                    "కురుక్షేత్రం అనే పవిత్ర స్థలంలో రెండు సైన్యాలు "
                    "యుద్ధానికి సిద్ధంగా నిలబడ్డాయి. ధృతరాష్ట్రుడు "
                    "అక్కడ ఏమి జరిగిందో తెలుసుకోవాలని ఆత్రుతగా అడుగుతున్నాడు. "
                    "ఈ ప్రశ్నతోనే మొత్తం గీతా సంవాదం ప్రారంభమవుతుంది.")
        return "ధృతరాష్ట్రుడు కురుక్షేత్రంలో ఏమి జరిగిందని అడుగుతున్నాడు."


class TransliterationTests(unittest.TestCase):
    def test_gita_1_1(self):
        self.assertEqual(
            devanagari_to_telugu("धर्मक्षेत्रे कुरुक्षेत्रे"),
            "ధర్మక్షేత్రే కురుక్షేత్రే",
        )

    def test_conjuncts_digits_danda(self):
        self.assertEqual(devanagari_to_telugu("श्रीकृष्णः ॥ १ ॥"), "శ్రీకృష్ణః ॥ ౧ ॥")
        self.assertEqual(devanagari_to_telugu("ॐ"), "౐")


class SegmentationTests(unittest.TestCase):
    def test_chapters_verses_unreadable(self):
        text = (
            "अथ प्रथमोऽध्यायः\n"
            "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।\n"
            "मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥ १ ॥\n"
            f"{UNREADABLE}\n"
            "द्वितीयोऽध्यायः\n"
            "सञ्जय उवाच ।\n"
            "दृष्ट्वा तु पाण्डवानीकम् ॥ २ ॥\n"
        )
        chapters, verses = segment_pages([(1, text)])
        self.assertGreaterEqual(len(chapters), 2)
        self.assertEqual(verses[0].number, "1")
        self.assertIn("ధర్మక్షేత్రే", verses[0].telugu)
        self.assertTrue(any(v.is_unreadable for v in verses))

    def test_typeset_numbered_verses_speaker_and_colophon(self):
        text = (
            "वारुणोपपुराणम्\nश्री गणेशाय नमः\nप्रथमोऽध्यायः\n"
            "यस्मिन् नाम च रूपं च कल्पितं परमार्थतः\n"
            "अविक्रियं सर्वगं यत्तद्ब्रह्मपरमं भजे १\n"
            "ऋषयः\nपुरा सरस्वतीतीरे शौनकाद्या महर्षयः २\n"
            "इति श्रीवारुणोपपुराणे आख्यानकथनं प्रथमोऽध्यायः\n"
            "द्वितीयोऽध्यायः\nधर्मः कर्म च फलम् १\n")
        chapters, verses = segment_pages([(1, text)])
        self.assertEqual(len(chapters), 2)
        self.assertEqual([v.number for v in verses], ["1", "2", "1"])
        self.assertEqual(verses[1].speaker_devanagari, "ऋषयः")
        self.assertEqual(chapters[0].subtitle_devanagari, "आख्यानकथनं")
        self.assertEqual(chapters[0].invocation_devanagari, "श्री गणेशाय नमः")

    def test_speaker_heading_is_boundary_after_unnumbered_verse(self):
        text = (
            "प्रचेतसमहाभाग नदीनदपतेः पते ५\n"
            "वद निस्संशयं ज्ञानं येन पश्याम तत्पदम् ६\n"
            "नमस्कृत्वा प्रमेयाय बभाषे ऋषिसंसदि\n"
            "वरुण उवाच\n"
            "नमोऽव्ययाय नित्याय व्यापिने सर्वमुक्तये ८\n")
        _chapters, verses = segment_pages([(1, text)])
        self.assertEqual([v.number for v in verses], ["5", "6", "7", "8"])
        self.assertNotIn("वरुण उवाच", verses[2].devanagari)
        self.assertEqual(verses[3].speaker_devanagari, "वरुण उवाच")

    def test_duplicate_verse_numbers_renumber_and_page_number_dropped(self):
        text = (
            "धर्मः कर्म च फलम् ७\n"
            "भक्तिः ज्ञानं च शान्तिः ७\n"
            "सत्यं दया च क्षमा ८\n"
            "योगः मोक्षः च आत्मा\n"
            "1\n")
        _chapters, verses = segment_pages([(1, text)])
        self.assertEqual([v.number for v in verses], ["7", "8", "9", "10"])
        self.assertNotIn("\n1", verses[-1].devanagari)

    def test_generic_book_repeated_header_speaker_and_colophon(self):
        pages = [
            (1, "कठोपनिषत् भाष्यम्\nप्रथमोऽध्यायः\nधर्मः कर्म च फलम् १\n"),
            (2, "कठोपनिषत् भाष्यम्\nभक्तिः ज्ञानं च शान्तिः २\n"),
            (3, "कठोपनिषत् भाष्यम्\nनारद उवाच\nसत्यं दया च क्षमा ३\n"
                "इति कठोपनिषदि शान्तिकथनं प्रथमोऽध्यायः\n"),
            (4, "कठोपनिषत् भाष्यम्\nद्वितीयोऽध्यायः\nयोगः मोक्षः च आत्मा १\n"),
        ]
        chapters, verses = segment_pages(pages)
        self.assertEqual([v.number for v in verses], ["1", "2", "3", "1"])
        self.assertTrue(all("भाष्यम्" not in v.devanagari for v in verses))
        self.assertEqual(verses[2].speaker_devanagari, "नारद उवाच")
        self.assertEqual(chapters[0].subtitle_devanagari, "शान्तिकथनं")

    def test_numbered_book_fragments_speaker_colophon_exact_count(self):
        # Synthetic numbered book: invocation, a speaker heading in the
        # middle of verse 2, an embedded printed number (३ति), a merged
        # speaker token, a trailing half-verse fragment and a merged
        # colophon must not inflate the count; an unnumbered full verse
        # filling a printed-number gap in chapter 2 is kept as verse 3.
        text = (
            "॥ श्रीगणेशाय नमः ॥\n"
            "प्रथमोऽध्यायः\n"
            "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः\n"
            "मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय १\n"
            "एतं मे संशयं कृष्ण छेत्तुमर्हस्यशेषतः\n"
            "नारद उवाच\n"
            "त्वदन्यः संशयस्यास्य छेत्ता न ह्युपपद्यते २\n"
            "बहूनि मे व्यतीतानि जन्मानि तव चार्जुन\n"
            "तान्यहं वेद सर्वाणि न त्वं वेत्थ परन्तप ३ति\n"
            "श्रीसत्युवाच\n"
            "अजोऽपि सन्नव्ययात्मा भूतानामीश्वरोऽपि सन्\n"
            "प्रकृतिं स्वामधिष्ठाय सम्भवाम्यात्ममायया ४\n"
            "यदा यदा हि धर्मस्य ग्लानिर्भवति भारत\n"
            "अभ्युत्थानमधर्मस्य तदात्मानं सृजाम्यहम् ५\n"
            "परित्राणाय साधूनां विनाशाय च दुष्कृताम्\n"
            "इतयुपपुराणेवारुणेकालहरणंनाम प्रथमोऽध्यायः\n"
            "द्वितीयोऽध्यायः\n"
            "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन\n"
            "मा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि १\n"
            "योगस्थः कुरु कर्माणि सङ्गं त्यक्त्वा धनञ्जय\n"
            "सिद्ध्यसिद्ध्योः समो भूत्वा समत्वं योग उच्यते २\n"
            "बुद्धियुक्तो जहातीह उभे सुकृतदुष्कृते\n"
            "तस्माद्योगाय युज्यस्व योगः कर्मसु कौशलम्\n"
            "दूरेण ह्यवरं कर्म बुद्धियोगाद्धनञ्जय\n"
            "बुद्धौ शरणमन्विच्छ कृपणाः फलहेतवः ४\n"
            "न हि कश्चित्क्षणमपि जातु तिष्ठत्यकर्मकृत्\n"
            "कार्यते ह्यवशः कर्म सर्वः प्रकृतिजैर्गुणैः ५\n"
            "इति श्रीकठोपनिषदि शान्तिकथनं द्वितीयोऽध्यायः\n")
        chapters, verses = segment_pages([(1, text)])
        self.assertEqual(len(chapters), 2)
        self.assertEqual(
            [sum(1 for v in verses if v.chapter_index == c.index)
             for c in chapters], [5, 5])
        self.assertEqual([v.number for v in verses],
                         ["1", "2", "3", "4", "5", "1", "2", "3", "4", "5"])
        self.assertEqual(chapters[0].invocation_devanagari, "श्रीगणेशाय नमः")
        self.assertEqual(chapters[0].subtitle_devanagari, "कालहरणं")
        self.assertEqual(chapters[1].subtitle_devanagari, "शान्तिकथनं")
        # Verse 2 contains both halves around the speaker heading.
        self.assertIn("एतं मे संशयं", verses[1].devanagari)
        self.assertIn("त्वदन्यः", verses[1].devanagari)
        self.assertEqual(verses[1].speaker_devanagari, "नारद उवाच")
        # Embedded printed digits are removed from verse 3's text.
        self.assertNotIn("३", verses[2].devanagari)
        # Merged speaker token is a speaker, not verse text.
        self.assertEqual(verses[3].speaker_devanagari, "श्रीसत्युवाच")
        self.assertNotIn("श्रीसत्युवाच", verses[3].devanagari)
        # Trailing half-verse fragment merged into verse 5.
        self.assertIn("परित्राणाय", verses[4].devanagari)
        self.assertTrue(all("इतयुपपुराणे" not in v.devanagari
                            for v in verses))

    def test_fuzzy_headings_colophon_and_restart_boundaries(self):
        # OCR heading variants, a heading with subtitle, a missing
        # heading after a colophon, and a missing heading+colophon
        # detected only by numbering restart: 4 chapters, not 1-2.
        text = (
            "प्रथमोऽद्यायः\n"
            "धर्मः कर्म च फलम् १\nभक्तिः ज्ञानं च शान्तिः २\n"
            "सत्यं दया च क्षमा ३\nयोगः मोक्षः च आत्मा ४\n"
            "इति श्रीग्रन्थे शान्तिकथनं प्रथमोऽध्यायः\n"
            # heading missed; colophon above must open chapter 2
            "धर्मः कर्म च फलम् १\nभक्तिः ज्ञानं च शान्तिः २\n"
            "सत्यं दया च क्षमा ३\n"
            "तृतीयो अध्यायः योगकथनम्\n"
            "धर्मः कर्म च फलम् १\nभक्तिः ज्ञानं च शान्तिः २\n"
            "सत्यं दया च क्षमा ३\nयोगः मोक्षः च आत्मा ४\n"
            # heading and colophon missed; restart at १ opens chapter 4
            "धर्मः कर्म च फलम् १\nभक्तिः ज्ञानं च शान्तिः २\n"
            "सत्यं दया च क्षमा ३\n")
        chapters, verses = segment_pages([(1, text)])
        self.assertEqual(
            [sum(1 for v in verses if v.chapter_index == c.index)
             for c in chapters], [4, 3, 4, 3])
        self.assertEqual([v.number for v in verses],
                         ["1", "2", "3", "4", "1", "2", "3",
                          "1", "2", "3", "4", "1", "2", "3"])

    def test_merged_verses_split_at_printed_number_jump(self):
        # Verses 3-5 merged, only printed number ५ survives: the jump
        # must split them instead of merging the rest of the chapter.
        text = (
            "प्रथमोऽध्यायः\n"
            "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः\n"
            "मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय १\n"
            "एतं मे संशयं कृष्ण छेत्तुमर्हस्यशेषतः\n"
            "त्वदन्यः संशयस्यास्य छेत्ता न ह्युपपद्यते २\n"
            "बहूनि मे व्यतीतानि जन्मानि तव चार्जुन\n"
            "तान्यहं वेद सर्वाणि न त्वं वेत्थ परन्तप\n"
            "अजोऽपि सन्नव्ययात्मा भूतानामीश्वरोऽपि सन्\n"
            "प्रकृतिं स्वामधिष्ठाय सम्भवाम्यात्ममायया\n"
            "यदा यदा हि धर्मस्य ग्लानिर्भवति भारत\n"
            "अभ्युत्थानमधर्मस्य तदात्मानं सृजाम्यहम् ५\n"
            "परित्राणाय साधूनां विनाशाय च दुष्कृताम्\n"
            "धर्मसंस्थापनार्थाय सम्भवामि युगे युगे ६\n")
        _chapters, verses = segment_pages([(1, text)])
        self.assertEqual([v.number for v in verses],
                         ["1", "2", "3", "4", "5", "6"])

    def test_twelve_chapters_mixed_heading_quality(self):
        # Generic 12-chapter book: fuzzy headings, subtitle headings,
        # colophon-only and restart-only boundaries, one merged run.
        counts = [4, 3, 5, 4, 6, 3, 4, 5, 3, 4, 5, 4]
        ordinals = ["प्रथम", "द्वितीय", "तृतीय", "चतुर्थ", "पञ्चम", "षष्ठ",
                    "सप्तम", "अष्टम", "नवम", "दशम", "एकादश", "द्वादश"]
        dev = str.maketrans("0123456789", "०१२३४५६७८९")
        lines = []
        for ch, count in enumerate(counts):
            if ch == 5:
                pass  # heading missed; previous colophon opens it
            elif ch == 8:
                pass  # heading+colophon missed; restart opens it
            elif ch % 3 == 0:
                lines.append(f"{ordinals[ch]}ोऽद्यायः")
            elif ch % 3 == 1:
                lines.append(f"{ordinals[ch]}ो अध्यायः कथनम्")
            else:
                lines.append(f"अथ {ordinals[ch]}ः सर्गः")
            for verse in range(1, count + 1):
                if ch == 4 and verse in (3, 4):
                    # merged run: numbers lost until verse 5
                    lines.append("धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः")
                    lines.append("मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय")
                elif ch == 4 and verse == 5:
                    lines.append("धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः")
                    lines.append(
                        "मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय "
                        + str(verse).translate(dev))
                else:
                    lines.append(
                        "धर्मः कर्म च फलं भक्तिः ज्ञानं च शान्तिः "
                        + str(verse).translate(dev))
            if ch not in (7, 11):
                lines.append(
                    f"इति श्रीग्रन्थे कथनं {ordinals[ch]}ोऽध्यायः")
        chapters, verses = segment_pages([(1, "\n".join(lines))])
        self.assertEqual(len(chapters), 12)
        self.assertEqual(
            [sum(1 for v in verses if v.chapter_index == c.index)
             for c in chapters], counts)
        self.assertEqual(len(verses), sum(counts))

    def test_unnumbered_book_behaviour_preserved(self):
        # No printed numbers: short verses are not merged away.
        text = (
            "प्रथमोऽध्यायः\n"
            "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।\n"
            "मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥\n"
            "एतं मे संशयं कृष्ण छेत्तुमर्हस्यशेषतः ।\n"
            "त्वदन्यः संशयस्यास्य छेत्ता न ह्युपपद्यते ॥\n")
        _chapters, verses = segment_pages([(1, text)])
        self.assertEqual(len(verses), 2)

    def test_one_unreadable_line_does_not_swallow_readable_commentary(self):
        text = (
            "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।\n"
            f"{UNREADABLE}\n"
            "मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥ १ ॥\n"
        )
        _, verses = segment_pages([(107, text)])
        readable = [v for v in verses if not v.is_unreadable]
        self.assertEqual(len(readable), 2)
        self.assertEqual(sum(v.is_unreadable for v in verses), 1)

    def test_long_commentary_is_split_for_llm(self):
        text = " ".join(["धर्मः कर्म च फलम् ।"] * 200)
        _, verses = segment_pages([(107, text)])
        self.assertGreater(len(verses), 1)
        self.assertTrue(all(len(v.devanagari) <= 1400 for v in verses))


class CheckpointTests(unittest.TestCase):
    def test_fingerprint_guard_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = CheckpointStore(Path(tmp) / "ckpt", log=lambda m: None)
            fp = fingerprint({"a": 1})
            store.write_guarded_text("page-0001.raw", "धर्म", fp)
            self.assertEqual(store.read_guarded_text("page-0001.raw", fp), "धर्म")
            # Changed source/settings: old checkpoint ignored, not mixed.
            self.assertIsNone(
                store.read_guarded_text("page-0001.raw", fingerprint({"a": 2}))
            )
            store.mark_failed("v000001", "generation", "boom")
            self.assertTrue(store.is_failed("v000001"))
            store.clear_failed("v000001")
            self.assertFalse(store.is_failed("v000001"))

    def test_model_switch_keeps_completed_checkpoints(self):
        # Switching model inside an existing job must not redo completed
        # correction/verse work: with keep_completed_on_model_change the
        # previous model's checkpoints are reused (LLM must not be called
        # at all here); without it, the same checkpoints are ignored.
        from telugu_book import LEGACY_PROMPT_VERSION, pipeline

        text = (
            "अथ प्रथमोऽध्यायः\n"
            "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।\n"
            "मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥ १ ॥\n"
            "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।\n"
            "मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥ २ ॥\n"
            "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।\n"
            "मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥ ३ ॥\n"
        )
        _chapters, verses = segment_pages([(30, text)])
        readable = [v for v in verses if not v.is_unreadable]
        self.assertTrue(readable)
        old_model = "qwen3:32b-q4_K_M"
        new_model = "qwen3:30b-a3b-instruct-2507-q4_K_M"

        class ExplodingLLM:
            total_stats = {"output_tokens": 0, "eval_seconds": 0.0}

            def generate(self, *args, **kwargs):
                raise AssertionError("LLM called for completed checkpoint")

        def run(tmp, keep):
            root = Path(tmp)
            input_pdf = root / "input.pdf"
            input_pdf.write_bytes(b"%PDF-fake")
            output = root / "output"
            store = CheckpointStore(
                output / ".checkpoint-telugu-book", log=lambda m: None)
            store.write_guarded_text(
                "page-0030.corrected", text,
                fingerprint({
                    "raw_sha256": fingerprint(text), "correction": True,
                    "model": old_model, "prompt_version": LEGACY_PROMPT_VERSION,
                }), {"page": 30})
            for verse in readable:
                verse.pratipadartha = [WordMeaning("ధర్మం", "ధర్మం")]
                verse.tatparyam = "ధృతరాష్ట్రుడు అడుగుతున్నాడు."
                verse.summary = ("ధృతరాష్ట్రుడు కురుక్షేత్రంలో ఏమి "
                                 "జరిగిందో తెలుసుకోవాలని అడుగుతున్నాడు.")
                verse.bhavam = "ఏమి జరిగిందో ప్రశ్న."
                verse.status = "done"
                pos = readable.index(verse)
                context_parts = [f"Chapter: {_chapters[0].title_devanagari}"]
                window = []
                for other in readable[max(0, pos - 5):pos + 6]:
                    if other.chapter_index != verse.chapter_index:
                        continue
                    marker = ">>>" if other is verse else "   "
                    speaker = (f" [{other.speaker_devanagari}]"
                               if other.speaker_devanagari else "")
                    window.append(f"{marker} {other.chapter_index}."
                                  f"{other.number}{speaker} {other.devanagari}")
                if window:
                    context_parts.append(
                        "Passage (>>> = this verse):\n" + "\n".join(window))
                verse.generation_fingerprint = fingerprint({
                    "verse": verse.devanagari, "model": old_model,
                    "backend": "ollama", "prompt_version": LEGACY_PROMPT_VERSION,
                    "summary_min_words": None,
                    "quality_review": True, "think": False, "review_model": None,
                    "context": "\n".join(context_parts),
                })
                store.write_json(verse.to_dict(), "verses", f"{verse.id}.json")
            config = Config(
                input_pdf=input_pdf, output_dir=output, pages="30-30",
                llm_model=new_model, images=False,
                introduction="పుస్తక పరిచయం.",
                keep_completed_on_model_change=keep,
                previous_llm_models=(old_model,) if keep else (),
            )
            logs = []
            originals = {name: getattr(pipeline, name) for name in (
                "pdf_page_count", "digital_text", "build_docx",
                "convert_docx_to_pdf", "pdf_outline_pages")}
            pipeline.pdf_page_count = lambda _p: 109
            pipeline.digital_text = lambda _p, _n: text
            pipeline.build_docx = lambda *a, **k: None
            pipeline.convert_docx_to_pdf = lambda *a, **k: None
            pipeline.pdf_outline_pages = lambda _p: {}
            try:
                report = pipeline.run_pipeline(
                    config, llm=ExplodingLLM(),
                    progress_callback=logs.append)
            finally:
                for name, value in originals.items():
                    setattr(pipeline, name, value)
            return report, logs

        with tempfile.TemporaryDirectory() as tmp:
            report, logs = run(tmp, keep=True)
            self.assertEqual(report["failed_verses"], 0)
            self.assertTrue(any(
                "completed with previous model; kept" in line
                for line in logs))
        with tempfile.TemporaryDirectory() as tmp:
            report, _logs = run(tmp, keep=False)
            self.assertGreater(report["failed_verses"], 0)


class ParallelPipelineTests(unittest.TestCase):
    def test_worker_safeguard_caps_moe_and_dense_at_eight(self):
        # Real-book prompts caused Ollama HTTP 500 at 16/64 workers even
        # though synthetic short-prompt benchmarks favoured 64.
        self.assertEqual(Config().workers, 8)
        self.assertEqual(Config().effective_workers, 8)
        self.assertEqual(
            Config(llm_model="qwen3:32b-q4_K_M", workers=64).effective_workers,
            8)
        self.assertEqual(
            Config(
                llm_model="qwen3:30b-a3b-instruct-2507-q4_K_M",
                workers=16).effective_workers,
            8)
        from telugu_book.cli import build_parser
        self.assertEqual(build_parser().parse_args([]).workers, 8)

    def test_verse_generation_runs_concurrently_and_checkpoints(self):
        from telugu_book import pipeline

        class ConcurrentLLM:
            def __init__(self):
                self.lock = threading.Lock()
                self.active = 0
                self.max_active = 0
                self.total_stats = {"output_tokens": 0, "eval_seconds": 0.0}

            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                with self.lock:
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                try:
                    time.sleep(0.03)
                    if json_mode and "bhavam" in prompt:
                        return json.dumps(
                            {"bhavam": DETAILED_BHAVAM, "note": ""},
                            ensure_ascii=False)
                    if json_mode:
                        return json.dumps(
                            {"w": [[index, "ధర్మం", "కర్తవ్యం"]
                                   for index in range(1, 6)]},
                            ensure_ascii=False)
                    if "vivaranam" in prompt or "expanded explanation" in prompt:
                        return ("ఇది సామాన్య పాఠకుడికి సులభంగా అర్థమయ్యే "
                                "వివరణ. ధర్మం గురించి ఇక్కడ వివరంగా "
                                "చెప్పబడింది. మనిషి తన కర్తవ్యాన్ని "
                                "శ్రద్ధగా చేయాలి.")
                    return "ఇక్కడ ధర్మం గురించి స్పష్టంగా చెప్పబడింది."
                finally:
                    with self.lock:
                        self.active -= 1

        words = ["धर्मः", "कर्म", "भक्तिः", "ज्ञानम्", "शान्तिः", "सत्यम्",
                 "दया", "क्षमा", "योगः", "मोक्षः", "आत्मा", "ब्रह्म"]
        text = "\n".join(
            f"{word} धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ॥ {i} ॥"
            for i, word in enumerate(words, 1))
        llm = ConcurrentLLM()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_pdf = root / "input.pdf"
            input_pdf.write_bytes(b"%PDF-fake")
            config = Config(
                input_pdf=input_pdf, output_dir=root / "output",
                pages="1-1", images=False, ocr_correction=False, workers=4,
                introduction="పుస్తక పరిచయం.")
            logs = []
            originals = {name: getattr(pipeline, name) for name in (
                "pdf_page_count", "digital_text", "build_docx",
                "convert_docx_to_pdf", "pdf_outline_pages")}
            pipeline.pdf_page_count = lambda _p: 1
            pipeline.digital_text = lambda _p, _n: text
            pipeline.build_docx = lambda *a, **k: None
            pipeline.convert_docx_to_pdf = lambda *a, **k: None
            pipeline.pdf_outline_pages = lambda _p: {}
            try:
                report = pipeline.run_pipeline(
                    config, llm=llm, progress_callback=logs.append)
            finally:
                for name, value in originals.items():
                    setattr(pipeline, name, value)
        self.assertEqual(report["failed_verses"], 0)
        self.assertGreater(llm.max_active, 1)
        self.assertTrue(any("Parallel verse generation" in line
                            for line in logs))
        self.assertTrue(any("Verse generation aggregate" in line
                            for line in logs))


    def test_correction_llm_unavailable_stops_without_marking_pages_failed(self):
        from telugu_book import pipeline

        class UnavailableLLM:
            def __init__(self):
                self.calls = 0
                self.lock = threading.Lock()
                self.total_stats = {"output_tokens": 0, "eval_seconds": 0.0}

            def generate(self, *args, **kwargs):
                with self.lock:
                    self.calls += 1
                raise LLMUnavailableError("HTTP 500: runner crashed")

        llm = UnavailableLLM()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_pdf = root / "input.pdf"
            input_pdf.write_bytes(b"%PDF-fake")
            config = Config(
                input_pdf=input_pdf, output_dir=root / "output",
                pages="1-4", images=False, ocr_correction=True, workers=2,
                introduction="పుస్తక పరిచయం.")
            originals = {name: getattr(pipeline, name) for name in (
                "pdf_page_count", "digital_text")}
            pipeline.pdf_page_count = lambda _p: 4
            pipeline.digital_text = lambda _p, n: (
                f"धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः पृष्ठम् {n} ।\n" * 8)
            try:
                with self.assertRaises(LLMUnavailableError):
                    pipeline.run_pipeline(config, llm=llm)
            finally:
                for name, value in originals.items():
                    setattr(pipeline, name, value)
            checkpoint = root / "output" / ".checkpoint-telugu-book"
            self.assertLessEqual(llm.calls, 2)
            self.assertFalse((checkpoint / "failures.json").exists())
            # Digital text bypasses LLM correction, so corrected
            # checkpoints are the preserved digital text; the outage
            # then surfaces in generation without marking failures.
            self.assertEqual(
                len(list((checkpoint / "pages").glob("*.corrected.txt"))), 4)

    def test_generation_llm_unavailable_stops_without_marking_verses_failed(self):
        from telugu_book import pipeline

        class UnavailableLLM:
            def __init__(self):
                self.calls = 0
                self.lock = threading.Lock()
                self.total_stats = {"output_tokens": 0, "eval_seconds": 0.0}

            def generate(self, *args, **kwargs):
                with self.lock:
                    self.calls += 1
                raise LLMUnavailableError("HTTP 500: runner crashed")

        words = ["धर्मः", "कर्म", "भक्तिः", "ज्ञानम्", "शान्तिः", "सत्यम्",
                 "दया", "क्षमा", "योगः", "मोक्षः", "आत्मा", "ब्रह्म"]
        text = "\n".join(
            f"{word} धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ॥ {i} ॥"
            for i, word in enumerate(words, 1))
        llm = UnavailableLLM()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_pdf = root / "input.pdf"
            input_pdf.write_bytes(b"%PDF-fake")
            config = Config(
                input_pdf=input_pdf, output_dir=root / "output",
                pages="1-1", images=False, ocr_correction=False, workers=2,
                introduction="పుస్తక పరిచయం.")
            originals = {name: getattr(pipeline, name) for name in (
                "pdf_page_count", "digital_text")}
            pipeline.pdf_page_count = lambda _p: 1
            pipeline.digital_text = lambda _p, _n: text
            try:
                with self.assertRaises(LLMUnavailableError):
                    pipeline.run_pipeline(config, llm=llm)
            finally:
                for name, value in originals.items():
                    setattr(pipeline, name, value)
            checkpoint = root / "output" / ".checkpoint-telugu-book"
            self.assertLessEqual(llm.calls, 2)
            self.assertFalse((checkpoint / "failures.json").exists())
            statuses = [
                json.loads(path.read_text(encoding="utf-8"))["status"]
                for path in (checkpoint / "verses").glob("*.json")]
            self.assertTrue(statuses)
            self.assertNotIn("failed", statuses)


class GenerationTests(unittest.TestCase):
    def test_correction_cannot_replace_page_with_unreadable_markers(self):
        class MarkerLLM:
            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None):
                return "\n".join([UNREADABLE] * 20)

        raw = "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।\n" * 10
        self.assertEqual(correct_ocr_page(MarkerLLM(), raw), raw)
    def test_correction_edits_only_changed_tokens(self):
        class EditLLM:
            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                self.context_tokens = context_tokens
                self.max_tokens = max_tokens
                self.prompt = prompt
                return json.dumps(
                    {"edits": [[2, "सञजय", "सञ्जय"]]},
                    ensure_ascii=False)

        raw = ("धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।\n"
               "मामकाः पाण्डवाश्चैव किमकुर्वत सञजय � ॥ १ ॥")
        llm = EditLLM()
        corrected = correct_ocr_page(llm, raw)
        self.assertIn("सञ्जय", corrected)
        # Unchanged line byte-identical; compact cap, uniform context.
        self.assertEqual(corrected.split("\n")[0], raw.split("\n")[0])
        self.assertEqual(llm.context_tokens, 8192)
        self.assertEqual(llm.max_tokens, 120)
        self.assertIn("Never return a complete line", llm.prompt)

    def test_dense_page_uses_compact_token_edits(self):
        class DenseLLM:
            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                self.json_mode = json_mode
                self.max_tokens = max_tokens
                return json.dumps({"edits": []})

        raw = "धर्मक्षेत्रे कुरुक्षेत्रे ।\n" * 200
        llm = DenseLLM()
        self.assertEqual(correct_ocr_page(llm, raw), raw)
        self.assertTrue(llm.json_mode)
        self.assertEqual(llm.max_tokens, 120)

    def test_invalid_correction_edit_ignored_no_full_page_fallback(self):
        class InvalidLLM:
            def __init__(self):
                self.calls = 0

            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                self.calls += 1
                self.json_mode = json_mode
                return '{"edits": [[99, "धर्मः", "धर्मम्"]]}'

        llm = InvalidLLM()
        self.assertEqual(
            correct_ocr_page(llm, "धर्मक्षेत्रे कुरुक्षेत्रे � ।"),
            "धर्मक्षेत्रे कुरुक्षेत्रे � ।",
        )
        self.assertEqual(llm.calls, 1)  # no full-page rewrite call
        self.assertTrue(llm.json_mode)
    def test_llm_unavailable_is_not_retried_as_malformed_content(self):
        class UnavailableLLM:
            def __init__(self):
                self.calls = 0

            def generate(self, *args, **kwargs):
                self.calls += 1
                raise LLMUnavailableError("HTTP 500: runner crashed")

        raw = "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः � ।\n" * 8
        llm = UnavailableLLM()
        with self.assertRaises(LLMUnavailableError):
            correct_ocr_page(llm, raw)
        self.assertEqual(llm.calls, 1)  # no doomed full-page fallback

        def fresh_verse(**fields):
            return Verse("v000001", 1, 1, "1", "धर्मक्षेत्रे कुरुक्षेत्रे",
                         telugu="ధర్మక్షేత్రే కురుక్షేత్రే", **fields)

        cases = [
            (ensure_pratipadartha, fresh_verse()),
            (ensure_tatparyam, fresh_verse()),
            (ensure_summary, fresh_verse(
                tatparyam="ధర్మం గురించి చెప్పబడింది.")),
            (ensure_bhavam, fresh_verse(
                tatparyam="ధర్మం గురించి చెప్పబడింది.",
                summary="ధర్మం గురించి ఇక్కడ వివరంగా చెప్పబడింది.")),
        ]
        for ensure, verse in cases:
            llm = UnavailableLLM()
            with self.assertRaises(LLMUnavailableError):
                ensure(llm, verse)
            self.assertEqual(llm.calls, 1)

    def test_http_500_body_is_preserved_in_unavailable_error(self):
        llm = LocalLLM(retries=1)
        error = urllib.error.HTTPError(
            "http://127.0.0.1:11434/api/chat", 500,
            "Internal Server Error", {},
            io.BytesIO(b'{"error":"runner crashed: out of memory"}'))
        with patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaises(LLMUnavailableError) as caught:
                llm.generate("system", "prompt")
        self.assertIn("HTTP 500", str(caught.exception))
        self.assertIn("runner crashed: out of memory", str(caught.exception))
    def test_summary_must_be_longer_than_tatparyam(self):
        verse = Verse("v000001", 1, 1, "1", "धर्मक्षेत्रे कुरुक्षेत्रे",
                      telugu="ధర్మక్షేత్రే కురుక్షేత్రే")
        llm = FakeLLM()
        generate_verse(llm, verse)
        self.assertTrue(verse.pratipadartha)
        self.assertGreater(word_count(verse.summary), word_count(verse.tatparyam))
        self.assertEqual(llm.summary_attempts, 2)  # short summary was regenerated

    def test_parse_json_with_fences(self):
        self.assertEqual(parse_json_response('```json\n{"a": 1}\n```'), {"a": 1})

    def test_parse_truncated_pratipadartha_json(self):
        text = ('{"words": [{"word": "ధర్మః", "meaning": "ధర్మం"}, '
                '{"word": "కర్మ", "meaning": "పని"}, {"word": "ఫల')
        data = parse_json_response(text)
        self.assertEqual(len(data["words"]), 2)
    def test_parse_truncated_compact_pratipadartha_json(self):
        text = '{"w": [[1, "ధర్మః", "ధర్మం"], [2, "కర్మ", "పని"], [3, "ఫల'
        data = parse_json_response(text)
        self.assertEqual(
            data["w"], [[1, "ధర్మః", "ధర్మం"], [2, "కర్మ", "పని"]])

    def test_pratipadartha_alternate_json_shapes_and_retry_feedback(self):
        class AlternateShapeLLM:
            def __init__(self):
                self.calls = 0
                self.last_stats = {"output_tokens": 10, "done_reason": "stop"}

            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                self.calls += 1
                if self.calls == 1:
                    return "{}"
                assert "previous reply failed validation" in prompt
                return json.dumps(
                    {"pratipadartha": [
                        {"token": 1, "pada": "ధర్మః", "artha": "ధర్మం"}]},
                    ensure_ascii=False)

        verse = Verse("v000001", 1, 1, "1", "धर्मः")
        ensure_pratipadartha(AlternateShapeLLM(), verse)
        self.assertEqual(verse.pratipadartha[0].meaning, "ధర్మం")

    def test_truncated_pratipadartha_chunk_is_split_not_salvaged(self):
        # A reply cut off at the token cap must not be accepted as a
        # partial word list: the chunk is split and both halves redone,
        # so every source word still gets a meaning.
        class TruncatingLLM:
            def __init__(self):
                self.last_stats = {}

            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                chunk = prompt.split("Verse (Devanagari): ", 1)[1]
                chunk = chunk.split("\n", 1)[0]
                words = chunk.split()
                if len(chunk) > 60:
                    self.last_stats = {"output_tokens": max_tokens,
                                       "done_reason": "length"}
                    return '{"w": [["ధర్మః", "ధర్మం"], ["కర్మ", "ప'
                self.last_stats = {"output_tokens": 10,
                                   "done_reason": "stop"}
                return json.dumps(
                    {"w": [[index, "ధర్మః", "ధర్మం"]
                           for index in range(1, len(words) + 1)]},
                    ensure_ascii=False)

        verse = Verse("v000001", 1, 1, "1", " ".join(["धर्मः"] * 30))
        ensure_pratipadartha(TruncatingLLM(), verse)
        self.assertEqual(len(verse.pratipadartha), 30)

    def test_summary_target_is_substantially_longer(self):
        verse = Verse("v000001", 1, 1, "1", "धर्मः",
                      tatparyam=" ".join(["పదం"] * 100))
        self.assertEqual(summary_target_words(verse, None), 160)

    def test_summary_prompt_aims_above_minimum_without_pad_conflict(self):
        # Regression: "at least N words, but do not pad" repeatedly gave
        # summaries a few words short of tatparyam on Sarat's Mac, and
        # each retry regenerated the whole vivaranam. The prompt must
        # aim a little above the floor and, on retry, say exactly how
        # many more words are needed.
        from telugu_book import prompts

        _system, prompt = prompts.summary("ధర్మః", "తాత్పర్యం.", 78)
        self.assertIn("at least 78 words", prompt)
        self.assertIn("88-98 words", prompt)
        self.assertNotIn("do not pad", prompt)

        previous = " ".join(["పదం"] * 58)
        _system, retry = prompts.summary(
            "ధర్మః", "తాత్పర్యం.", 78, previous_attempt=previous)
        self.assertIn("58 words", retry)
        self.assertIn("add at least 30 more words", retry)

    def test_verse_correction_applies_only_validated_token_edits(self):
        class EditLLM:
            def __init__(self):
                self.calls = 0

            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                self.calls += 1
                if self.calls == 1:
                    return json.dumps({"edits": [
                        ["व्ययाय", "अव्ययाय"],
                        ["शौनकाद्या", "शौनकाद्यै"],  # not in verse: ignored
                        ["नित्याय", "पूरीतरहबदलाहुआशब्द"],  # implausible
                    ]}, ensure_ascii=False)
                return json.dumps({"edits": []})

        # Garbage glyph makes the verse suspicious, so the bounded
        # correction pass runs (clean verses make no call, build .7).
        corrected = correct_verse_text(
            EditLLM(), "नमो व्ययाय नित्याय व्यापिने सर्वमुक्तये �")
        self.assertEqual(
            corrected, "नमो अव्ययाय नित्याय व्यापिने सर्वमुक्तये �")

    def test_pratipadartha_coverage_and_tautology_are_reasked(self):
        class CoverageLLM:
            def __init__(self):
                self.calls = 0
                self.last_stats = {"output_tokens": 10, "done_reason": "stop"}

            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                self.calls += 1
                if self.calls == 1:
                    # Token 2 missing and token 1 meaning is tautological.
                    return json.dumps(
                        {"w": [[1, "నామ", "నామ"]]},
                        ensure_ascii=False)
                assert "failed validation" in prompt
                return json.dumps({"w": [
                    [1, "నామ", "పేరు"],
                    [2, "రూపం", "ఆకారం"],
                ]}, ensure_ascii=False)

        verse = Verse("v000001", 1, 1, "1", "नाम रूपं")
        llm = CoverageLLM()
        ensure_pratipadartha(llm, verse)
        self.assertEqual(llm.calls, 2)
        self.assertEqual(
            [word.meaning for word in verse.pratipadartha], ["పేరు", "ఆకారం"])

    def test_pratipadartha_long_compound_must_be_split(self):
        class CompoundLLM:
            def __init__(self):
                self.calls = 0
                self.last_stats = {"output_tokens": 10, "done_reason": "stop"}

            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                self.calls += 1
                if self.calls == 1:
                    return json.dumps({"w": [[
                        1, "పంచాక్షరజపాసక్తాః", "జపం చేసేవారు"]]},
                        ensure_ascii=False)
                return json.dumps({"w": [
                    [1, "పంచాక్షర", "ఐదు అక్షరాల మంత్రం"],
                    [1, "జపాసక్తాః", "జపంలో నిమగ్నులైనవారు"],
                ]}, ensure_ascii=False)

        verse = Verse("v000001", 1, 1, "1", "पञ्चाक्षरजपासक्ताः")
        llm = CompoundLLM()
        ensure_pratipadartha(llm, verse)
        self.assertEqual(llm.calls, 2)
        self.assertEqual(len(verse.pratipadartha), 2)

    def test_pratipadartha_best_effort_fallback_after_retries(self):
        class UnsplitLLM:
            def __init__(self):
                self.calls = 0
                self.last_stats = {"output_tokens": 10, "done_reason": "stop"}

            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                self.calls += 1
                return json.dumps({"w": [[
                    1, "పంచాక్షరజపాసక్తాః", "జపం చేసేవారు"]]},
                    ensure_ascii=False)

        verse = Verse("v000001", 1, 1, "1", "पञ्चाक्षरजपासक्ताः")
        llm = UnsplitLLM()
        ensure_pratipadartha(llm, verse)
        self.assertEqual(llm.calls, 3)
        self.assertEqual(len(verse.pratipadartha), 1)

    def test_pratipadartha_per_token_fallback(self):
        class TokenLLM:
            def __init__(self):
                self.last_stats = {"output_tokens": 10, "done_reason": "stop"}

            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                if "2. कर्म" in prompt:
                    return "{}"
                return json.dumps(
                    {"w": [[1, "ధర్మం", "కర్తవ్యం"]]}, ensure_ascii=False)

        verse = Verse("v000001", 1, 1, "1", "धर्मः कर्म")
        ensure_pratipadartha(TokenLLM(), verse)
        self.assertEqual(len(verse.pratipadartha), 2)

    def test_tatparyam_word_list_is_reasked(self):
        class TatparyamLLM:
            def __init__(self):
                self.calls = 0

            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                self.calls += 1
                if self.calls == 1:
                    return "నామం అంటే పేరు, రూపం అంటే ఆకారం."
                assert "failed validation" in prompt
                return "పేరు మరియు ఆకారం కల్పితమైనవి."

        verse = Verse("v000001", 1, 1, "1", "नाम रूपं")
        llm = TatparyamLLM()
        ensure_tatparyam(llm, verse)
        self.assertEqual(llm.calls, 2)
        self.assertIn("కల్పితమైనవి", verse.tatparyam)

    def test_tatparyam_transliterated_verse_copy_is_reasked(self):
        class CopyLLM:
            def __init__(self):
                self.calls = 0

            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                self.calls += 1
                if self.calls == 1:
                    return ("నమో అవ్యయాయ నిత్యాయ వ్యాపినే సర్వముక్తయే "
                            "అనాధారాయ సర్వేషామాధారాయ శివాయ చ.")
                return "మార్పులేని శివునికి నమస్కారం."

        verse = Verse(
            "v000001", 1, 1, "1", "नमोऽव्ययाय",
            telugu=("నమో అవ్యయాయ నిత్యాయ వ్యాపినే సర్వముక్తయే "
                    "అనాధారాయ సర్వేషామాధారాయ శివాయ చ"))
        llm = CopyLLM()
        ensure_tatparyam(llm, verse)
        self.assertEqual(llm.calls, 2)

    def test_vivaranam_copy_and_short_bhavam_are_reasked(self):
        class SummaryLLM:
            def __init__(self):
                self.calls = 0

            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                self.calls += 1
                if self.calls == 1:
                    return ("ఋషులు సరస్వతీ తీరంలో యజ్ఞం పూర్తి చేసి "
                            "వరుణుని ప్రసన్నం చేసుకున్నారు.")
                return ("యజ్ఞం ముగిసిన తరువాత ఋషులు నది ఒడ్డున కూర్చుని "
                        "వరుణదేవుని అనుగ్రహం కోసం ప్రార్థించారు. "
                        "ఇది వారి భక్తిని చూపుతుంది.")

        verse = Verse(
            "v000001", 1, 1, "1", "धर्मः", telugu="ధర్మః",
            tatparyam=("ఋషులు సరస్వతీ తీరంలో యజ్ఞం పూర్తి చేసి "
                       "వరుణుని ప్రసన్నం చేసుకున్నారు."))
        llm = SummaryLLM()
        ensure_summary(llm, verse)
        self.assertEqual(llm.calls, 2)

        class BhavamLLM:
            def __init__(self):
                self.calls = 0

            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                self.calls += 1
                bhavam = ("ఋషుల భక్తి ప్రార్థన."
                          if self.calls == 1 else DETAILED_BHAVAM)
                return json.dumps(
                    {"bhavam": bhavam, "note": ""}, ensure_ascii=False)

        bhavam_llm = BhavamLLM()
        ensure_bhavam(bhavam_llm, verse)
        self.assertEqual(bhavam_llm.calls, 2)
        self.assertEqual(verse.bhavam, DETAILED_BHAVAM)

    def test_quality_review_revises_and_invalid_review_keeps_draft(self):
        class ReviewLLM:
            def __init__(self, valid=True):
                self.valid = valid

            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                if not self.valid:
                    return "{}"
                return json.dumps({
                    "pratipadartha": "ధర్మం = కర్తవ్యం; కర్మ = పని",
                    "tatparyam": "కర్తవ్యాన్ని శ్రద్ధగా చేయాలి.",
                    "vivaranam": ("కర్తవ్యాన్ని శ్రద్ధగా చేయడం వల్ల మనిషి "
                                  "తన బాధ్యతను నెరవేర్చినవాడు అవుతాడు."),
                    "bhavam": DETAILED_BHAVAM,
                }, ensure_ascii=False)

        verse = Verse(
            "v000001", 1, 1, "1", "धर्मः कर्म",
            pratipadartha=[WordMeaning("ధర్మం", "ధర్మం"),
                           WordMeaning("కర్మ", "పని")],
            tatparyam="ధర్మం గురించి చెప్పబడింది.",
            summary="ధర్మం గురించి ఇక్కడ వివరంగా చెప్పబడింది.",
            bhavam=DETAILED_BHAVAM)
        review_verse_fields(ReviewLLM(), verse)
        self.assertEqual(verse.pratipadartha[0].meaning, "కర్తవ్యం")
        review_verse_fields(ReviewLLM(valid=False), verse)
        self.assertEqual(verse.pratipadartha[0].meaning, "కర్తవ్యం")

    def test_introduction_prompt_states_partial_scope(self):
        from telugu_book import prompts

        _system, prompt = prompts.book_introduction(
            "వారుణోపపురాణం", "1. ప్రథమోఽధ్యాయః: 12 verses",
            "opening", "closing", scope="selected portion/sample only")
        self.assertIn("selected portion/sample only", prompt)
        self.assertIn("never present", prompt)

    def test_ollama_payload_uses_uniform_context_and_records_stats(self):
        llm = LocalLLM()
        captured = {}

        def fake_request(method, path, payload=None):
            captured.update(payload or {})
            return {
                "message": {"content": "ధర్మం"},
                "prompt_eval_count": 10,
                "eval_count": 20,
                "eval_duration": 2_000_000_000,
                "done_reason": "stop",
            }

        llm._request = fake_request
        self.assertEqual(
            llm.generate("system", "prompt", context_tokens=8192), "ధర్మం")
        self.assertEqual(captured["options"]["num_ctx"], 8192)
        self.assertEqual(captured["options"]["num_batch"], 512)
        self.assertEqual(captured["keep_alive"], "30m")
        self.assertEqual(llm.total_stats["output_tokens"], 20)
        self.assertEqual(llm.last_stats["eval_seconds"], 2.0)
        self.assertEqual(llm.last_stats["done_reason"], "stop")

    def test_health_requires_exact_model_tag(self):
        # qwen3:32b installed must not count as the MoE model being
        # available; otherwise an unpulled MoE passes the setup check
        # and the run fails verse by verse instead of up front.
        llm = LocalLLM(model="qwen3:30b-a3b-instruct-2507-q4_K_M")
        llm.list_models = lambda: ["qwen3:32b-q4_K_M"]
        ok, detail = llm.health()
        self.assertFalse(ok)
        self.assertIn(
            "ollama pull qwen3:30b-a3b-instruct-2507-q4_K_M", detail)
        llm.list_models = lambda: [
            "qwen3:32b-q4_K_M", "qwen3:30b-a3b-instruct-2507-q4_K_M"]
        self.assertTrue(llm.health()[0])
        # An untagged pull is reported by Ollama as "<name>:latest".
        llm = LocalLLM(model="qwen3")
        llm.list_models = lambda: ["qwen3:latest"]
        self.assertTrue(llm.health()[0])


class PreprocessTests(unittest.TestCase):
    def test_dark_background_scan_is_inverted(self):
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (800, 600), "black")
        ImageDraw.Draw(image).rectangle((100, 100, 700, 160), fill="white")
        parts = preprocess(image, "never", False)
        self.assertEqual(len(parts), 1)
        self.assertGreater(
            parts[0].convert("L").getpixel(
                (parts[0].width // 2, parts[0].height // 2)), 200)

    def test_gray_paper_is_not_inverted(self):
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (800, 600), (113, 113, 113))
        ImageDraw.Draw(image).rectangle((100, 100, 700, 160), fill="black")
        parts = preprocess(image, "never", False)
        self.assertLess(parts[0].convert("L").getpixel((400, 130)), 50)

    def test_bright_page_cropped_from_black_background(self):
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (2000, 1400), "black")
        draw = ImageDraw.Draw(image)
        draw.rectangle((700, 400, 1300, 1000), fill="white")
        draw.rectangle((760, 500, 1240, 540), fill="black")
        parts = preprocess(image, "never", False)
        self.assertLess(parts[0].width, 800)
        self.assertLess(parts[0].height, 800)
        self.assertGreater(parts[0].convert("L").getpixel((20, 20)), 200)


class PageRangeTests(unittest.TestCase):
    def test_ranges(self):
        self.assertEqual(parse_page_range("1-2", 10), [1, 2])
        self.assertEqual(parse_page_range("1-3,9", 10), [1, 2, 3, 9])
        with self.assertRaises(ValueError):
            parse_page_range("1-99", 10)

    def test_normalize_digital_text_repairs_matra_damage(self):
        self.assertEqual(
            normalize_digital_text(
                "सरस्वतीीतीीरे नद्यांां प्रीणयित्वाा प्रथमोऽधयायः"),
            "सरस्वतीतीरे नद्यां प्रीणयित्वा प्रथमोऽध्यायः")

    def test_normalize_never_invents_missing_consonant(self):
        # Halant+aa lost its consonant in extraction. Guessing ya is
        # right for शौनकाद्या but corrupts स्नात्वा -> स्यात्वा and
        # रुद्राक्षा -> रुद्याक्या, so leave it and flag it instead.
        for damaged in ("शौनकाद्ा", "स्ात्वा", "रुद्ाक्ा"):
            self.assertEqual(normalize_digital_text(damaged), damaged)
            self.assertTrue(extraction_damage(damaged))

    def test_extraction_damage_flags_impossible_sequences(self):
        self.assertEqual(
            extraction_damage("पुरा सरस्वतीतीरे शौनकाद्या महर्षयः"), {})
        self.assertEqual(
            extraction_damage("स्नात्वा नद्यां रुद्राक्षा गुह्यं"), {})
        damage = extraction_damage("शौनकाद्ा गुह्ं नद्यांां लक्ष्मीीश्च")
        self.assertEqual(damage["halant_before_matra"], 1)
        self.assertEqual(damage["halant_before_anusvara"], 1)
        self.assertEqual(damage["duplicated_matra_anusvara"], 1)
        self.assertEqual(damage["duplicated_matra"], 1)

    def test_force_ocr_cli_flag(self):
        from telugu_book.cli import build_parser, config_from_args
        args = build_parser().parse_args(["book.pdf", "--force-ocr"])
        self.assertTrue(config_from_args(args).force_ocr)
        args = build_parser().parse_args(["book.pdf"])
        self.assertFalse(config_from_args(args).force_ocr)

    def test_force_ocr_ignores_digital_text_layer(self):
        from telugu_book import pipeline
        ocr_text = "पुरा सरस्वतीतीरे शौनकाद्या महर्षयः ।\n" * 4
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_pdf = root / "input.pdf"
            input_pdf.write_bytes(b"%PDF-fake")
            config = Config(
                input_pdf=input_pdf, output_dir=root / "output",
                pages="1-1", images=False, ocr_only=True, force_ocr=True)
            originals = {name: getattr(pipeline, name) for name in (
                "pdf_page_count", "digital_text", "render_page",
                "preprocess", "ocr_image")}

            def exploding_digital(_p, _n):
                raise AssertionError("digital text must not be read")

            from PIL import Image
            pipeline.pdf_page_count = lambda _p: 1
            pipeline.digital_text = exploding_digital
            pipeline.render_page = lambda _p, _n, _dpi: Image.new(
                "RGB", (100, 100), "white")
            pipeline.preprocess = lambda image, *_a: [image]
            pipeline.ocr_image = lambda _part, _langs: ocr_text
            try:
                report = pipeline.run_pipeline(config)
            finally:
                for name, value in originals.items():
                    setattr(pipeline, name, value)
            self.assertTrue(report["ocr_only"])
            raw = Path(report["raw_ocr"]).read_text(encoding="utf-8")
            self.assertIn("सरस्वतीतीरे", raw)


class DocxTests(unittest.TestCase):
    def test_docx_has_toc_field_bookmark_hyperlink_and_order(self):
        chapters = [Chapter(1, "प्रथमोऽध्यायः", "ప్రథమోఽధ్యాయః", 1)]
        verse = Verse(
            "v000001", 1, 1, "1", "धर्मक्षेत्रे कुरुक्षेत्रे",
            telugu="ధర్మక్షేత్రే కురుక్షేత్రే",
            pratipadartha=[WordMeaning("ధర్మక్షేత్రే", "ధర్మక్షేత్రంలో")],
            tatparyam="ఇది తాత్పర్యం.",
            summary="ఇది తాత్పర్యం కంటే పొడవైన సులభమైన వివరణ.",
            bhavam="ఇది భావం.",
            status="done",
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "book.docx"
            build_docx(chapters, [verse], out, "Sample",
                       toc_page_numbers={"chap_1": 3})
            with zipfile.ZipFile(out) as zf:
                xml = zf.read("word/document.xml").decode("utf-8")
            self.assertIn('w:w="11906"', xml)       # A4 width
            self.assertIn('w:h="16838"', xml)       # A4 height
            self.assertIn("0B3556", xml)            # navy Muse-style cover
            self.assertIn("ధర్మక్షేత్రే = ధర్మక్షేత్రంలో", xml)  # inline pratipadartha
            self.assertIn("TOC", xml)               # real TOC field
            self.assertIn("bookmarkStart", xml)     # chapter bookmark
            self.assertIn('w:anchor="chap_1"', xml)  # clickable TOC entry
            verse_at = xml.index("ధర్మక్షేత్రే కురుక్షేత్రే")
            order = [verse_at] + [
                xml.index(x, verse_at)
                for x in ("ప్రతిపదార్థం", "తాత్పర్యం", "వివరణ", "భావం")
            ]
            self.assertEqual(order, sorted(order))  # required per-verse order

    def test_docx_omits_chapter_with_no_retained_verses(self):
        # Page range / --max-verses can capture the next chapter heading
        # while retaining none of its verses; it must not become a TOC
        # entry or a blank chapter page.
        chapters = [
            Chapter(1, "प्रथमोऽध्यायः", "ప్రథమోఽధ్యాయః", 1),
            Chapter(2, "द्वितीयोऽध्यायः", "ద్వితీయోఽధ్యాయః", 4),
        ]
        verse = Verse(
            "v000001", 1, 1, "1", "धर्मक्षेत्रे कुरुक्षेत्रे",
            telugu="ధర్మక్షేత్రే కురుక్షేత్రే",
            tatparyam="ఇది తాత్పర్యం.",
            summary="ఇది తాత్పర్యం కంటే పొడవైన సులభమైన వివరణ.",
            bhavam="ఇది భావం.",
            status="done",
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "book.docx"
            build_docx(chapters, [verse], out, "Sample")
            with zipfile.ZipFile(out) as zf:
                xml = zf.read("word/document.xml").decode("utf-8")
            self.assertIn('w:anchor="chap_1"', xml)
            self.assertNotIn('w:anchor="chap_2"', xml)
            self.assertNotIn("రెండో అధ్యాయం", xml)


class ImageBackendTests(unittest.TestCase):
    def test_default_is_muse_style_scene_images(self):
        config = Config()
        self.assertEqual(config.image_frequency, "scene")
        self.assertEqual(config.image_every, 12)
        self.assertIn("miniature", config.image_style)
        self.assertTrue(should_generate(4, False, "scene", 12))
        self.assertFalse(should_generate(5, False, "scene", 12))
        self.assertTrue(should_generate(16, False, "scene", 12))

    def test_default_sdxl_downloads_fp16_variant_only_in_float16(self):
        gen = LocalImageGenerator("stabilityai/stable-diffusion-xl-base-1.0")
        self.assertEqual(gen._load_kwargs(True),
                         {"variant": "fp16", "use_safetensors": True})
        self.assertEqual(gen._load_kwargs(False), {})
        custom = LocalImageGenerator("example/custom-xl-model")
        self.assertEqual(custom._load_kwargs(True), {})

    def test_load_failure_is_cached_not_retried_per_verse(self):
        gen = LocalImageGenerator("stabilityai/stable-diffusion-xl-base-1.0")
        gen._load_error = ImageBackendError("could not load")
        with self.assertRaises(ImageBackendError):
            gen.generate("a scene", Path("unused.png"))


class ParserGroundingTests(unittest.TestCase):
    def test_hints_are_advisory_in_prompts(self):
        from telugu_book import prompts
        _, prompt = prompts.pratipadartha(
            "पञ्चाक्षरजपासक्ताः", parser_hints="x -> y + z")
        self.assertIn("advisory; reject a wrong split", prompt)
        self.assertIn("x -> y + z", prompt)


class GlossaryGroundingTests(unittest.TestCase):
    def test_glossary_hints_match_function_words_only(self):
        from telugu_book.glossary import glossary_hints
        hints = glossary_hints("अहम् एव न जानाति तत्पदम् च")
        self.assertIn("अहम् ≈ నేను", hints)
        self.assertIn("न ≈ కాదు/లేదు", hints)
        self.assertIn("च ≈ మరియు", hints)
        # No stem-prefix false hint inside a compound.
        self.assertNotIn("तत्पदम्", hints)
        self.assertEqual(glossary_hints("पञ्चाक्षरजपासक्ताः"), "")

    def test_glossary_hints_are_advisory_in_prompts(self):
        from telugu_book import prompts
        for _system, prompt in (
                prompts.pratipadartha(
                    "अहम् एव", glossary_hints="अहम् ≈ నేను"),
                prompts.tatparyam(
                    "अहम् एव", "", "", glossary_hints="अहम् ≈ నేను"),
                prompts.review_fields(
                    "अहम् एव", "", "", "", "",
                    glossary_hints="अहम् ≈ నేను")):
            self.assertIn("Bundled glossary hints", prompt)
            self.assertIn("अहम् ≈ నేను", prompt)


class QualityFlagTests(unittest.TestCase):
    def test_flags_placeholder_tautology_and_source_damage(self):
        from telugu_book.quality import needs_rerun, quality_flags
        verse = Verse(
            id="v1", global_index=1, chapter_index=1, number="1",
            devanagari="शौनकाद्ा धर्मः", telugu="శౌనకాదా ధర్మః",
            pratipadartha=[WordMeaning("ధర్మః", "ధర్మః"),
                           WordMeaning("క్షేత్రే", "[అర్థం తయారుకాలేదు — సరిచూడండి]")],
            tatparyam="ధర్మం గురించి ఇక్కడ స్పష్టంగా చెప్పబడింది.",
            summary=("ధర్మం గురించి ఇక్కడ వివరంగా చెప్పబడింది. మనిషి తన "
                     "కర్తవ్యాన్ని శ్రద్ధగా చేయాలని ఈ శ్లోకం బోధిస్తుంది."),
            bhavam="ధర్మం గురించిన భావం.", status="done")
        flags = quality_flags(verse)
        self.assertIn("source extraction damage", flags)
        self.assertIn("pratipadartha tautology", flags)
        self.assertIn("placeholder meaning", flags)
        self.assertTrue(needs_rerun(flags))
        self.assertFalse(needs_rerun(["source extraction damage"]))

    def test_selective_rerun_only_flagged_and_keeps_better(self):
        from telugu_book import pipeline

        class TwoTierLLM:
            def __init__(self, improve=True):
                self.improve = improve
                self.lock = threading.Lock()
                self.dharma_tatparyam_calls = 0
                self.total_stats = {"output_tokens": 0, "eval_seconds": 0.0}

            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                if json_mode and "bhavam" in prompt:
                    return json.dumps(
                        {"bhavam": DETAILED_BHAVAM, "note": ""},
                        ensure_ascii=False)
                if json_mode:
                    return json.dumps({"w": [
                        [i, "ధర్మం", "కర్తవ్యం"] for i in range(1, 6)
                    ]}, ensure_ascii=False)
                if "vivaranam" in prompt or "expanded explanation" in prompt:
                    return ("ఇది సామాన్య పాఠకుడికి సులభంగా అర్థమయ్యే వివరణ. "
                            "ధర్మం గురించి ఇక్కడ వివరంగా చెప్పబడింది. మనిషి "
                            "తన కర్తవ్యాన్ని శ్రద్ధగా చేయాలి.")
                if "Verse (Devanagari): धर्मः" in prompt:
                    with self.lock:
                        self.dharma_tatparyam_calls += 1
                        calls = self.dharma_tatparyam_calls
                    if not self.improve or calls <= 3:
                        return ("ధర్మం అంటే కర్తవ్యం, క్షేత్రం అంటే స్థలం "
                                "అని చెప్పబడింది.")
                return "ఇక్కడ ధర్మం గురించి స్పష్టంగా చెప్పబడింది."

        text = "\n".join(
            [f"{word} धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ॥ {i} ॥"
             for i, word in enumerate(
                 ["धर्मः", "कर्म", "भक्तिः", "ज्ञानम्", "शान्तिः", "सत्यम्"],
                 1)]) + "\n"

        def run(tmp, llm):
            root = Path(tmp)
            input_pdf = root / "input.pdf"
            input_pdf.write_bytes(b"%PDF-fake")
            config = Config(
                input_pdf=input_pdf, output_dir=root / "output",
                pages="1-1", images=False, ocr_correction=False,
                llm_model="fast-model", quality_model="dense-model",
                quality_review=False, workers=2,
                introduction="పుస్తక పరిచయం.")
            logs = []
            originals = {name: getattr(pipeline, name) for name in (
                "pdf_page_count", "digital_text", "build_docx",
                "convert_docx_to_pdf", "pdf_outline_pages")}
            pipeline.pdf_page_count = lambda _p: 1
            pipeline.digital_text = lambda _p, _n: text
            pipeline.build_docx = lambda *a, **k: None
            pipeline.convert_docx_to_pdf = lambda *a, **k: None
            pipeline.pdf_outline_pages = lambda _p: {}
            try:
                report = pipeline.run_pipeline(
                    config, llm=llm, progress_callback=logs.append)
            finally:
                for name, value in originals.items():
                    setattr(pipeline, name, value)
            return report, logs

        with tempfile.TemporaryDirectory() as tmp:
            report, logs = run(tmp, TwoTierLLM(improve=True))
            self.assertEqual(report["quality_rerun_improved_verses"], 1)
            self.assertEqual(report["quality_flagged_verses"], 0)
            self.assertTrue(any(
                "Selective re-run: 1 flagged verse(s)" in line
                for line in logs))
        with tempfile.TemporaryDirectory() as tmp:
            report, logs = run(tmp, TwoTierLLM(improve=False))
            self.assertEqual(report["quality_rerun_improved_verses"], 0)
            self.assertEqual(report["quality_flagged_verses"], 1)
            # Resume must not re-run the same flagged verse again.
            report, logs = run(tmp, TwoTierLLM(improve=False))
            self.assertFalse(any(
                "Selective re-run:" in line for line in logs))



class SingleCallGenerationTests(unittest.TestCase):
    """Prompt 17 speed path: one call/verse, flagged-only review."""

    def _verse(self, **fields):
        return Verse("v000001", 1, 1, "1", "धर्मक्षेत्रे कुरुक्षेत्रे",
                     telugu="ధర్మక్షేత్రే కురుక్షేత్రే", **fields)

    def _single_reply(self):
        return json.dumps({
            "w": [[1, "ధర్మక్షేత్రే", "పవిత్ర భూమిలో"],
                  [2, "కురుక్షేత్రే", "యుద్ధ భూమిలో"]],
            "tatparyam": "రాజు అక్కడ ఏమి జరిగిందో తెలుసుకోవాలని అడిగాడు.",
            "vivaranam": ("రాజు తన వారి గురించి ఆందోళనతో ఉన్నాడు. "
                          "యుద్ధం మొదలైన తరువాత ఏమి జరిగిందో "
                          "వివరంగా చెప్పమని అతడు కోరుతున్నాడు. "
                          "ఈ ప్రశ్నతో సంవాదం ప్రారంభమవుతుంది."),
            "bhavam": DETAILED_BHAVAM,
            "note": "",
        }, ensure_ascii=False)

    def test_single_call_one_llm_call_no_review_when_clean(self):
        class SingleLLM:
            def __init__(self):
                self.calls = 0
                self.last_stats = {}
            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                self.calls += 1
                assert "all fields for this verse" in prompt
                return self_reply

        self_reply = self._single_reply()
        llm = SingleLLM()
        verse = self._verse()
        logs = []
        generate_verse(llm, verse, progress=logs.append)
        self.assertEqual(llm.calls, 1)  # was 5 calls/verse incl. review
        self.assertEqual(len(verse.pratipadartha), 2)
        self.assertTrue(verse.tatparyam and verse.summary and verse.bhavam)
        self.assertGreater(word_count(verse.summary),
                           word_count(verse.tatparyam))
        self.assertTrue(any("review skipped" in line for line in logs))

    def test_single_call_invalid_twice_falls_back_to_per_field(self):
        class FallbackLLM(FakeLLM):
            def __init__(self):
                super().__init__()
                self.single_attempts = 0
            def generate(self, system, prompt, **kwargs):
                if "all fields for this verse" in prompt:
                    self.single_attempts += 1
                    return "{}"
                return super().generate(system, prompt, **kwargs)

        llm = FallbackLLM()
        verse = self._verse()
        generate_verse(llm, verse)
        self.assertEqual(llm.single_attempts, 2)  # initial + one retry
        self.assertTrue(verse.pratipadartha and verse.tatparyam
                        and verse.summary and verse.bhavam)
        self.assertEqual(verse.status, "done")

    def test_review_flagged_only_and_full(self):
        class ReviewLLM:
            def __init__(self):
                self.calls = 0
            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                self.calls += 1
                return json.dumps({
                    "pratipadartha": "ధర్మం = కర్తవ్యం; కర్మ = పని",
                    "tatparyam": "కర్తవ్యాన్ని శ్రద్ధగా చేయాలి అని చెప్పబడింది.",
                    "vivaranam": ("కర్తవ్యాన్ని శ్రద్ధగా చేయడం వల్ల మనిషి "
                                  "తన బాధ్యతను నెరవేర్చినవాడు అవుతాడు. "
                                  "అదే ఈ శ్లోకం యొక్క సారాంశం."),
                    "bhavam": DETAILED_BHAVAM,
                }, ensure_ascii=False)

        clean = dict(
            pratipadartha=[WordMeaning("ధర్మం", "కర్తవ్యం"),
                           WordMeaning("కర్మ", "పని")],
            tatparyam="కర్తవ్యాన్ని శ్రద్ధగా చేయాలి అని చెప్పబడింది.",
            summary=("కర్తవ్యాన్ని శ్రద్ధగా చేయడం వల్ల మనిషి తన "
                     "బాధ్యతను నెరవేర్చినవాడు అవుతాడు. అదే సారాంశం."),
            bhavam=DETAILED_BHAVAM)
        llm = ReviewLLM()
        generate_verse(llm, self._verse(**clean), review_mode="flagged")
        self.assertEqual(llm.calls, 0)  # clean verse: no review call
        generate_verse(llm, self._verse(**clean), review_mode="full")
        self.assertEqual(llm.calls, 1)
        generate_verse(llm, self._verse(**clean), review_mode="none")
        self.assertEqual(llm.calls, 1)
        flagged = dict(clean)
        flagged["pratipadartha"] = [WordMeaning("ధర్మం", "ధర్మం"),
                                    WordMeaning("కర్మ", "పని")]
        verse = self._verse(**flagged)
        generate_verse(llm, verse, review_mode="flagged")
        self.assertEqual(llm.calls, 2)  # tautology flag triggered review
        self.assertEqual(verse.pratipadartha[0].meaning, "కర్తవ్యం")

    def test_prose_flagged_review_skips_clean_paragraph(self):
        from telugu_book.generation import translate_paragraph

        class ProseLLM:
            def __init__(self):
                self.calls = 0
            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None,
                         context_tokens=None):
                self.calls += 1
                return "ఇది ఒక తెలుగు అనువాద వాక్యం."

        verse = Verse("v000001", 1, 1, "1", "This is a sentence.",
                      source_text="This is a sentence.",
                      source_language="english", kind="paragraph")
        llm = ProseLLM()
        translate_paragraph(llm, verse, review_mode="flagged")
        self.assertEqual(llm.calls, 1)  # translation only, no review
        self.assertTrue(verse.translation)
        verse2 = Verse("v000002", 1, 1, "2", "Another sentence here.",
                       source_text="Another sentence here.",
                       source_language="english", kind="paragraph")
        translate_paragraph(llm, verse2, review_mode="full")
        self.assertEqual(llm.calls, 3)  # translation + full review

    def test_defaults_and_legacy_fingerprint(self):
        from telugu_book import LEGACY_PROMPT_VERSION, pipeline
        from telugu_book.cli import build_parser

        config = Config()
        self.assertEqual(config.generation_mode, "single")
        self.assertEqual(config.review_mode, "flagged")
        args = build_parser().parse_args([])
        self.assertEqual(args.generation_mode, "single")
        self.assertEqual(args.review_mode, "flagged")
        verse = self._verse()
        legacy = pipeline._generation_fingerprint(
            config, verse, "model-x", "ctx", legacy=True)
        expected = fingerprint({
            "verse": verse.devanagari, "model": "model-x",
            "backend": "ollama", "prompt_version": LEGACY_PROMPT_VERSION,
            "summary_min_words": None, "quality_review": True,
            "think": False, "review_model": None, "context": "ctx"})
        self.assertEqual(legacy, expected)
        self.assertNotEqual(
            legacy,
            pipeline._generation_fingerprint(config, verse, "model-x", "ctx"))

    def test_compact_context_drops_duplicate_verse(self):
        from telugu_book.generation import _compact_context

        context = ("Chapter: प्रथमोऽध्यायः\nPassage (>>> = this verse):\n"
                   "    1.1 धर्मः कर्म च फलम्\n"
                   ">>> 1.2 [ऋषयः] धर्मक्षेत्रे कुरुक्षेत्रे\n"
                   "    1.3 " + "धर्मः " * 40)
        compact = _compact_context(context)
        self.assertIn("(this verse)", compact)
        self.assertNotIn("धर्मक्षेत्रे कुरुक्षेत्रे", compact)
        self.assertLess(len(compact), len(context))


if __name__ == "__main__":
    unittest.main()
