#!/usr/bin/env python3
"""Build a 2-verse sample DOCX+PDF (no LLM, no OCR) to visually check
Telugu shaping, per-verse layout and clickable TOC before any real run.

Usage: PYTHONPATH=src python3 scripts/make_sample_book.py [output-dir]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.docx_book import build_docx, convert_docx_to_pdf
from telugu_book.models import Chapter, Verse, WordMeaning
from telugu_book.transliteration import devanagari_to_telugu, word_count

VERSE_1 = "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।\nमामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥ १ ॥"
VERSE_2 = "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन ।\nमा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि ॥ ४७ ॥"


def make_verse(idx, number, devanagari, words, tatparyam, summary, bhavam):
    assert word_count(summary) > word_count(tatparyam), "summary must be longer"
    return Verse(
        id=f"v{idx:06d}", global_index=idx, chapter_index=1, number=number,
        devanagari=devanagari, telugu=devanagari_to_telugu(devanagari),
        pratipadartha=[WordMeaning(w, m) for w, m in words],
        tatparyam=tatparyam, summary=summary, bhavam=bhavam, status="done",
    )


def main() -> int:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("output-sample")
    chapters = [Chapter(1, "प्रथमोऽध्यायः", devanagari_to_telugu("प्रथमोऽध्यायः"), 1, invocation_devanagari="श्री गणेशाय नमः", invocation_telugu="శ్రీ గణేశాయ నమః", colophon_devanagari="इति प्रथमोऽध्यायः", colophon_telugu="ఇతి ప్రథమోఽధ్యాయః")]
    verses = [
        make_verse(
            1, "1", VERSE_1,
            [("ధర్మక్షేత్రే", "ధర్మక్షేత్రంలో"), ("కురుక్షేత్రే", "కురుక్షేత్రంలో"),
             ("సమవేతాః", "కూడినవారు"), ("యుయుత్సవః", "యుద్ధం చేయాలనుకునేవారు"),
             ("మామకాః", "నా వారు"), ("పాణ్డవాః", "పాండవులు"),
             ("కిమ్", "ఏమి"), ("అకుర్వత", "చేశారు"), ("సఞ్జయ", "ఓ సంజయా")],
            "ధృతరాష్ట్రుడు సంజయుణ్ణి అడుగుతున్నాడు: కురుక్షేత్రంలో కూడిన నా వారు, పాండవులు ఏమి చేశారు?",
            "యుద్ధం మొదలవ్వబోతోంది. రెండు సైన్యాలు కురుక్షేత్రంలో ఎదురెదురుగా నిలబడ్డాయి. "
            "అంధుడైన ధృతరాష్ట్రుడు అక్కడ ఏమి జరుగుతోందో చూడలేడు, అందుకే సంజయుణ్ణి అడుగుతున్నాడు. "
            "నా కొడుకులు ఏమి చేశారు, పాండవులు ఏమి చేశారు అని తెలుసుకోవాలన్న ఆత్రుత ఈ ప్రశ్నలో కనిపిస్తుంది. "
            "ఈ ఒక్క ప్రశ్నతోనే భగవద్గీత మొత్తం సంవాదం ప్రారంభమవుతుంది.",
            "కురుక్షేత్రంలో ఏమి జరిగిందో తెలుసుకోవాలన్న ధృతరాష్ట్రుని ప్రశ్నతో గీత మొదలవుతుంది.",
        ),
        make_verse(
            2, "47", VERSE_2,
            [("కర్మణి", "కర్మయందు"), ("ఏవ", "మాత్రమే"), ("అధికారః", "అధికారం"),
             ("తే", "నీకు"), ("మా", "వద్దు"), ("ఫలేషు", "ఫలాలయందు"),
             ("కదాచన", "ఎప్పుడూ"), ("సఙ్గః", "ఆసక్తి"), ("అకర్మణి", "కర్మ చేయకపోవడంలో")],
            "నీకు కర్మ చేయడంలో మాత్రమే అధికారం ఉంది, ఫలాలపై ఎప్పుడూ లేదు; కర్మఫలానికి కారణం కావద్దు, కర్మ చేయకపోవడంలోనూ ఆసక్తి వద్దు.",
            "మనం చేయగలిగింది మన పని మాత్రమే; దాని ఫలం మన చేతిలో లేదు. ఫలం కోసమే పని చేస్తే "
            "ఆందోళన, నిరాశ తప్పవు. అలాగని పని మానేయడం కూడా సరికాదు. కాబట్టి శ్రద్ధగా, నిజాయితీగా "
            "మన కర్తవ్యం చేసి, ఫలాన్ని దైవానికి వదిలేయాలి. ఇదే ఈ శ్లోకం సామాన్య మనిషికి చెప్పే సులభమైన పాఠం.",
            "ఫలంపై ఆసక్తి లేకుండా కర్తవ్యం చేయడమే మన అధికారం.",
        ),
    ]
    # Colourful placeholder art so cover/image layout can be checked
    # without running SDXL.
    out_dir.mkdir(parents=True, exist_ok=True)
    cover_art = out_dir / "sample-cover-art.png"
    try:
        from PIL import Image, ImageDraw
        art = Image.new("RGB", (1024, 1024), (74, 31, 22))
        draw = ImageDraw.Draw(art)
        draw.ellipse((212, 120, 812, 720), fill=(246, 196, 83))
        draw.polygon([(0, 1024), (360, 560), (650, 1024)], fill=(22, 122, 107))
        draw.polygon([(420, 1024), (760, 620), (1024, 1024)], fill=(122, 52, 24))
        draw.rectangle((0, 900, 1024, 1024), fill=(217, 164, 65))
        art.save(cover_art)
        verses[0].image_path = str(cover_art)
        verses[0].image_caption = "కురుక్షేత్రంలో ఉదయం"
    except Exception:
        pass
    docx_path = out_dir / "sample-telugu-book.docx"
    pdf_path = out_dir / "sample-telugu-book.pdf"
    build_docx(chapters, verses, docx_path, "భగవద్గీత", subtitle="నమూనా పుస్తకం",
               source_note="మూల ప్రతి: నమూనా కోసం తీసుకున్న శ్లోకాలు.",
               introduction="ఇది Muse తరహా పుస్తక అమరికను చూపించే నమూనా. ప్రతి శ్లోకానికి దేవనాగరి మూలం, తెలుగు లిపి, ప్రతిపదార్థం, తాత్పర్యం, వివరణ, భావం ఇవ్వబడతాయి.\n\nసందేహాస్పద పాఠం ఉన్నచోట దానిని ఉన్నదున్నట్లే ఉంచి గమనికగా తెలుపుతాము.",
               cover_image=str(cover_art) if cover_art.exists() else "")
    print(f"DOCX: {docx_path}")
    try:
        convert_docx_to_pdf(docx_path, pdf_path)
        print(f"PDF:  {pdf_path}")
    except RuntimeError as exc:
        print(f"PDF skipped: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
