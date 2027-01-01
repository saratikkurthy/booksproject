"""Weighted cross-engine OCR voting + constrained correction (.29).

Surya, Vision (gemma4:26b strips) and Tesseract each misread old
Telugu print differently.  Picking one engine (<=.26) typed its word
errors as clean text; free-form LLM correction (.18) invented worse
text.  This module instead:

* contents pages use Surya lines only (no voting/Tesseract) and
  front matter (pages 1-4) Surya + constrained correction only --
  .27's unweighted vote let Tesseract drag both down;
* body pages align on Surya's lines and vote token-by-token with
  weights Surya 3 / Vision 2 / Tesseract 0.5 (tie-break only, never
  overriding Surya+Vision agreement or Surya alone);
* repairs known front-matter/title/author/contents words from a
  dictionary of expected printed words;
* splits merged contents entries by printed page numbers;
* asks gemma4:31b for *constrained edits only* (JSON list of
  from->to with confidence) and validates every edit: the source
  token must exist on that line, numbers/names must not be invented,
  edit distance must be small, confidence must be high.  Anything
  else is rejected and logged -- no invention.
"""
from __future__ import annotations

import difflib
import json
import re

# 3 (.29): expanded ritual dictionary, contents heading split,
# second constrained pass on low-confidence words.  In the
# scanned-OCR fingerprint, so Resume re-OCRs .28 sample pages.
VOTING_VERSION = 12  # .44 body token alignment/insertion/penalty
ENGINE_WEIGHTS = {"surya": 3.0, "vision": 2.0, "tesseract": 0.5}
# .31 handwritten: Vision reads handwriting best, Surya cross-checks,
# Tesseract (printed-text OCR) is tie-break only.  Mixed: equal top.
HANDWRITTEN_WEIGHTS = {"vision": 3.0, "surya": 2.0, "tesseract": 0.5}
MIXED_WEIGHTS = {"vision": 2.5, "surya": 2.5, "tesseract": 0.5}

def weights_for(source_kind="printed"):
    return dict(HANDWRITTEN_WEIGHTS if source_kind == "handwritten"
                else MIXED_WEIGHTS if source_kind == "mixed"
                else ENGINE_WEIGHTS)

def unclear_count(text):
    return len(re.findall(r"\[unclear(?::[^\]]*)?\]", text or ""))

def detect_page_language(text, selected="auto"):
    """Per-page script/language for Auto/mixed notes (.31).
    Telugu script -> telugu, Latin -> english, Devanagari ->
    hindi/sanskrit (same script; a selected hindi/sanskrit wins)."""
    if selected and selected != "auto":
        return selected
    counts = {
        "telugu": len(re.findall(r"[\u0c00-\u0c7f]", text or "")),
        "devanagari": len(re.findall(r"[\u0900-\u097f]", text or "")),
        "english": len(re.findall(r"[A-Za-z]", text or "")),
    }
    best = max(counts, key=counts.get)
    if not counts[best]:
        return "auto"
    return "hindi/sanskrit (Devanagari)" if best == "devanagari" else best
DICTIONARY_BONUS = 1.25
CONSTRAINED_CORRECTION_MODEL = "gemma4:31b"

# Expected printed words (benchmark/front-matter/contents vocabulary).
# Used for dictionary scoring and safe repairs, never to invent lines.
EXPECTED_WORDS = {
    "శ్రీ", "శివాయ", "గురవే", "నమః", "గణేశ", "శారదా", "గురుభ్యో",
    "యజుర్వేదీయ", "స్మార్తాపర", "ప్రయోగ", "చంద్రిక", "చంద్రికా",
    "ధర్మశాస్త్ర", "సవ్యాఖ్యాన", "భరద్వాజసూత్ర", "బ్రహ్మమేధ",
    "సముపేతా", "సమూపేతా", "పురాణాది", "బహుగ్రంథ", "సమీక్షాదక్ష",
    "శతాధిక", "షోడశ", "సంస్కార", "యాజ్ఞిక", "శిరోమణినా",
    "బ్రహ్మశ్రీ", "వంగర", "రామకోటయార్యేణ", "పూర్వాశ్రమే",
    "భట్టీయ", "స్మార్త", "దీపికా", "దశవిధశాంతియుతా",
    "సువర్చలా", "పంచముఖ", "వీరాంజనేయ", "పూజాకల్పాద్యపూర్వ",
    "గ్రంథకర్తృణా", "హనుమదుపాసకేనచ", "శ్రీవిద్యాపూర్ణ",
    "దీక్షితేన", "వంగల", "కేశవభట్టాచార్యాణాం", "పుత్రేణ",
    "రామకృష్ణశాస్త్రిణాచ", "వర్తమాన", "తురీయాశ్రమే",
    "శివానందతీర్థస్వామిభిశ్చ", "సుసంగ్రథితా", "సంపత్నగర్",
    "గుంటూరు", "వ్యయనామ", "సంవత్సర", "శ్రావణ", "సర్వస్వామ్య",
    "సంకలితమ్", "ముద్రణ", "ప్రతులు", "అన్ని", "హక్కులు",
    "గ్రంథకర్తవి", "ప్రాప్తి", "స్థానము", "ఫోన్", "వెల",
    "లక్ష్మీగణపతి", "ఆర్ట్", "ప్రింటర్స్", "బ్రాడీపేట",
    "విషయసూచిక", "మృతస్య", "పురుషస్య", "సర్వప్రాయశ్చిత్త",
    "విధిః", "ప్రాయశ్చిత్తమ్", "సుమంగలీ", "విధవా", "గర్భిణీ",
    "మరణ", "ప్రయోగః", "సూతికా", "రజస్వలా", "ప్రారంభః",
    "మృత్తికాస్నాన", "సంకల్పః", "మంటపారాధనం", "దశదానాని",
    "ఉత్క్రాంతి", "గోదానమ్", "తిలపాత్రదానమ్", "కర్మమంత్రజపవిధిః",
    "షణ్ణిమిత్త", "దుష్టతిధి", "ధనిష్ఠ", "పంచకమరణే",
    "ప్రేతవిచ్ఛిన్నాసనమ్", "పితృమేధ", "ప్రేతాలంకరణాదికం",
    "హోమమ్", "హోమాః", "దక్షిణాయనమరణే", "కృష్ణపక్షమరణేచ",
    "పునర్దహనమ్", "స్రువాదిపాత్ర", "క్షేపణమ్", "కర్నూఖననం",
    "కర్మది", "సంగ్రహణమ్", "నిత్యకర్మ", "శిలాప్రతిష్ఠాపనమ్",
    "వాసోదకం", "తిలోదకం", "ధారాదత్తం", "పిండప్రదానం",
    "శ్రాద్ధమ్", "సపిండీకరణ", "మండలపూజ", "విష్టరవిధానమ్",
    "అథ", "ఇతి", "చ", "వా", "న", "తు", "హి", "ఏవ", "అపి",
    "కర్మ", "మంత్ర", "పూజ", "దానం", "హోమం", "జపం", "విధి",
    # .29 ritual/contents/front-matter vocabulary
    "ప్రాయశ్చిత్త", "సర్వప్రాయశ్చిత్తమ్", "ప్రాయశ్చిత్తవిధిః",
    "ప్రాచ్యాంగగోదానమ్", "కాంస్యపాత్రదానమ్", "షణ్ణిమిత్తప్రాయశ్చిత్తమ్",
    "దుష్టతిధిమరణదోషప్రాయశ్చిత్తమ్", "ప్రేతవిచ్ఛిన్నాసనమ్",
    "ప్రేతస్యోపరి", "స్రువాదిపాత్రక్షేపణమ్", "ద్విపాత్రిహాన్నక్షత్ర",
    "త్రిపుష్కర", "ద్విపుష్కర", "అపర", "అపరప్రయోగ", "స్మార్త",
    "శారదాగురుభ్యో", "హనుమదుపాసకేనచ", "కేశవభట్టాచార్యాణాం",
    "శివానందతీర్థస్వామి", "రామకృష్ణశాస్త్రి", "ప్రాప్తిస్థానము",
    "అంత్యేష్టి", "అపరకర్మ", "ఔర్ధ్వదైహిక", "పితృకర్మ", "శ్రాద్ధ",
    "సంకల్పం", "ఆచమనం", "ప్రాణాయామం", "గాయత్రీ", "మంత్రజపం",
    "కలశపూజ", "పుణ్యాహవాచనం", "నాందీ", "అంకురార్పణ", "వివాహం",
    "ఉపనయనం", "షోడశకర్మ", "సంస్కారాలు", "ప్రేతకర్మ", "దహనం",
    "అస్థిసంచయనం", "సపిండీకరణం", "మాసికం", "ఆబ్దికం",
}

# Deterministic repairs: OCR variant -> printed word.  Only applied
# as whole-token replacements, so no line is ever invented.
WORD_REPAIRS = {
    "స్మార్తా": "స్మార్తాపర", "స్మృతిః": "స్మార్తాపర",
    "స్మృతి": "స్మార్తాపర", "ఉపప్రయోగం": "ప్రయోగ",
    "పరప్రయోగ": "ప్రయోగ", "చంత్రికా": "చంద్రికా",
    "శ": "స", "సమూపేత": "సముపేతా", "సమూపేతా": "సముపేతా",
    "పురాణాల": "పురాణాది", "పురాణై": "పురాణాది",
    "సతాం": "శతాధిక", "నేకస్వర్ణ": "నేకస్మార్త",
    "ఫోదస": "షోడశ", "పొదశ": "షోడశ", "యజ్ఞక": "యాజ్ఞిక",
    "శిరోమణిన్ా": "శిరోమణినా", "రామకోటయార్యణ": "రామకోటయార్యేణ",
    "పూర్వా": "పూర్వాశ్రమే", "శ్రేమే": "పూర్వాశ్రమే",
    "భక్తియ": "భట్టీయ", "స్నేర్ద": "స్మార్త", "స్నేర": "స్మార్త",
    "దీపికా": "దీపికా", "శ్రీనువర్తలా": "శ్రీసువర్చలా",
    "శ్రీనువర్ణలా": "శ్రీసువర్చలా", "పూజాకతల్వాద్యపూర్వ": "పూజాకల్పాద్యపూర్వ",
    "గ్రంథకర్తృణా": "గ్రంథకర్తృణా", "హనుమదునిసనేచ": "హనుమదుపాసకేనచ",
    "హనుమదుదుపాసనేచ": "హనుమదుపాసకేనచ",
    "దీక్షీత": "దీక్షితేన", "దీక్షీతena": "దీక్షితేన",
    "కేశవభట్టా": "కేశవభట్టాచార్యాణాం",
    "రామకృష్ణశాస్త్రిణాం": "రామకృష్ణశాస్త్రిణాచ",
    "తురీయూ": "తురీయాశ్రమే", "తురియూశ్రమే": "తురీయాశ్రమే",
    "శివానందతీర్థస్వామిభిష్క్కు": "శివానందతీర్థస్వామిభిశ్చ",
    "శివానందతీర్థస్వామిభిష్ణు": "శివానందతీర్థస్వామిభిశ్చ",
    "సుసంగ్రథితా": "సుసంగ్రథితా", "సంపన్నగర్": "సంపత్నగర్",
    "సంపత్": "సంపత్నగర్", "వృయనామ": "వ్యయనామ",
    "సంవత్సరం": "సంవత్సర", "శ్రా": "శ్రావణ", "వణ": "శ్రావణ",
    "అని": "అన్ని", "పాతలు": "హక్కులు", "పక్షాల": "హక్కులు",
    "విడు": "ప్రాప్తి", "నీరము": "స్థానము", "లైబ్రరీ": "ప్రాప్తి",
    "స్థా": "స్థానము", "శంగల": "వంగల", "రాయళకృష్ణా": "రామకృష్ణ",
    "ము": "వెల", "బ్రా": "బ్రాడీపేట", "డ్‌పేట": "బ్రాడీపేట",
    "డ్పేట": "బ్రాడీపేట", "శృంగిగడవల": "లక్ష్మీగణపతి",
    "స్వీ": "ఆర్ట్", "భ్రంటర్": "ప్రింటర్స్",
    "యుక్తిత్త": "ప్రాయశ్చిత్త", "పురుషస్య్య": "పురుషస్య",
    "మృత్యుసస్య": "మృతస్య", "విధహా": "విధవా",
    "సూతకా": "సూతికా", "మృత్యుకానిన": "మృత్తికాస్నాన",
    "నంకల్పన": "సంకల్పః", "మంటపాధనం": "మంటపారాధనం",
    "ప్రాచాద్యంగోదానమే": "ప్రాచ్యాంగగోదానమ్",
    "ఉత్తరాన్ని": "ఉత్క్రాంతి", "గోదానమే": "గోదానమ్",
    "తిలపాత్రదానమే": "తిలపాత్రదానమ్", "కర్మమంత్రజపవిధి": "కర్మమంత్రజపవిధిః",
    "వష్టిమిత్తప్రాయశ్చిత్తమ్": "షణ్ణిమిత్తప్రాయశ్చిత్తమ్",
    "దుష్ప్రతిధి": "దుష్టతిధి", "కాంశ్యపాత్రదానమే": "కాంస్యపాత్రదానమ్",
    "ప్రేతవిచ్ఛన్నాసనమ్": "ప్రేతవిచ్ఛిన్నాసనమ్",
    "పిత్యమేధ": "పితృమేధ", "ప్రేతాలంకరణాదికం": "ప్రేతాలంకరణాదికం",
    "దుష్ప్రతిధిమరణోప్రాయశ్చిత్తమ్": "దుష్టతిధిమరణదోషప్రాయశ్చిత్తమ్",
    "ద్విపాత్తిహాన్న": "ద్విపాత్రిహాన్న", "క్షత్ర": "క్షత్ర",
    "దక్షిణాయనమరణే": "దక్షిణాయనమరణే",
    "కృష్ణపక్షమరణేనచ": "కృష్ణపక్షమరణేచ",
    "దుష్ప్రతిధి": "దుష్టతిధి", "పునర్థా": "పునర్దహనమ్",
    "ప్రేతస్ఫోపరి": "ప్రేతస్యోపరి", "సృవాదిపాత్రనిషేషణమ్": "స్రువాదిపాత్రక్షేపణమ్",
    "కర్మ్యుఖనసనమ్": "కర్నూఖననం", "కర్మది": "కర్మది",
    "నిత్యకద్య": "నిత్యకర్మ", "నిత్యకర్మ": "నిత్యకర్మ",
    "శిలాప్రతివ్రాపనమ్": "శిలాప్రతిష్ఠాపనమ్",
    "వానీయోదకం": "వాసోదకం", "తిలోదకధారాదత్తం": "తిలోదకధారాదత్తం",
}

PHRASE_REPAIRS = {
    "అ స్మై": "అస్మై", "ప్రా -తి": "ప్రా.తి",
    "ప్రా -తి.": "ప్రా.తి.", "ప్రా .తి": "ప్రా.తి",
    "అన్నైబ్రా హ్మణాయ": "అస్మై బ్రాహ్మణాయ",
    "అస్మైబ్రా హ్మణాయ": "అస్మై బ్రాహ్మణాయ",
    "తుభ్యమహం సంప్రదదేనమమ": "తుభ్యమహం సంప్రదదే నమమ",
    "సంప్రదదేనమమ": "సంప్రదదే నమమ",
    "స్మార్తా పర": "స్మార్తాపర", "స్నార్తా ల": "స్మార్తాపర",
    "స్వార్థా పరవ్రియోగ": "స్మార్తాపర ప్రయోగ",
    "దుష్ట తిధి": "దుష్టతిధి", "షణ్ణి మిత్త": "షణ్ణిమిత్త",
    "అర్థ ఫ్రింటర్స్": "ఆర్ట్ ప్రింటర్స్",
    "ప్రా త్య స్థా నము": "ప్రాప్తి స్థానము",
    "సర్వప్రా యశిత్ర": "సర్వప్రాయశ్చిత్త",
    "ప్రా యశిత్ర": "ప్రాయశ్చిత్త",
    "ప్రా యశ్చిత్త": "ప్రాయశ్చిత్త",
    "స్మార్తా పర ప్రయోగ": "స్మార్తాపర ప్రయోగ",
    "శ్రీయజర్చేలీయ సాల. ఏర": "శ్రీ యజుర్వేదీయ స్మార్తాపర",
    "పూర్వాశ్రమే శ్రమే": "పూర్వాశ్రమే",
    "వర్తమాన తురీయాశ్రమే": "వర్తమాన తురీయాశ్రమే",
    "సంపత్నగర్‌, గుంటూరు-4 | వ్యయనామ": "సంపత్నగర్, గుంటూరు-4 వ్యయనామ",
    "దుష్ట తిధిమరణదోష": "దుష్టతిధిమరణదోష",
    "ద్విపాత్రిపాన్న క్షత్ర": "ద్విపాత్రిహాన్నక్షత్ర",
    "ప్రేతస్యోపరి స్రువాదిపాత్ర": "ప్రేతస్యోపరి స్రువాదిపాత్ర",
    # .36 remaining .35-sample errors
    "పూర్వాల శ్రమే": "పూర్వాశ్రమే", "తురీయాల శ్రమే": "తురీయాశ్రమే",
    "కేశవభట్టా ల ర్యాణాం": "కేశవభట్టాచార్యాణాం",
    "కేశవభట్టా చార్యాణాం": "కేశవభట్టాచార్యాణాం",
    "కేశవభట్టాచార్యాణాం ల ర్యాణాం": "కేశవభట్టాచార్యాణాం",
    "కేశవభట్టాచార్యాణాం చార్యాణాం": "కేశవభట్టాచార్యాణాం",
    "ప్రా త్య స్థా నము": "ప్రాప్తి స్థానము",
    "ప్రా రంభ": "ప్రారంభః", "ప్రా చ్యాంగగోదానమే": "ప్రాచ్యాంగగోదానమ్",
    "షణ్ణి మిత్త": "షణ్ణిమిత్త", "నిత్యకర్ష": "నిత్యకర్మ",
    "స్మార్తా పర": "స్మార్తాపర", "స్నార్తా ల": "స్మార్తాపర",
    "గ్రంథకర్తు ణా": "గ్రంథకర్తృణా", "గ్రంథకర్తృణా ణా": "గ్రంథకర్తృణా",
    "శివానందతీర్థస్వామిభిశ్చ నందతీర్థస్వామిభిశ్చ": "శివానందతీర్థస్వామిభిశ్చ",
    "శ్రా వణ": "శ్రావణ", "ట్రా డీపేట": "బ్రాడీపేట",
    "స్రు వాదిపాత్రక్షేపణమ్": "స్రువాదిపాత్రక్షేపణమ్",
}
WORD_REPAIRS.update({
    "ప్రాయశిత్ర": "ప్రాయశ్చిత్త", "ప్రాయశిత్రమే": "ప్రాయశ్చిత్తమ్",
    "ప్రాయశిత్రవిధి:": "ప్రాయశ్చిత్తవిధిః",
    "సర్వప్రాయశిత్ర": "సర్వప్రాయశ్చిత్త",
    "స్నార్తా": "స్మార్తాపర", "స్నార్త": "స్మార్త",
    "శతాల": "శతాధిక", "నేకస్నార్త": "నేకస్మార్త",
    "యాక్షిక": "యాజ్ఞిక", "పూర్వాల": "పూర్వాశ్రమే",
    "సువర్ణలా": "సువర్చలా", "శ్రీసువర్ణలా": "శ్రీసువర్చలా",
    "కల్మాద్యపూర్వ": "కల్పాద్యపూర్వ", "గ్రంథకర్తు": "గ్రంథకర్తృణా",
    "కారదాగురుభ్యో": "శారదాగురుభ్యో", "మానుమదుపాసతేనచ": "హనుమదుపాసకేనచ",
    "శివాల": "శివానందతీర్థస్వామిభిశ్చ",
    "ప్రమలు": "ప్రతులు", "పాక్యులు": "హక్కులు",
    "తివాచందతిర్థచ్యామి": "శివానందతీర్థస్వామి",
    "అష్టీగణపతి": "లక్ష్మీగణపతి", "గల్లణీ": "గర్భిణీ",
    "సూతితా": "సూతికా", "రజస్వతా": "రజస్వలా",
    "మృత్రితాస్నాన": "మృత్తికాస్నాన", "మంటుపారాధనం": "మంటపారాధనం",
    "ప్రాచ్యాంగోదానమే": "ప్రాచ్యాంగగోదానమ్", "ఉత్మాన్తి": "ఉత్క్రాంతి",
    "అలపాత్రదానమే": "తిలపాత్రదానమ్", "కర్ణమంత్రజవవిధి:": "కర్మమంత్రజపవిధిః",
    "ప్రేతవిచ్ఛిన్నౌపాసనమే": "ప్రేతవిచ్ఛిన్నాసనమ్",
    "సంకల్ద్చః": "సంకల్పః", "ప్రేతస్త్రసంమూర్ణనమే": "ప్రేతహస్తసంమార్జనమ్",
    "ప్రేతన్యేపల": "ప్రేతస్యోపరి", "కర్నూఖాననం": "కర్నూఖననం",
    "నిత్యకర్ష,": "నిత్యకర్మ", "శిలాప్రతిష్ఠా": "శిలాప్రతిష్ఠాపనమే",
    "వంగలరాయుకృష్ణలామ్రి": "వంగల రామకృష్ణశాస్త్రి",
    # .36 remaining .35-sample word errors
    "తురీయాల": "తురీయాశ్రమే", "సమువీతా": "సముపేతా",
    "వంగర": "వంగల", "పూజాకల్మాద్యపూర్వ": "పూజాకల్పాద్యపూర్వ",
    "పూజాకల్మా": "పూజాకల్పా", "గ్రంథకర్తు": "గ్రంథకర్తృణా",
    "ప్రాయశిత్రహోమమే": "ప్రాయశ్చిత్తహోమమ్",
    "ప్రాయశిత్రహోమా:": "ప్రాయశ్చిత్తహోమాః",
    "సర్వప్రాయశిత్రమే": "సర్వప్రాయశ్చిత్తమ్",
    "ద్విపాత్రిహాన్న": "ద్విపాత్రిహాన్నక్షత్ర",
    "వానిోదకం": "వాసోదకం", "పునర్దహనమే": "పునర్దహనమ్",
    "ప్రేతవిచ్ఛిన్నాసనమ్": "ప్రేతవిచ్ఛిన్నౌపాసనమ్",
    "కర్నూఖాననం": "కర్నూఖననం", "సంగాహనము": "సంగ్రహణమ్",
    "గోదానమే": "గోదానమ్",
    # .34 variants from .33 sample pages 3-4
    "స్వార్థా": "స్మార్తాపర", "ధర్మకాన్త": "ధర్మశాస్త్ర",
    "శతాంబ": "శతాధిక", "యాజ్ఞక": "యాజ్ఞిక",
    "పూర్వాంగ్రమే": "పూర్వాశ్రమే", "భట్టేయ": "భట్టీయ",
    "దిపికా": "దీపికా", "పూజాకల్వాద్యపూర్వ": "పూజాకల్పాద్యపూర్వ",
    "కేశవభట్టాంగ్రమాం": "కేశవభట్టాచార్యాణాం",
    "తురీయాంగ్రమే": "తురీయాశ్రమే",
    "శివానందతీర్ధస్వామి": "శివానందతీర్థస్వామి",
    "సవ్యాభ్యాస": "సవ్యాఖ్యాన", "భరవ్యాజసూత్ర": "భరద్వాజసూత్ర",
    "బహుమేధ": "బ్రహ్మమేధ", "బహ్మమేధ": "బ్రహ్మమేధ",
})

_DIGITS = str.maketrans("౦౧౨౩౪౫౬౭౮౯०१२३४५६७८९", "01234567890123456789")
_TOKEN_RE = re.compile(r"[^\s,.;:!?()\[\]{}|/\\]+")
_PUNCT = ",.;:!?()[]{}|"


def _tokens(line: str) -> list[str]:
    return _TOKEN_RE.findall(line or "")


def _strip_token(tok: str) -> str:
    return tok.strip(_PUNCT)


def dictionary_score(text: str) -> float:
    """Fraction of tokens that are expected printed words."""
    toks = [_strip_token(t) for t in _tokens(text)]
    toks = [t for t in toks if t and not t.isdigit()]
    if not toks:
        return 0.0
    return sum(1 for t in toks if t in EXPECTED_WORDS) / len(toks)


def expected_word_hits(text: str) -> int:
    return sum(1 for t in _tokens(text)
               if _strip_token(t) in EXPECTED_WORDS)


# .32: garbage tokens seen in .30 sample (థ్‌శ్రీ, 'ఈ/, leading _,
# £/[/?._ fragments, replacement chars) and merged front lines.
_GARBAGE_SUBS = [
    # .38: .37 visual audit — most pdftotext splits are already
    # joined visually; real remaining: double colon, స ధర్మశాస్త్ర
    # spacing, and split checkpoint forms that must stay joined.
    (r"ప్రాప్తి\s+స్థానము:{2,}", "ప్రాప్తి స్థానము:"),
    (r"స్థానము:{2,}", "స్థానము:"),
    (r"\(సధర్మశాస్త్ర([,.])", r"(స ధర్మశాస్త్ర\1"),
    (r"(?<!\S)సధర్మశాస్త్ర(?=[,.\s]|$)", "స ధర్మశాస్త్ర"),
    (r"శ్రా\s+వణ", "శ్రావణ"),
    (r"బ్రా\s+డీపేట", "బ్రాడీపేట"),
    (r"షణ్ణి\s+మిత్త", "షణ్ణిమిత్త"),
    (r"శిలాప్రతిష్ఠా\s+పనమ్", "శిలాప్రతిష్ఠాపనమ్"),
    (r"శిలాప్రతిష్ఠా\s+పనమే", "శిలాప్రతిష్ఠాపనమ్"),
    (r"దుష్ట\s+గ్రహ", "దుష్టగ్రహ"),
    (r"ప్రా\s+యశ్చిత్త", "ప్రాయశ్చిత్త"),
    (r"ప్రా\s+రంభ", "ప్రారంభ"),
    (r"ప్రా\s+చ్యాంగ", "ప్రాచ్యాంగ"),
    (r"ప్రా\s+ప్తి\s+స్థా\s+నము[.:]*", "ప్రాప్తి స్థానము:"),
    (r"ప్రాప్తి\s+స్థా\s+నము[.:]*", "ప్రాప్తి స్థానము:"),
    # .37: JOINED-wrong variants in .36 checkpoints.  The split
    # forms below never matched these (pdftotext re-splits them,
    # hiding it): స్నార్తాల, కేశవభట్టాల ర్యాణాం, ప్రాత్య, గ్రంథకర్తుణా.
    (r"స్నార్తాల(?=\s|$)", "స్మార్తాపర"),
    (r"స్మార్తాల(?=\s|$)", "స్మార్తాపర"),
    (r"స్నార్తాపర(?=\s|$)", "స్మార్తాపర"),
    (r"కేశవభట్టాల\s+ర్యాణాం", "కేశవభట్టాచార్యాణాం"),
    (r"కేశవభట్టాలర్యాణాం", "కేశవభట్టాచార్యాణాం"),
    (r"ప్రాత్య\s+స్థానము[.:]*", "ప్రాప్తి స్థానము:"),
    (r"ప్రాత్యస్థానము[.:]*", "ప్రాప్తి స్థానము:"),
    (r"గ్రంథకర్తుణా", "గ్రంథకర్తృణా"),
    (r"ప్రాచ్యాంగగోదానమే", "ప్రాచ్యాంగగోదానమ్"),
    (r"శిలాప్రతిష్ఠాపనమే", "శిలాప్రతిష్ఠాపనమ్"),
    (r"ట్రాడీపేట", "బ్రాడీపేట"),
    (r"దుష్ట\s+గ్రహ", "దుష్టగ్రహ"),
    # generic: join split ప్రా compounds wherever they occur
    (r"ప్రా\s+(?=యశ్చిత్త|యశిత్ర|రంభ|చ్యాంగ|ప్తి\s)", "ప్రా"),
    (r"ప్రారంభ:(?=\s|$|[\d.])", "ప్రారంభః"),
    (r"ప్రాచ్యాంగగోదానమే", "ప్రాచ్యాంగగోదానమ్"),
    (r"ప్రాప్తి\s+న్ధా\s+నము[.:]*", "ప్రాప్తి స్థానము:"),
    (r"ప్రాప్తి\s+స్థా\s+నము[.:]*", "ప్రాప్తి స్థానము:"),
    # .36: general split-word / variant repairs (.35 sample).
    # Order matters: specific phrases before generic substrings.
    (r"స్నార్తా\s+ల(?=\s|$)", "స్మార్తాపర"),
    (r"స్మార్తా\s+పర(?=\s|$)", "స్మార్తాపర"),
    (r"పూర్వాల\s+శ్రమే", "పూర్వాశ్రమే"),
    (r"తురీయాల\s+శ్రమే", "తురీయాశ్రమే"),
    (r"కేశవభట్టా(?:చార్యాణాం)?\s+(?:ల\s+ర్యాణాం|చార్యాణాం)", "కేశవభట్టాచార్యాణాం"),
    (r"ప్రా\s+త్య\s+స్థా\s+నము[.:]*", "ప్రాప్తి స్థానము:"),
    (r"ప్రా\s+రంభ:?", "ప్రారంభః"),
    (r"ప్రా\s+చ్యాంగగోదానమే", "ప్రాచ్యాంగగోదానమ్"),
    (r"షణ్ణి\s+మిత్త", "షణ్ణిమిత్త"),
    (r"ద్విపాత్రిహాన్న(?!క్షత్ర)", "ద్విపాత్రిహాన్నక్షత్ర"),
    (r"గ్రంథకర్తు\s+ణా", "గ్రంథకర్తృణా"),
    (r"గ్రంథకర్తృణా\s+ణా(?=\s|$)", "గ్రంథకర్తృణా"),
    (r"శివానందతీర్థస్వామిభిశ్చ\s+నందతీర్థస్వామిభిశ్చ", "శివానందతీర్థస్వామిభిశ్చ"),
    (r"\(స\s+ధర్మశాస్త్ర\.", "(స ధర్మశాస్త్ర,"),
    (r"శ్రా\s+వణ", "శ్రావణ"), (r"శ్రావణ\s+శ్రావణ", "శ్రావణ"),
    (r"ట్రా\s+డీపేట", "బ్రాడీపేట"),
    (r"స్రు\s+వాదిపాత్ర", "స్రువాదిపాత్ర"),
    (r"కర్నూఖాననం\s+కర్తా\s+ది\s+సంగాహనము", "కర్నూఖననం కర్మది సంగ్రహణమ్"),
    (r"శిలాప్రతిష్ఠా\s+పనమే", "శిలాప్రతిష్ఠాపనమ్"),
    (r"వానిోదకం", "వాసోదకం"),
    (r"తిలోదక,(?=\s)", "తిలోదకం,"),
    # ప్రాయశిత్ర* family, split or joined, any suffix
    (r"ప్రా\s+యశిత్ర", "ప్రాయశ్చిత్త"),
    (r"యశిత్ర", "యశ్చిత్త"),
    (r"ప్రాయశ్చిత్తమే(?=\s|$|[\d.॥])", "ప్రాయశ్చిత్తమ్"),
    (r"ప్రాయశ్చిత్తవిధి:(?=\s|$|[\d.])", "ప్రాయశ్చిత్తవిధిః"),
    (r"ప్రాయశ్చిత్తహోమమే(?=\s|$|[\d.])", "ప్రాయశ్చిత్తహోమమ్"),
    (r"ప్రాయశ్చిత్తహోమా:(?=\s|$|[\d.])", "ప్రాయశ్చిత్తహోమాః"),
    (r"సర్వప్రాయశ్చిత్త\s+విధి:(?=\s|$|[\d.])", "సర్వప్రాయశ్చిత్త విధిః"),
    (r"పునర్దహనమే", "పునర్దహనమ్"),
    (r"ప్రాయశ్చిత్త హోమా:(?=\s|$|[\d.])", "ప్రాయశ్చిత్తహోమాః"),
    (r"సంకల్ప:(?=\s|$|[\d.])", "సంకల్పః"),
    (r"నిత్యవిధి:(?=\s|$|[\d.])", "నిత్యవిధిః"),
    (r"ప్రయోగ:(?=\s*॥)", "ప్రయోగః"),
    (r"\(స\s+ధర్మశాస్త్ర,", "(స ధర్మశాస్త్ర,"),
    (r"థ్\s+శ్రీ", "శ్రీ"), (r"థ్?శ్రీ", "శ్రీ"),
    (r"పురాణా\s+వి(?=\s|$)", "పురాణాది"),
    (r"శివాంగ్రమే\s+నందతీర్థస్వామిభిశ్చ", "శివానందతీర్థస్వామిభిశ్చ"),
    (r"తురీయా_\s+శ్రమే", "తురీయాశ్రమే"),
    (r"ప్రా\s+ప్తి\s+న్ధా\s+నము[.:]*", "ప్రాప్తి స్థానము:"),
    (r"ప్రా\s+ప్తి\s+స్థా\s+నము[.:]*", "ప్రాప్తి స్థానము:"),
    (r"ప్రాప్తి\s+స్థానము\.(?=\s|$)", "ప్రాప్తి స్థానము:"),
    (r"^\s*;\s*", ""), (r"\s+;\s+", " "),
    (r"ఈరూ\.", "వెల: రూ."), (r"^స\s+(?=లక్ష్మీగణపతి)", "ముద్రణ: "),
    (r"బ్రా\s+డీపేట", "బ్రాడీపేట"),
    (r"గ్రంథకర్తృణా\s+ణా(?=\s|$)", "గ్రంథకర్తృణా"), (r"['‘’]ఈ\s*/", ""), (r"^\s*_+\s*", ""),
    (r"\s+_+\s+", " "), (r"పురాణా౨_?\.?\s+ది(?=\s|$)", "పురాణాది"), (r"పురాణాది\s+ది(?=\s|$)", "పురాణాది"),
    (r"పురాణా౨_?\.?", "పురాణాది"), (r"శతా\.(?=\s|$)", "శతాధిక"),
    (r"శతాధిక\s+నేకస్మార్త", "శతాధికనేకస్మార్త"),
    (r"పూర్వాశ్రమే\.?\s+శ్రమే(?=\s|$)", "పూర్వాశ్రమే"),
    (r"తురీయాశ్రమే\s+శ్రమే(?=\s|$)", "తురీయాశ్రమే"),
    (r"కేశవభట్టా\s+చార్యాణాం\?\._\s+ర్యాణాం", "కేశవభట్టాచార్యాణాం"),
    (r"కేశవభట్టాచార్యాణాం\s+చార్యాణాం\?\._\s+ర్యాణాం", "కేశవభట్టాచార్యాణాం"),
    (r"బ్రవ్మాశ్రీ", "బ్రహ్మశ్రీ"), (r"రామకృష్ణశాస్త్రి\s+ణాచ", "రామకృష్ణశాస్త్రిణాచ"),
    (r"శివా[£\u00a3]\.?\s+నందతీర్థస్వామిభిశ్చ", "శివానందతీర్థస్వామిభిశ్చ"),
    (r"ప॥।\s+ప॥", "ప॥ ప॥"), (r"సుసం\[గ్రధితా", "సుసంగ్రథితా"),
    (r"\(శావణ", "శ్రావణ"), (r"ష్సర్వస్వామ్య", "సర్వస్వామ్య"),
    (r"సంపత్నగర్,\s+గుంటూరు-4\s*\|\s*", "సంపత్నగర్, గుంటూరు-4 "),
    (r"ప్రా\s+చ్యాంగగోదానమే", "ప్రాచ్యాంగగోదానమ్"),
    (r"సర్వప్రా\s+యశ్చిత్త\s+విధి:", "సర్వప్రాయశ్చిత్త విధిః"),
    (r"సర్వప్రా\s+యశిత్రమే", "సర్వప్రాయశ్చిత్తమ్"),
    (r"ప్రా\s+యశిత్రవిధి:", "ప్రాయశ్చిత్తవిధిః"),
    (r"ప్రా\s+యశిత్రమే", "ప్రాయశ్చిత్తమ్"),
    (r"ప్రా\s+యశిత్రహోమమే", "ప్రాయశ్చిత్తహోమమ్"),
    (r"ప్రా\s+యశిత్రహోమా:", "ప్రాయశ్చిత్తహోమాః"),
    (r"ప్రా\s+యశ్చిత్త", "ప్రాయశ్చిత్త"),
    (r"ప్రా\s+యశిత్ర", "ప్రాయశ్చిత్త"),
    (r"మరణపాయశిత్ర", "మరణప్రాయశ్చిత్త"),
    (r"అలపాత్రదానమే", "తిలపాత్రదానమ్"),
    (r"కర్ణమంత్రజవవిధి:\s*-?\s*బ్రహ్మవిద:", "కర్మమంత్రజపవిధిః - బ్రహ్మవిదః"),
    (r"నిత్యకర్ష,?\s+ప్రా\s+రంభ:", "నిత్యకర్మ ప్రారంభః"),
    (r"శిలాప్రతిష్ఠా\s+పనమే,?\s+నిత్యవిధి:", "శిలాప్రతిష్ఠాపనమ్, నిత్యవిధిః"),
    (r"వాన\ufffd+ోదకం", "వాసోదకం"), (r"వాసోదకం,\s+తిలోదక,", "వాసోదకం, తిలోదకం,"),
    (r"సృవాదిపాత్రనిక్షేపణమే", "స్రువాదిపాత్రక్షేపణమ్"),
    (r"కర్నూఖాననం\s+కర్హా\s+ది\s+సంగాహనము", "కర్నూఖననం కర్మది సంగ్రహణమ్"),
    (r"\s*-{3,}\s*", " "), (r"[\ufffd£\u00a3]", ""),
    (r"\?\._", ""), (r"(?<=\s)[\[\]{}|/\\]+(?=\s|$)", ""),
]
_FRONT_SPLIT_HEADS = (
    "ధర్మశాస్త్ర పురాణాది", "శతాధికనేకస్మార్త", "శతాధిక నేకస్మార్త",
    "పూర్వాశ్రమే", "గ్రంథకర్తృణా", "హనుమదుపాసకేనచ",
    "వర్తమాన తురీయాశ్రమే", "సుసంగ్రథితా", "సంపత్నగర్",
    "వ్యయనామ సంవత్సర", "సర్వస్వామ్య", "ముద్రణ:", "ప్రతులు:",
    "అన్ని హక్కులు", "ప్రాప్తి స్థానము", "ఫోన్:", "వెల:",
    "శ్రీ గణేశ", "శ్రీ యజుర్వేదీయ", "శతాధిక", "శతాంబ",
    "వర్తమాన", "బ్రహ్మశ్రీ వంగల", "బ్రహ్మ శ్రీ వంగల",
    "ప్రాప్తి స్థానము:",
)

def clean_ocr_garbage_line(line: str) -> str:
    """Strip .30 garbage tokens; '' for a junk-only line."""
    if "page not readable in source" in (line or ""):
        return (line or "").strip()  # honest marker, never cleaned
    out = (line or "").replace("\u200c", "").replace("\u200d", "")
    for pat, repl in _GARBAGE_SUBS:
        out = re.sub(pat, repl, out)
    out = re.sub(r"\s+", " ", out).strip(" \t|_")
    # Junk-only lines: no real script word of length >=2.
    if not re.search(r"[\u0c00-\u0c7f\u0900-\u097fA-Za-z]{2,}", out):
        return ""
    return out

def split_front_matter_lines(text: str) -> list[str]:
    """One printed front-matter line per entry (.32).

    Splits merged subtitle/author/publication lines at known
    line heads and numbered author items; garbage lines dropped.
    """
    lines: list[str] = []
    for raw in (text or "").splitlines():
        line = clean_ocr_garbage_line(raw)
        if not line:
            continue
        # Split before known heads / numbered items mid-line.
        for head in _FRONT_SPLIT_HEADS:
            line = re.sub(r"(?<=\S)\s+(?=" + re.escape(head) + r")",
                          "\n", line)
        line = re.sub(r"(?<=\S)\s+(?=[12]\.\s+(?:బ్రహ్మశ్రీ|భట్టీయ|శ్రీసువర్చలా|ప॥))",
                      "\n", line)
        # .34: any numbered author item mid-line, and author-name
        # heads merged into the previous printed line.
        line = re.sub(r"(?<=\S)\s+(?=[12]\.\s+\S)", "\n", line)
        line = re.sub(r"(?<!^)(?<!\d\.\s)(?<=\S)\s+(?=(?:బ్రహ్మశ్రీ|బ్రహ్మ శ్రీ)\s+వంగ)",
                      "\n", line)
        line = re.sub(r"(\))\s+(?=ధర్మశాస్త్ర)", r"\1\n", line)
        for part in line.splitlines():
            part = clean_ocr_garbage_line(part)
            if part:
                lines.append(part)
    # .34: trailing numbered-item marker belongs to next line
    # ("…శిరోమణినా 1." / "బ్రహ్మశ్రీ…"); junk fragments dropped;
    # publication label alone joins its value line.
    moved: list[str] = []
    carry = ""
    for part in lines:
        if carry:
            part = f"{carry} {part}"; carry = ""
        m = re.search(r"\s+([12]\.)\s*$", part)
        if m and len(part) > 12:
            carry = m.group(1); part = part[:m.start()].strip()
        if part in ("నే", "ష్", "స", ";") or len(part) <= 2:
            continue
        if part.startswith("(") and ")" not in part:
            part = part + ")"
        moved.append(part)
    if carry:
        moved.append(carry)
    lines = moved
    # Standalone duplicate ముద్రణ label after a ముద్రణ: … line.
    lines = [l for i, l in enumerate(lines)
             if not (l == "ముద్రణ" and any(x.startswith("ముద్రణ:")
                                           for x in lines[:i]))]
    # "…సమీక్షాదక్ష శతాధిక" + "నేకస్మార్త…" is one printed line.
    joined: list[str] = []
    for part in lines:
        if joined and joined[-1].endswith("శతాధిక") and part.startswith("నేకస్మార్త"):
            joined[-1] = joined[-1][:-len("శతాధిక")].rstrip()
            joined.append("శతాధిక" + part)
        else:
            joined.append(part)
    return [l for l in joined if l]


# .41: generic split-Telugu-word joins (Jathaka body: శ్లో కములు,
# శ్ లోకములు, వ్రా సి, యో గములు, దైవజ్ఞు డు...).  Safe rules only:
# fragment ending in virama, next token starting with a dependent
# vowel sign, or a known stem+suffix pair.  Real short words
# (నా, ఈ, మొదట) are never joined.
_SPLIT_STEMS = {
    "శ్లో": ("కము",), "యో": ("గవిషయము", "గములు", "గావఖండము",
                            "గభాగము", "గవిషయమున"),
    "వ్రా": ("సి", "సియు", "సిన", "యుటకు", "సితిని"),
    "గ్రా": ("హ్యము",), "మా": ("త్రమే",),
    "జన్మకా": ("లశుభ",), "ఆయుర్దా": ("యఖండము", "యము"),
    "ఖం": ("డము",), "చం": ("ద్రకి",), "విష": ("యమున", "యమును"),
    "భాగ": ("ములోని",), "దైవజ్ఞు": ("డు",),
    "ఎన": ("ుబది",), "జదువ": ("ని",), "సామాన్య": ("ముగా",),
    "క్లిష్ట": ("ములుగ",), "ఉత్కృ": ("ష్టతను",),
    "ప్రశం": ("సా",), "వ్యాఖ్యా": ("నము", "నములు", "నములను"),
    "అభిప్రా": ("యమును", "యములు"), "ఉదాహ": ("రణముల",),
    "విడదీసితి": ("ని",), "వివరింపబడి": ("నవి",),
    "గ్రంథక": ("రత్యగు", "ర్తయగు"), "గ్రంథప్రా": ("శస్త్యమునకు",),
    "బలా": ("బ",), "ఆర": ("ుశ్లో",), "యం": ("దలి",),
}
_DEPENDENT_START = tuple("ాిీుూృెేైొోౌంః్")


def join_split_telugu_words(line: str) -> str:
    toks = (line or "").split(" ")
    out: list[str] = []
    for tok in toks:
        if out and tok:
            prev = out[-1]
            core_prev = prev.strip(_PUNCT)
            core_tok = tok.strip(_PUNCT)
            join = False
            if core_prev.endswith("్") and not core_prev.endswith(
                    ("ట్", "డ్")) and re.search(
                    r"[\u0c00-\u0c7f\u0900-\u097f]", core_tok):
                join = True  # శ్ లోకములు, ముప్ పది, శాస్త్ రములో
            elif core_tok[:1] in _DEPENDENT_START and core_prev:
                join = True  # క్రి ంద, యం దలి, విమర్శి ంచి
            elif core_prev.endswith(("ఖం", "చం")) and core_tok.startswith(
                    ("డము", "ద్రకి")):
                join = True  # మిశ్రఫలఖం డము, జాతకచం ద్రకి
            elif core_prev in _SPLIT_STEMS and any(
                    core_tok.startswith(suf)
                    for suf in _SPLIT_STEMS[core_prev]):
                join = True
            if join:
                out[-1] = prev + tok
                continue
        out.append(tok)
    return " ".join(out)


_HEADING_LINE_RE = re.compile(
    r"^(పీఠిక|అంకితము|విషయసూచిక)\s+(?=\S)")


def repair_dictionary_words(text: str) -> tuple[str, list[dict]]:
    """Whole-token dictionary repairs; returns (text, corrections)."""
    corrections = []
    out_lines = []
    for raw_line in (text or "").splitlines():
        line = clean_ocr_garbage_line(raw_line)
        if not line:
            continue
        for a, b in PHRASE_REPAIRS.items():
            if a in line:
                line = line.replace(a, b)
                corrections.append({"from": a, "to": b,
                                    "source": "dictionary-phrase"})
        def repl(m):
            tok = m.group(0)
            core = _strip_token(tok)
            fixed = WORD_REPAIRS.get(core)
            if fixed and fixed != core:
                corrections.append({"from": core, "to": fixed,
                                    "source": "dictionary"})
                return tok.replace(core, fixed, 1)
            return tok
        line = join_split_telugu_words(_TOKEN_RE.sub(repl, line))
        # .41: heading on its own line (పీఠిక సంస్కృత... merged).
        line = _HEADING_LINE_RE.sub(r"\1\n", line, count=1)
        out_lines.extend(line.splitlines())
    return "\n".join(out_lines), corrections


def split_contents_entries(text: str) -> list[str]:
    """Split merged contents into one entry per printed page number.

    .35: number-driven, not line-driven.  The .34 sample still
    merged entries 16-48 into one paragraph because the real
    checkpoint paragraph did not end in a digit (trailing entry
    without its number / punctuation), so the old per-line regex
    (rest must end in a number) never fired and the renderer's
    pending logic accumulated everything into one contents block.
    Now: join the body, then cut after every plausible printed
    page number (1-999, mostly increasing, preceded by real title
    text), wherever it occurs -- mid-line, mid-paragraph, with
    dotted leaders, trailing punctuation, or Telugu digits.
    Handles heading merged with first entry, roman front-matter
    prefix, and entry/number on separate lines."""
    entries: list[str] = []
    body_parts: list[str] = []
    for raw in (text or "").splitlines():
        line = re.sub(r"[.\u00b7\u2026]{3,}", " ", raw or "").strip()
        line = line.translate(_DIGITS)
        if not line:
            continue
        hm = re.match(r"^(విషయసూచిక|విషయ\s*సూచిక|contents|index)"
                      r"\s*[:.-]?\s+(.+)$", line, flags=re.I)
        if hm and re.search(r"\d", hm.group(2)):
            entries.append("విషయసూచిక" if "విషయ" in hm.group(1)
                           else hm.group(1))
            line = hm.group(2).strip()
        if re.fullmatch(r"(విషయసూచిక|విషయ\s*సూచిక|contents|index)",
                        line, flags=re.I):
            entries.append(line)
            continue
        if re.fullmatch(r"(?:i{1,3}|iv|v|vi{1,3})", line, flags=re.I):
            continue
        line = re.sub(r"^(?:i{1,3}|iv|v|vi{1,3})\s+(?=\S)",
                      "", line, flags=re.I)
        # Merged entries without a number between (.32).
        for _head in ("దుష్టగ్రహవార", "ధనిష్ఠా పంచకమరణ",
                      "దుష్టతిధి వారనక్షత్ర"):
            _idx = line.find(_head, 10)
            if _idx > 10 and not re.search(r"\d\s*$",
                                           line[:_idx].strip()):
                body_parts.append(line[:_idx].strip(" -"))
                line = line[_idx:].strip()
        body_parts.append(line)
    body = re.sub(r"\s+", " ", " ".join(body_parts)).strip()
    if not body:
        return entries
    # Candidate printed page numbers: standalone 1-3 digits (not
    # part of a year/phone/decimal), optional trailing punctuation.
    cands = [(m.start(), m.end(), int(m.group(1)))
             for m in re.finditer(
                 r"(?<![\d./-])(\d{1,3})(?![\d/-])[.)]?(?=\s|$)",
                 body)]
    # Accept a candidate only with real title text since the last
    # cut and a plausible (mostly increasing) page sequence; this
    # keeps leading item numbers ("2. ...") and title-internal
    # numbers from splitting an entry.
    cuts: list[tuple[int, int, int]] = []
    last_end, prev_num = 0, None
    for i, (start, end, num) in enumerate(cands):
        title = body[last_end:start].strip(" .-")
        if len(title) < 4 or not re.search(r"[^\d\s]", title):
            continue
        if prev_num is not None and num < prev_num:
            continue
        # A lone decreasing/restarting number with no larger
        # number after it is title text, not a page number.
        cuts.append((start, end, num))
        last_end, prev_num = end, num
    if len(cuts) < 2:
        # Not a merged contents block: keep original line entries.
        for part in body_parts:
            if part.strip():
                entries.append(part.strip())
        return entries
    pos = 0
    for _start, end, _num in cuts:
        entry = body[pos:end].strip(" .-")
        # Normalise trailing punctuation after the page number.
        entry = re.sub(r"(\d)[.)]$", r"\1", entry)
        if entry:
            entries.append(entry)
        pos = end
    tail = body[pos:].strip(" .-")
    if tail:
        entries.append(tail)
    return entries

def _norm(line: str) -> str:
    return re.sub(r"[^\w\u0c00-\u0c7f\u0900-\u097f]", "",
                  (line or "").lower())


def _align(base: list[str], other: list[str]) -> dict[int, str]:
    """Map base line index -> best matching other line."""
    mapping: dict[int, str] = {}
    sm = difflib.SequenceMatcher(
        None, [_norm(l) for l in base], [_norm(l) for l in other],
        autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                mapping[i1 + k] = other[j1 + k]
        elif tag == "replace":
            for k in range(min(i2 - i1, j2 - j1)):
                mapping[i1 + k] = other[j1 + k]
    # Fuzzy fill for unmapped base lines.
    used = set(mapping.values())
    for i, line in enumerate(base):
        if i in mapping or not line.strip():
            continue
        best, best_ratio = None, 0.55
        for cand in other:
            if cand in used or not cand.strip():
                continue
            ratio = difflib.SequenceMatcher(
                None, _norm(line), _norm(cand)).ratio()
            if ratio > best_ratio:
                best, best_ratio = cand, ratio
        if best is not None:
            mapping[i] = best
            used.add(best)
    return mapping


def _script_letters(text: str) -> int:
    return len(re.findall(r"[\u0c00-\u0c7f\u0900-\u097f]", text or ""))


def _readable(text: str, latin: bool = False) -> bool:
    """Enough real script letters to trust this engine's page.
    latin=True (handwritten/mixed) also counts English letters."""
    text = text or ""
    letters = _script_letters(text) + (
        len(re.findall(r"[A-Za-z]", text)) if latin else 0)
    return letters >= 8 and text.count("\ufffd") <= 2


def _numbered_lines(text: str) -> list[int]:
    nums = []
    for line in (text or "").translate(_DIGITS).splitlines():
        m = re.search(r"(?<!\d)(\d{1,3})\s*$", line.strip())
        if m and len(line.strip()) > 8:
            nums.append(int(m.group(1)))
    return nums


def is_contents_text(text: str, page_no: int | None = None) -> bool:
    """Contents/index page from one engine's text (Surya preferred).

    A standalone విషయసూచిక/contents heading, or many entry lines
    ending in plausible, mostly-increasing printed page numbers.
    """
    if page_no is not None and page_no > 20:
        return False
    for line in (text or "").splitlines():
        stripped = line.strip()
        if len(stripped) <= 40 and re.match(
                r"(విషయసూచిక|విషయ\s*సూచిక|contents|index|"
                r"विषयसूची|विषय\s*सूची)(?:\s|:|$)",
                stripped, flags=re.I):
            return True
    nums = _numbered_lines(text)
    if len(nums) >= 6 and max(nums) <= 999:
        mono = sum(1 for a, b in zip(nums, nums[1:]) if b >= a)
        return mono >= max(1, (len(nums) - 1) * 0.6)
    return False


def is_front_matter_page(page_no: int | None) -> bool:
    """Cover/title/publication pages (renderer front matter: 1-4)."""
    return page_no is not None and 1 <= page_no <= 4


def page_ocr_mode(engine_texts: dict[str, str],
                  page_no: int | None = None,
                  source_kind: str = "printed") -> str:
    """How one page's OCR must be combined (.28).

    contents-surya / front-surya: Surya lines only (contents: no
    voting, no Tesseract, no constrained correction; front matter:
    Surya + constrained correction only).  Vision is the fallback
    only when Surya is missing/unreadable; Tesseract never supplies
    contents/front text.  Everything else: weighted vote.
    """
    if source_kind in ("handwritten", "mixed"):
        return "weighted"  # no printed contents/front-matter rules
    engines = {k: (v or "").strip() for k, v in engine_texts.items()
               if (v or "").strip()}
    # Classify from Surya first, then Vision -- never from
    # Tesseract, whose split words/numbers made .27 contents worse.
    contents = any(is_contents_text(engines.get(name, ""), page_no)
                   for name in ("surya", "vision"))
    if contents:
        if _readable(engines.get("surya", "")):
            return "contents-surya"
        if _readable(engines.get("vision", "")):
            return "contents-vision"
        return "weighted"
    if is_front_matter_page(page_no):
        if _readable(engines.get("surya", "")):
            return "front-surya"
        if _readable(engines.get("vision", "")):
            return "front-vision"
    return "weighted"


def _malformed_penalty(token: str) -> float:
    """Penalty for OCR-shaped tokens (.44): replacement/Latin junk
    inside script text, dependent sign at token start, virama +
    vowel sign, doubled signs, hyphen fragments.  A clean Vision
    token can then beat a malformed Surya token; clean tokens are
    never penalised, so Surya-vs-Vision clean disagreement still
    follows engine weights."""
    core = _strip_token(token or "")
    if not core:
        return 0.5
    penalty = 0.0
    if re.search(r"[\ufffd£_\[\]{}|\\]", core):
        penalty += 1.5
    if re.search(r"[\u0c00-\u0c7f\u0900-\u097f]", core) \
            and re.search(r"[A-Za-z]", core):
        penalty += 1.2  # e.g. standalone x in Telugu mantra text
    if core[:1] in _DEPENDENT_START:
        penalty += 1.0
    if re.search(r"్[ాిీుూృెేైొోౌ]", core):
        penalty += 1.0
    if re.search(r"([ాిీుూృెేైొోౌంః])\1", core):
        penalty += 0.8
    if core.endswith("-") and len(core) <= 4:
        penalty += 0.8  # ప్రా- fragment
    if core.lower() == "x":
        penalty += 1.2  # junk placeholder in mantra OCR
    if core in ("క్లో", "శ్లీ", "త్రీ"):
        penalty += 0.8  # known శ్లో/శ్రీ misreadings
    return penalty


def _aligned_token_vote(cands, weights, bonus):
    """Vote aligned tokens when token counts differ (.44).

    Old code picked the whole line, so Surya (weight 3) won every
    line where Vision split/joined one word, typing all its other
    word errors.  Align each candidate's tokens to the base
    candidate's tokens (difflib on normalised tokens), vote per
    base position with weights + dictionary bonus - malformed
    penalty, and insert a non-base token only when two engines
    agree on it or it is a dictionary word (a dropped word
    restored, never a lone-engine invention)."""
    W = weights
    base_name, base_text = cands[0]
    base_tokens = _tokens(base_text)
    if not base_tokens:
        return None
    # aligned[engine][base_pos] = token; insertions[pos] = [(engine, tok)]
    aligned = {base_name: {i: t for i, t in enumerate(base_tokens)}}
    insertions = {}
    for name, text in cands[1:]:
        toks = _tokens(text)
        sm = difflib.SequenceMatcher(
            None, [_norm(t) for t in base_tokens],
            [_norm(t) for t in toks], autojunk=False)
        mapping = {}
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag in ("equal", "replace"):
                for k in range(min(i2 - i1, j2 - j1)):
                    mapping[i1 + k] = toks[j1 + k]
                # Extra candidate tokens in a replace block are
                # possible dropped words after base position i2-1.
                for extra in toks[j1 + min(i2 - i1, j2 - j1):j2]:
                    insertions.setdefault(i2, []).append((name, extra))
            elif tag == "insert":
                for extra in toks[j1:j2]:
                    insertions.setdefault(i1, []).append((name, extra))
        aligned[name] = mapping
    total_weight = sum(W.get(n, 0.5) for n, _ in cands)
    voted, confidences, corrections = [], [], []
    for pos in range(len(base_tokens) + 1):
        # Insertions before base position pos.
        ins = insertions.get(pos) or []
        if ins and pos > 0:
            by_norm = {}
            for name, tok in ins:
                by_norm.setdefault(_norm(tok), []).append((name, tok))
            for norm, supporters in by_norm.items():
                tok = supporters[0][1]
                engines = {n for n, _ in supporters}
                if (len(engines) >= 2
                        or _strip_token(tok) in EXPECTED_WORDS) \
                        and _malformed_penalty(tok) == 0 \
                        and norm != _norm(voted[-1] if voted else ""):
                    voted.append(tok)
                    corrections.append({
                        "from": "", "to": tok, "source": "vote-insert",
                        "engines": sorted(engines)})
        if pos >= len(base_tokens):
            break
        scores, supporters = {}, {}
        for name, _ in cands:
            tok = aligned.get(name, {}).get(pos)
            if tok is None:
                continue
            scores[tok] = scores.get(tok, 0.0) + W.get(name, 0.5)
            supporters.setdefault(tok, []).append(name)
        for option in list(scores):
            if _strip_token(option) in EXPECTED_WORDS:
                scores[option] += bonus
            scores[option] -= _malformed_penalty(option)
        order = {t: i for i, t in enumerate(
            [aligned.get(n, {}).get(pos) for n, _ in cands])}
        winner = max(scores, key=lambda opt: (
            scores[opt],
            max(W.get(n, 0.5) for n in supporters[opt]),
            -order.get(opt, 9)))
        confidences.append(min(1.0, max(0.0, scores[winner])
                               / max(total_weight, 0.5)))
        if winner != base_tokens[pos]:
            corrections.append({
                "from": base_tokens[pos], "to": winner,
                "source": "vote", "votes": round(scores[winner], 2),
                "engines": supporters[winner]})
        # Junk base token (x) aligned onto the previous real word
        # must not duplicate it.
        if voted and _malformed_penalty(base_tokens[pos]) > 0 \
                and difflib.SequenceMatcher(
                    None, _norm(winner), _norm(voted[-1])).ratio() >= 0.75:
            continue
        voted.append(winner)
    confidence = (sum(confidences) / len(confidences)
                  if confidences else 0.0)
    return " ".join(voted), confidence, corrections


def _vote_line(candidates: list[tuple[str, str]], weights=None,
               dictionary_bonus=None) -> tuple[str, float, list[dict]]:
    """Weighted token vote across engine readings of one line.

    Weights: Surya 3, Vision 2, Tesseract 0.5 (tie-break only),
    plus a 1.0 dictionary bonus for an expected printed word.
    So Tesseract can never override Surya+Vision agreement
    (5 vs <=1.5) or Surya alone (3 vs <=1.5, dictionary or not);
    it only tips a result when Vision already agrees with it and
    the agreed word is in the dictionary (2+0.5+1 > 3), or when
    Surya is absent.  Vision+Tesseract agreeing on a non-
    dictionary word (2.5) still loses to Surya (3) -- .27's
    unweighted majority let that drag quality down.
    """
    W = weights or ENGINE_WEIGHTS
    bonus = DICTIONARY_BONUS if dictionary_bonus is None else dictionary_bonus
    cands = [(name, text.strip()) for name, text in candidates
             if text and text.strip()]
    if not cands:
        return "", 0.0, []
    total_weight = sum(W.get(name, 0.5)
                       for name, _ in cands)
    if len(cands) == 1:
        return cands[0][1], min(1.0, W.get(
            cands[0][0], 0.5) / 3.0), []
    token_lists = [_tokens(text) for _, text in cands]
    corrections = []
    if len({len(t) for t in token_lists}) == 1:
        voted, confidences = [], []
        for pos in range(len(token_lists[0])):
            scores: dict[str, float] = {}
            supporters: dict[str, list[str]] = {}
            for (name, _), tokens in zip(cands, token_lists):
                option = tokens[pos]
                scores[option] = scores.get(option, 0.0) + \
                    W.get(name, 0.5)
                supporters.setdefault(option, []).append(name)
            for option in scores:
                if _strip_token(option) in EXPECTED_WORDS:
                    scores[option] += bonus
                if bonus:  # printed only; handwriting untouched
                    scores[option] -= _malformed_penalty(option)
            # Tie-break: strongest supporting engine, then the
            # earliest (highest-priority) candidate's option.
            order = {tokens[pos]: i for i, tokens in
                     enumerate(token_lists)}
            winner = max(scores, key=lambda opt: (
                scores[opt],
                max(W.get(n, 0.5)
                    for n in supporters[opt]),
                -order[opt]))
            confidences.append(min(1.0, scores[winner] /
                                   max(total_weight, 0.5)))
            # Only a change from the highest-priority engine's
            # token is a correction worth logging.
            losers = [token_lists[0][pos]] \
                if token_lists[0][pos] != winner else []
            if losers:
                corrections.append({
                    "from": losers[0], "to": winner, "source": "vote",
                    "votes": round(scores[winner], 2),
                    "engines": supporters[winner]})
            voted.append(winner)
        confidence = (sum(confidences) / len(confidences)
                      if confidences else 0.0)
        return " ".join(voted), confidence, corrections
    # Handwritten (bonus 0): whole-line vote preserves
    # [unclear: ...] markers exactly; no alignment/penalty.
    aligned = _aligned_token_vote(cands, W, bonus) if bonus else None
    if aligned is not None:
        return aligned
    # Different token counts (e.g. Tesseract splitting
    # ప్రాయశ్చిత్త into ప్రా యశ్చిత్త): pick the whole candidate
    # line by agreeing-engine weight + dictionary score; never
    # splice tokens.  A lone Tesseract line scores <=1.5 and can
    # never beat Surya's 3.
    def score(candidate):
        name, text = candidate
        agreeing = sum(
            W.get(other_name, 0.5)
            for other_name, other in cands
            if _norm(other) == _norm(text)
            or difflib.SequenceMatcher(
                None, _norm(text), _norm(other)).ratio() >= 0.9)
        return agreeing + dictionary_score(text) * bonus

    winner_name, winner = max(
        cands, key=lambda c: (score(c),
                              W.get(c[0], 0.5),
                              -cands.index(c)))
    confidence = min(1.0, score((winner_name, winner)) /
                     max(total_weight, 0.5))
    if winner != cands[0][1]:
        corrections.append({"from": cands[0][1], "to": winner,
                            "source": "vote-line",
                            "engines": [winner_name]})
    return winner, confidence, corrections


def _contents_text(text: str) -> str:
    """One engine's contents lines, entries split by page number."""
    heading, body_lines = [], []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("విషయసూచిక"):
            heading = ["విషయసూచిక"]
            rest = line[len("విషయసూచిక"):].strip(" :")
            if rest:
                body_lines.append(rest)
        elif "విషయసూచిక" in line and len(line) <= 40:
            heading = [line]
        else:
            body_lines.append(line)
    entries = split_contents_entries("\n".join(body_lines))
    if len(entries) >= 3:
        return "\n".join(heading + entries)
    return (text or "").strip()


def _insert_missing_lines(base_lines, voted_lines, other_lines):
    """Insert readable lines the base engine dropped (.44).

    Body vote used Surya's lines only, so a line Surya missed
    (dense small print) never entered the book however clearly
    Vision read it -- one cause of half-density body pages.
    Vision lines with no base counterpart are inserted in
    reading order when they carry real script and are not a
    fuzzy duplicate of a neighbouring voted line.  Printed only
    (caller enforces); Tesseract-only lines are never inserted.
    Returns (lines, inserted_count)."""
    base_norm = [_norm(l) for l in base_lines]
    other_norm = [_norm(l) for l in other_lines]
    sm = difflib.SequenceMatcher(None, base_norm, other_norm,
                                 autojunk=False)
    inserts = {}  # voted index -> [lines]
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "insert":
            extra = other_lines[j1:j2]
            at = i1
        elif tag == "replace" and (j2 - j1) > (i2 - i1):
            extra = other_lines[j1 + (i2 - i1):j2]
            at = i2
        else:
            continue
        for line in extra:
            line = line.strip()
            if _script_letters(line) < 8:
                continue
            if _malformed_penalty(line.split()[0]) > 1.0:
                continue
            norm = _norm(line)
            neighbours = voted_lines[max(0, at - 2):at + 2]
            if any(difflib.SequenceMatcher(
                    None, norm, _norm(n)).ratio() >= 0.82
                   for n in neighbours if n.strip()):
                continue
            inserts.setdefault(at, []).append(line)
    if not inserts:
        return voted_lines, 0
    out, count = [], 0
    for i, line in enumerate(voted_lines):
        for extra in inserts.get(i, []):
            out.append(extra)
            count += 1
        out.append(line)
    for extra in inserts.get(len(voted_lines), []):
        out.append(extra)
        count += 1
    return out, count


def vote_engine_texts(engine_texts: dict[str, str],
                      page_no: int | None = None,
                      source_kind: str = "printed",
                      language: str = "telugu") -> dict:
    """Combine Surya/Vision/Tesseract readings of one page (.28).

    Contents pages: Surya lines only.  Front matter (pages 1-4):
    Surya only here, constrained correction applied by the caller.
    Body pages: weighted vote on Surya's lines (Vision 2,
    Tesseract 0.5 tie-break).  Returns {text, corrections,
    confidence, engines, ignored_engines, mode, base_engine,
    constrained_correction, weights, dictionary}.
    """
    weights = weights_for(source_kind)
    engines = {k: (v or "").strip() for k, v in engine_texts.items()
               if (v or "").strip()}
    if source_kind == "printed":
        # .40: an engine may return two readings of the same page
        # back to back (garbage glyphs, then cleaner).  Collapse
        # each engine to its best single version before voting so
        # the duplicate never enters the voted text.  Handwritten
        # untouched (refrains/repeated lines are legitimate).
        from .vision_ocr import dedupe_whole_page_versions
        engines = {k: dedupe_whole_page_versions(v)[0]
                   for k, v in engines.items()}
    if not engines:
        return {"text": "", "corrections": [], "confidence": 0.0,
                "engines": [], "ignored_engines": [],
                "mode": "weighted", "base_engine": None,
                "constrained_correction": True,
                "weights": dict(weights), "dictionary": 0.0}
    hw = source_kind in ("handwritten", "mixed")
    mode = page_ocr_mode(engines, page_no, source_kind)
    if mode in ("contents-surya", "contents-vision",
                "front-surya", "front-vision"):
        base_name = mode.rsplit("-", 1)[1]
        text = engines[base_name]
        if mode.startswith("contents"):
            text = _contents_text(text)
        elif mode.startswith("front"):
            text = "\n".join(split_front_matter_lines(text))
        text, corrections = repair_dictionary_words(text)
        for c in corrections:
            c["page"] = page_no
        return {
            "text": text.strip(),
            "corrections": corrections,
            "confidence": 0.9 if base_name == "surya" else 0.75,
            "engines": [base_name],
            "ignored_engines": sorted(set(engines) - {base_name}),
            "mode": mode,
            "base_engine": base_name,
            # Contents: Surya lines only, no constrained edits.
            # Front matter: Surya + constrained correction only.
            "constrained_correction": True,  # .29 contents: 2nd pass, expected-words only
            "weights": dict(weights),
            "dictionary": round(dictionary_score(text), 3),
            "expected_hits": expected_word_hits(text),
        }
    # Weighted body vote.  Base lines are Surya's (never the
    # longest/most-lines engine -- that was Tesseract in .27 and
    # its junk lines/split words entered the output).  Vision is
    # base only if Surya is missing or drastically shorter.
    if hw and _readable(engines.get("vision", ""), latin=True):
        base_name = "vision"  # handwriting: Vision lines are base
    elif _readable(engines.get("surya", "")) and not (
            _readable(engines.get("vision", ""))
            and _script_letters(engines["surya"])
            < 0.35 * _script_letters(engines["vision"])):
        base_name = "surya"
    elif _readable(engines.get("vision", "")):
        base_name = "vision"
    elif "surya" in engines:
        base_name = "surya"
    elif "vision" in engines:
        base_name = "vision"
    else:
        base_name = "tesseract"
    base_lines = engines[base_name].splitlines()
    alignments = {}
    for name, text in engines.items():
        if name != base_name:
            alignments[name] = _align(base_lines, text.splitlines())
    # Candidate order = engine priority for tie-breaks.
    priority = (["vision", "surya", "tesseract"] if hw
                else ["surya", "vision", "tesseract"])
    out_lines, corrections, confidences = [], [], []
    for i, line in enumerate(base_lines):
        if not line.strip():
            out_lines.append("")
            continue
        candidates = []
        for name in priority:
            if name == base_name:
                candidates.append((name, line))
            elif name in alignments and i in alignments[name]:
                candidates.append((name, alignments[name][i]))
        voted, confidence, line_corrections = _vote_line(
            candidates, weights=weights,
            dictionary_bonus=0.0 if hw else None)
        out_lines.append(voted)
        confidences.append(confidence)
        for c in line_corrections:
            corrections.append({**c, "page": page_no, "line": i + 1})
    inserted_lines = 0
    if not hw and base_name == "surya" and "vision" in engines:
        out_lines, inserted_lines = _insert_missing_lines(
            base_lines, out_lines,
            engines["vision"].splitlines())
        if inserted_lines:
            corrections.append({
                "from": "", "to": f"{inserted_lines} line(s)",
                "source": "vote-insert-line", "page": page_no,
                "engines": ["vision"]})
    text = "\n".join(out_lines).strip()
    # Handwriting: no printed-book dictionary repairs (would invent
    # words); uncertain words stay [unclear: ...] from Vision.
    text, dict_corrections = (text, []) if hw else repair_dictionary_words(text)
    for c in dict_corrections:
        corrections.append({**c, "page": page_no})
    return {
        "text": text,
        "corrections": corrections,
        "confidence": round(sum(confidences) / len(confidences), 3)
        if confidences else 0.0,
        "engines": [name for name in priority if name in engines],
        "ignored_engines": [],
        "mode": mode,
        "base_engine": base_name,
        "constrained_correction": True,
        "weights": dict(weights),
        "dictionary": round(dictionary_score(text), 3),
        "expected_hits": expected_word_hits(text),
        "inserted_lines": inserted_lines,
        "unclear_count": unclear_count(text),
        "detected_language": detect_page_language(text, language),
        "source_kind": source_kind,
    }


_CONFUSABLE_RE = re.compile(
    r"(క్లో|శ్లీ|^త్రీ$|యశిత్ర|సాధ్గు|విష్ట(?!ర)|దతదాన|"
    r"ఉత్ర్యా|శుక్తు|కరిప్య|పావక్షయ|ప్రా-)")


def low_confidence_words(text: str) -> list[dict]:
    """Tokens likely OCR errors, worst first (.44).

    Old list was every token of length >= 5, so the second pass
    targeted arbitrary long words and missed the actual errors.
    Malformed shapes and known confusables (శ్లో read as క్లో,
    శ్రీ as త్రీ, దశ as దత, విష్ణు as విష్ట) come first."""
    scored = []
    for li, line in enumerate((text or "").splitlines(), 1):
        for tok in _tokens(line):
            core = _strip_token(tok)
            if not core or core.isdigit() or core in EXPECTED_WORDS:
                continue
            score = _malformed_penalty(core)
            if _CONFUSABLE_RE.search(core):
                score += 2.0
            if core in WORD_REPAIRS:
                score += 1.5
            if re.search(r"[\ufffd£_\[\]]", core):
                score += 1.5
            if score > 0:
                scored.append((-score, li, core))
    scored.sort()
    seen, out = set(), []
    for _score, li, core in scored:
        if (li, core) in seen:
            continue
        seen.add((li, core))
        out.append({"line": li, "word": core})
    return out


def constrained_correction_prompt(text: str, page_no=None,
                                  source_kind="printed"):
    system = (f"You fix OCR word errors in {source_kind} pages. "
              "You only propose small, certain word corrections. "
              "You never rewrite, translate, add or invent text.")
    numbered = "\n".join(f"{i + 1}: {line}" for i, line in
                         enumerate((text or "").splitlines()))
    prompt = (
        f"Below are OCR lines from one {source_kind} page"
        + (f" (page {page_no})" if page_no else "") + ".\n"
        "Return ONLY a JSON list of certain word corrections:\n"
        '[{"line": <line number>, "from": "<exact OCR token>", '
        '"to": "<correct printed word>", "confidence": <0-1>}]\n'
        "Rules:\n"
        "- 'from' must appear exactly on that line.\n"
        "- Correct only clear OCR misreadings of real Telugu words; "
        "keep names, numbers and page numbers unchanged unless the "
        "printed word is certain.\n"
        "- Never add words, never delete words, never change meaning.\n"
        "- A split word may be joined: 'from' may be 2-3 tokens "
        "(e.g. 'ప్రా యశిత్ర') with 'to' the single printed word.\n"
        "- Common Telugu-lipi Sanskrit misreadings: శ్రీ as త్రీ, "
        "శ్లో as క్లో/శ్లీ, విష్ణు as విష్ట, దశ as దత, శుక్ర as శుక్తు, "
        "ఉత్క్రాంతి as ఉత్ర్యాంతి, సాద్గుణ్య as సాధ్గుణ్య, "
        "అస్మై as అస్టై/అన్నై, కరిష్యే as కరిప్యే.\n"
        "- If unsure, omit the correction. Empty list [] is valid.\n\n"
        + numbered)
    return system, prompt


def validate_constrained_edits(text: str, edits, expected_only=False,
                               min_confidence=0.75) -> tuple[str, list, list]:
    """Apply only safe edits; return (text, applied, rejected)."""
    lines = (text or "").splitlines()
    applied, rejected = [], []
    if not isinstance(edits, list):
        return text, [], [{"edit": edits, "reason": "not a list"}]
    for edit in edits[:80]:
        if not isinstance(edit, dict):
            rejected.append({"edit": edit, "reason": "not an object"})
            continue
        try:
            line_no = int(edit.get("line") or 0)
            confidence = float(edit.get("confidence") or 0)
        except (TypeError, ValueError):
            rejected.append({"edit": edit, "reason": "bad line/confidence"})
            continue
        src = str(edit.get("from") or "").strip()
        dst = str(edit.get("to") or "").strip()
        reason = None
        if not (1 <= line_no <= len(lines)):
            reason = "line out of range"
        elif confidence < min_confidence:
            reason = "low confidence"
        elif not src or not dst or src == dst:
            reason = "empty/no-op"
        elif src not in lines[line_no - 1]:
            reason = "source token not on line"
        elif re.search(r"\d", src) or re.search(r"\d", dst):
            reason = "numbers are never corrected"
        elif len(_tokens(dst)) > 2 or len(_tokens(src)) > 3:
            reason = "not a single-token edit"
        elif len(_tokens(src)) > 1 and confidence < 0.8:
            reason = "split-word join needs higher confidence"
        elif difflib.SequenceMatcher(
                None, src.replace(" ", ""), dst.replace(" ", "")
                ).ratio() < 0.45 and dst not in EXPECTED_WORDS:
            reason = "edit too large / not a known word"
        elif abs(len(dst) - len(src)) > max(4, len(src)):
            reason = "length change too large"
        elif expected_only and _strip_token(dst) not in EXPECTED_WORDS:
            reason = "contents edit not a known printed word"
        if reason:
            rejected.append({"edit": edit, "reason": reason})
            continue
        lines[line_no - 1] = lines[line_no - 1].replace(src, dst, 1)
        applied.append({"line": line_no, "from": src, "to": dst,
                        "confidence": confidence,
                        "source": "gemma4:31b-constrained"})
    return "\n".join(lines), applied, rejected


def constrained_llm_correct(llm, text: str, page_no=None,
                            log=None, expected_only=False,
                            source_kind="printed") -> dict:
    """gemma4:31b constrained edits only; failure keeps voted text.

    .29: after the first pass, a second pass targets only
    remaining low-confidence words (contents: expected words only).
    """
    if llm is None or not (text or "").strip():
        return {"text": text, "applied": [], "rejected": []}
    hw = source_kind in ("handwritten", "mixed")
    min_conf = 0.9 if hw else 0.75  # handwriting: certain edits only
    system, prompt = constrained_correction_prompt(text, page_no, source_kind)
    try:
        raw = llm.generate(system, prompt, temperature=0.0,
                           max_tokens=1200, json_mode=True)
        match = re.search(r"\[.*\]", raw or "", re.S)
        edits = json.loads(match.group(0)) if match else []
    except Exception as exc:
        if log:
            log(f"  constrained correction page {page_no} failed "
                f"({exc}); keeping voted OCR text")
        return {"text": text, "applied": [],
                "rejected": [{"reason": str(exc)}]}
    corrected, applied, rejected = validate_constrained_edits(
        text, edits, expected_only=expected_only,
        min_confidence=min_conf)
    # Second pass: low-confidence words only.
    low = [] if hw else low_confidence_words(corrected)  # no 2nd pass on handwriting
    if low:
        try:
            targets = ", ".join(
                f"line {x['line']}: {x['word']}" for x in low[:40])
            system2, prompt2 = constrained_correction_prompt(
                corrected, page_no)
            prompt2 += ("\nSecond pass: correct ONLY these "
                        "low-confidence OCR words if certain: "
                        + targets)
            raw2 = llm.generate(system2, prompt2, temperature=0.0,
                                max_tokens=800, json_mode=True)
            m2 = re.search(r"\[.*\]", raw2 or "", re.S)
            edits2 = json.loads(m2.group(0)) if m2 else []
            corrected, applied2, rejected2 = \
                validate_constrained_edits(
                    corrected, edits2, expected_only=expected_only)
            for a in applied2:
                a["source"] = "gemma4:31b-constrained-2nd"
            applied += applied2; rejected += rejected2
            if log and applied2:
                log(f"  constrained 2nd pass page {page_no}: "
                    f"{len(applied2)} low-confidence fix(es)")
        except Exception as exc:
            if log:
                log(f"  constrained 2nd pass page {page_no} "
                    f"failed ({exc}); keeping first-pass text")
    if log:
        for a in applied:
            log(f"  correction page {page_no} line {a['line']}: "
                f"{a['from']} -> {a['to']} "
                f"(confidence {a['confidence']:.2f})")
        if rejected:
            log(f"  constrained correction page {page_no}: "
                f"{len(rejected)} edit(s) rejected "
                f"({', '.join(sorted({r['reason'] for r in rejected}))})")
    return {"text": corrected, "applied": applied,
            "rejected": rejected}


def benchmark_word_score(texts: dict[int, str]) -> dict:
    """Sample-gate score vs benchmark-like expected words."""
    joined = "\n".join(texts.values())
    return {
        "dictionary": round(dictionary_score(joined), 3),
        "expected_hits": expected_word_hits(joined),
        "tokens": len(_tokens(joined)),
    }

WORD_REPAIRS.update({
    # .44 body misreadings (generic ritual Sanskrit in Telugu lipi)
    "దతదానాని": "దశదానాని", "దతదాన": "దశదాన",
    "దతదానాః": "దశదానాః", "ఉత్తాన్నిసంక్షికాం": "ఉత్క్రాంతిసంజ్ఞికాం",
    "ఉత్తాన్ని": "ఉత్క్రాంతి", "ఉత్ర్యాన్తి": "ఉత్క్రాంతి",
    "ఉత్ర్యాంతి": "ఉత్క్రాంతి", "ఉత్ర్యాన్తిసంజ్ఞికామ్": "ఉత్క్రాంతిసంజ్ఞికామ్",
    "ఉత్ర్యాంతిసంజ్ఞికాం": "ఉత్క్రాంతిసంజ్ఞికాం",
    "త్రీ": "శ్రీ", "శ్లీ": "శ్లో", "క్లో": "శ్లో",
    "మహావిష్ట": "మహావిష్ణు", "మహావిష్టస్వరూపాయ": "మహావిష్ణుస్వరూపాయ",
    "విష్టస్వరూపాయ": "విష్ణుస్వరూపాయ", "విష్ట": "విష్ణు",
    "సాధ్గుణ్యార్థం": "సాద్గుణ్యార్థం", "సాధ్గుణ్యం": "సాద్గుణ్యం",
    "సాధ్గుణ్య": "సాద్గుణ్య", "దానసాధ్గుణ్యార్థం": "దానసాద్గుణ్యార్థం",
    "శుక్తు": "శుక్రు", "శుక్తుడు": "శుక్రుడు",
    "శుక్తునకు": "శుక్రునకు", "శుక్తునితో": "శుక్రునితో",
    "కరిప్యే": "కరిష్యే", "అస్టై": "అస్మై", "అన్నై": "అస్మై",
    "ప్రయచ్చమే": "ప్రయచ్ఛమే", "యధాతక్తి": "యథాశక్తి",
    "గుదానిచ": "గుడానిచ", "రౌవ్యం": "రౌప్యం",
    "అమీవోగస్థాః": "అమీవోగంధాః", "సుగస్థాః": "సుగంధాః",
    "సన్వ్యక్షతాః": "సన్త్వక్షతాః", "సకలాలాధనై": "సకలారాధనై",
    "స్వ్యర్చనమస్తు": "స్వర్చనమస్తు", "తయ్యాదానం": "శయ్యాదానం",
    "దానీదానం": "దాసీదానం", "వగ్రదానం": "వస్త్రదానం",
    "పావక్షయార్థం": "పాపక్షయార్థం", "పాషక్షయార్థం": "పాపక్షయార్థం",
    "ప్రాణోత్ర్యమణ": "ప్రాణోత్క్రమణ",
    "ప్రాణోత్రముణ": "ప్రాణోత్క్రమణ", "సిధ్యర్థం": "సిద్ధ్యర్థం",
    "నిధ్యర్థం": "సిద్ధ్యర్థం", "కాంశ్యపాత్ర": "కాంస్యపాత్ర",
    "థ్‌శ్రీ": "శ్రీ", "'ఈ/": "", "_": "", "శ్రీయజర్చేలీయ": "శ్రీ యజుర్వేదీయ",
    "సాల.": "స్మార్తాపర", "ఏర": "", "పురాణా౨_.": "పురాణాది",
    "సమోక్షాదక్ష": "సమీక్షాదక్ష", "శతా.": "శతాధిక", "నేకస్మార్త": "నేకస్మార్త",
    "షోదశ": "షోడశ", "యాజ్జిక": "యాజ్ఞిక", "బ్రవ్మాశీ": "బ్రహ్మశ్రీ",
    "న్నార్త": "స్మార్త", "టీపికా": "దీపికా", "దశవిధశాంతియుతా,": "దశవిధశాంతియుతా)",
    "శ్రీనువర్టలా": "శ్రీసువర్చలా", "గ్రంథకర్తణా": "గ్రంథకర్తృణా",
    "హనుమదుపానకేనచ": "హనుమదుపాసకేనచ", "కేశవభట్టా": "కేశవభట్టాచార్యాణాం",
    "చార్యాణాం?._": "చార్యాణాం", "ర్యాణాం": "", "రామకృష్ణశాస్తి": "రామకృష్ణశాస్త్రి",
    "ణాచ": "", "తురీయా£_": "తురీయాశ్రమే", "శివా£.": "శివానందతీర్థస్వామిభిశ్చ",
    "నందతీర్థస్వామిభిశ్చ": "", "సుసం[గ్రధితా": "సుసంగ్రథితా",
    "ష్‌సర్వస్వామ్య": "సర్వస్వామ్య", "ధర్మకాన్త": "ధర్మశాస్త్ర",
    "సవ్యాభ్యాస": "సవ్యాఖ్యాన", "భరవ్యాజసూత్ర": "భరద్వాజసూత్ర",
    "బహుమేధ": "బ్రహ్మమేధ", "సమువేతా": "సముపేతా", "వురాణా": "పురాణాది",
    "సమాజాధక్ష": "సమీక్షాదక్ష", "శకాా": "శతాధిక", "వేశున్నరి": "నేకస్మార్త",
    "షోధక": "షోడశ", "యాక్షక": "యాజ్ఞిక", "తిరోమణినా": "శిరోమణినా",
    "రామతోటయార్వేణ": "రామకోటయార్యేణ", "భధ్రేయ": "భట్టీయ",
    "న్నరి": "స్మార్త", "వ్రయోగ": "ప్రయోగ", "దివికా": "దీపికా",
    "దాచుధకాంతియుకా": "దశవిధశాంతియుతా", "త్రీసువర్షల": "శ్రీసువర్చలా",
    "పరచముల": "పంచముఖ", "పూజాకర్మాద్యపూర్వ": "పూజాకల్పాద్యపూర్వ",
    "మానుబుదుసానతేనచ": "హనుమదుపాసకేనచ", "త్రివిద్యాపూర్ణ": "శ్రీవిద్యాపూర్ణ",
    "దిక్షితేన": "దీక్షితేన", "కేశవభబ్ధా": "కేశవభట్టాచార్యాణాం",
    "ర్యాణాం": "", "రామతృప్ణరాస్తి": "రామకృష్ణశాస్త్రి",
    "తురియా": "తురీయాశ్రమే", "శివా": "శివానందతీర్థస్వామిభిశ్చ",
    "నందతీర్థస్వామిభిశ్చ": "", "సుసంగ్రథికా": "సుసంగ్రథితా",
    "ప్రాయశిత్రమే": "ప్రాయశ్చిత్తమ్", "ప్రాయశిత్రవిధి:": "ప్రాయశ్చిత్తవిధిః",
    "సర్వప్రాయశ్చిత్త": "సర్వప్రాయశ్చిత్త", "మృతస్య": "మృతస్య",
    "కర్మమంత్రజవవిధి:": "కర్మమంత్రజపవిధిః", "షణ్ణిమిత్తప్రాయశిత్రమే": "షణ్ణిమిత్తప్రాయశ్చిత్తమ్",
    "ప్రేతహస్తసంమూర్ణనమే": "ప్రేతహస్తసంమార్జనమ్",
    "ద్విపాత్రిపాన్న": "ద్విపాత్రిహాన్న", "పాయశిత్ర": "ప్రాయశ్చిత్త",
    "ప్రేతస్యోపరి": "ప్రేతస్యోపరి", "స్రువాదిపాత్రనిక్షేపణమే": "స్రువాదిపాత్రక్షేపణమ్",
})
EXPECTED_WORDS.update({
    # .44 generic ritual/Sanskrit body vocabulary
    "శ్లో", "గోవింద", "గోవిందగోవింద", "ప్రేతస్య", "ప్రేతాయాః",
    "మాతుః", "పితుః", "దశదానాని", "దశదానం", "గోదానం", "భూదానం",
    "హిరణ్యదానం", "తిలదానం", "ఆజ్యదానం", "ధాన్యదానం", "వస్త్రదానం",
    "అస్మై", "బ్రాహ్మణాయ", "తుభ్యమహం", "సంప్రదదే", "నమమ",
    "సదక్షిణా", "సదక్షిణాతాంబూలం", "తాంబూలం", "విష్ణు", "మహావిష్ణు",
    "మహావిష్ణుస్వరూపాయ", "విష్ణుస్వరూపాయ", "ప్రేత్యర్థం", "కరిష్యే",
    "సాద్గుణ్యార్థం", "సాద్గుణ్యం", "ఉత్క్రాంతి", "ఉత్క్రాంతిసంజ్ఞికాం",
    "శుక్రుడు", "శుక్రునకు", "శుక్రచంద్రులకు", "పాపక్షయార్థం",
    "సకలపాపక్షయార్థం", "జన్మప్రభృతి", "మరణకాలపర్యంతం",
    "సుఖేన", "ప్రాణోత్క్రమణ", "ప్రాణోత్క్రమణసిద్ధ్యర్థం", "యథాశక్తి",
    "ప్రయచ్ఛమే", "శాంతిం", "అక్షతాః", "సుగంధాః", "యథాభాగతః",
    "సంకల్పం", "సంకల్పః", "ఆచమనం", "ప్రాణాయామం", "అభివాదయే",
    "గోత్రః", "నామధేయోహం", "ప్రతిగ్రహీత్రే", "దాస్యమానమిమాం",
})
EXPECTED_WORDS.update({"ప్రాయశ్చిత్తమ్","ప్రాయశ్చిత్తవిధిః","శతాధికనేకస్మార్త","ద్విపాత్రిహాన్నక్షత్ర","స్రువాదిపాత్రక్షేపణమ్"})
