"""Sandhya sample truncation: pages 1-5 vs body pages 5-9."""
import unittest

from telugu_book.pipeline import _completeness_audit
from telugu_book.prose_text import (archive_alignment_warning,
                                    normalize_om_misreads)
from telugu_book.segmentation import segment_pages

LEAVES = {
    1: "614 ENI श्रीपरमात्मने न्मः",
    2: "",
    3: "र Ta डर: oo oF Sate eg Da aa Ae ee MEA ०१४ Be Ms Pe 229200",
    4: ("प्रकाशक--गोबिन्द्भवन-कार्यालय, गीताप्रेस, गोरखपुर\n"
        "सं० २०५८ पचासवाँ संस्करण १०,०००\nमूल्य--एक रुपया पचास पैसे\n"
        "मुद्रक--गीताप्रेस, गोरखपुर--२७३००५ फोन : (०५५९) ३३४७२९"),
    5: ("श्रीपरमात्मने नम: अथ संध्या\n\n"
        "प्रातःकाल और मध्याह्न-संध्याके समय पूर्वकी ओर तथा सायंकालकी "
        "संध्याके समय पश्चिमकी ओर मुख करके शुद्ध आसनपर बैठ तिलक करे।\n\n"
        "नीचे लिखा मन्त्र पढ़कर शरीरपर जल छिड़के। 3* अपवित्र: पवित्रो "
        "वा सर्वावस्थां गतोऽपि वा यः स्मरेत् पुण्डरीकाक्षं स "
        "बाह्याभ्यन्तरः शुचिः ॥\n\n"
        "दाहिने हाथमें जल लेकर यह संकल्प पढ़े; संवत्सर, मास, तिथि, "
        "वार, गोत्र तथा अपना नाम उच्चारण करे। ॐ तत्सदद्यैतस्य ब्रह्मणो "
        "द्वितीयपरार्धे श्रीश्वेतवाराहकल्पे जम्बूद्वीपे भरतखण्डे "
        "कलियुगे कलिप्रथमचरणे अमुकसंवत्सरे अमुकमासे अमुकपक्षे"),
    6: ("अमुकगोत्रोत्पन्नोऽमुकशर्माहं प्रातःसंध्योपासन कर्म करिष्ये॥\n\n"
        "नीचे लिखा विनियोग पढ़कर पृथ्वीपर जल छोड़े। पृथ्वीति मन्त्रस्य "
        "मेरूपृष्ठ ऋषिः सुतलं छन्दः कूर्मो देवता आसने विनियोगः ॥\n\n"
        "नीचे लिखे मन्त्रको पढ़कर आसनपर जल छिड़के। ॐ पृथ्वि त्वया धृता "
        "लोका देवि त्वं विष्णुना धृता। त्वं च धारय मां देवि पवित्रं "
        "कुरू चासनम्॥\n\n"
        "फिर बायें हाथमें बहुत-सी कुशा लेकर दाहिने हाथमें तीन कुशा "
        "लेकर पवित्री धारण करे, इसके बाद ॐ के साथ गायत्री-मन्त्र "
        "पढ़कर चोटी बाँध ले और ईशानकोणकी ओर मुख करके आचमन करे।"),
    7: ("ऋतं च सत्यं चाभीद्धात्तपसोऽध्यजायत। ततो रात्र्यजायत। ततः "
        "समुद्रो अर्णवः। समुद्रादर्णवादधि संवत्सरो अजायत॥\n\n"
        "अहोरात्राणि विदधद् विश्वस्य मिषतो वशी। सूर्याचन्द्रमसौ धाता "
        "यथापूर्वमकल्पयत्। दिवं च पृथिवीं चान्तरिक्षमथो स्वः ॥\n\n"
        "तदनन्तर ॐ के साथ गायत्री-मन्त्र पढ़कर रक्षाके लिये अपने "
        "चारों ओर जल छिड़के। नीचे लिखे एक-एक विनियोगको पढ़कर "
        "पृथ्वीपर जल छोड़ता जाय अर्थात् चार विनियोगोंके लिये चार "
        "बार जल छोड़े। ॐकारस्य ब्रह्म ऋषिर्गायत्री छन्दोऽग्निर्देवता "
        "शुक्लो वर्णः सर्वकर्मारम्भे विनियोगः ॥"),
    8: ("फिर आंखें बंद करके नीचे लिखे मन्त्रसे तीन बार प्राणायाम "
        "करे। पहले अंगूठेसे दाहिना नथुना बंदकर बायें नथुनेसे वायुको "
        "अंदर खींचे और ऐसा करते हुए नाभिदेशमें विष्णुका ध्यान करे।\n\n"
        "(प्रातःकालका विनियोग और मन्त्र) नीचे लिखा विनियोग पढ़कर "
        "पृथ्वीपर जल छोड़ दे। सूर्यश्च मेति ब्रह्मा ऋषिः प्रकृतिश्छन्दः "
        "सूर्यो देवता अपामुपस्पर्शने विनियोगः ॥"),
    9: ("नीचे लिखे मन्त्रको पढ़कर आचमन करे। ॐ सूर्यश्च मा मन्युश्च "
        "मन्युपतयश्च मन्युकृतेभ्यः पापेभ्यो रक्षन्ताम्। यद्रात्र्या "
        "पापमकार्षं मनसा वाचा हस्ताभ्यां पद्भ्यामुदरेण शिश्ना "
        "रात्रिस्तदवलुम्पतु॥\n\n"
        "(मध्याह्नका विनियोग और मन्त्र) नीचे लिखा विनियोग पढ़कर "
        "पृथ्वीपर जल छोड़ दे। आपः पुनन्त्विति विष्णुर्ऋषिरनुष्टुप् "
        "छन्द आपो देवता अपामुपस्पर्शने विनियोगः ॥"),
}


def seg(first, last):
    stats = {}
    chapters, verses = segment_pages(
        [(i, LEAVES[i]) for i in range(first, last + 1)],
        "hindi", stats=stats)
    return chapters, verses, stats


class SandhyaTruncationTests(unittest.TestCase):
    def test_pages_1_5_front_matter_excluded_not_unreadable(self):
        _, verses, stats = seg(1, 5)
        self.assertEqual(sum(v.is_unreadable for v in verses), 0)
        self.assertTrue(all(v.source_page == 5 for v in verses))
        self.assertEqual([e["page"] for e in stats["excluded_pages"]], [4])
        self.assertGreaterEqual(len(stats["excluded_paragraphs"]), 1)
        audit = _completeness_audit([1, 2, 3, 4, 5], 20, verses, stats,
                                    segmented_total=len(verses),
                                    sample_mode=True)
        self.assertEqual(audit["verdict"], "warn")
        self.assertTrue(any("front matter" in w
                            for w in audit["warnings"]))

    def test_pages_5_9_many_paragraphs_no_truncation(self):
        _, verses, stats = seg(5, 9)
        self.assertGreaterEqual(len(verses), 12)
        self.assertEqual(sum(v.is_unreadable for v in verses), 0)
        text = "\n".join(v.source_text for v in verses)
        for needle in ("विनियोग", "प्राणायाम", "सूर्यश्च मा मन्युश्च",
                       "आपः पुनन्त्विति"):
            self.assertIn(needle, text)
        self.assertNotIn("3*", text)
        audit = _completeness_audit([5, 6, 7, 8, 9], 20, verses, stats,
                                    segmented_total=len(verses))
        self.assertEqual(audit["verdict"], "pass", audit["warnings"])
        self.assertEqual(audit["body_pages"], [5, 6, 7, 8, 9])

    def test_om_3_star_and_cap_warning(self):
        self.assertEqual(normalize_om_misreads("3* अपवित्रः पवित्रो वा"),
                         "ॐ अपवित्रः पवित्रो वा")
        self.assertEqual(normalize_om_misreads("price 3* apples"),
                         "price 3* apples")
        _, verses, stats = seg(5, 9)
        audit = _completeness_audit([5, 6, 7, 8, 9], 20, verses[:7],
                                    stats, segmented_total=len(verses),
                                    max_verses=7)
        self.assertEqual(audit["cap_dropped"], len(verses) - 7)
        self.assertTrue(any("cap" in w for w in audit["warnings"]))

    def test_archive_alignment_warning(self):
        pages = [LEAVES[i] for i in range(1, 10)]
        self.assertIsNone(archive_alignment_warning(LEAVES[6], pages, 6))
        self.assertEqual(archive_alignment_warning(LEAVES[6], pages, 5), 6)


if __name__ == "__main__":
    unittest.main()
