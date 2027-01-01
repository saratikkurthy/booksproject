import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.book_design import (
    ALLOWED_FONTS,
    DEVANAGARI_FONTS,
    FRONT_BACK_SECTIONS,
    HEADER_FOOTER_STYLES,
    IMAGE_STATUSES,
    LAYOUT_TEMPLATES,
    TELUGU_FONTS,
    apply_design_to_config,
    approve_image,
    cover_design,
    default_design,
    design_css_preview,
    design_to_config_overrides,
    docx_color,
    front_back_matter,
    get_template,
    header_footer_spec,
    image_gallery,
    list_templates,
    mark_regenerate,
    normalize_color,
    reject_image,
    replace_image,
    toc_options,
    validate_design,
    validate_font,
    validate_front_back_matter,
    validate_toc_options,
)
from telugu_book.config import Config


def assert_jsonable(test, value):
    test.assertEqual(json.loads(json.dumps(value, ensure_ascii=False)), value)


class TemplateTests(unittest.TestCase):
    def test_four_templates_with_required_parts(self):
        self.assertEqual(
            set(LAYOUT_TEMPLATES),
            {"classic", "minimal", "temple", "scholarly"})
        for name, template in LAYOUT_TEMPLATES.items():
            with self.subTest(template=name):
                for key in ("label", "description", "page", "colors",
                            "fonts", "font_sizes", "margins_cm",
                            "line_spacing", "header_footer", "cover"):
                    self.assertIn(key, template)
                self.assertEqual(template["page"]["size"], "A4")
                self.assertEqual(template["page"]["width_cm"], 21.0)
                self.assertEqual(template["page"]["height_cm"], 29.7)
                for color in template["colors"].values():
                    self.assertEqual(normalize_color(color), color)
                self.assertIn(template["fonts"]["telugu"], TELUGU_FONTS)
                self.assertIn(template["fonts"]["devanagari"],
                              DEVANAGARI_FONTS)
                self.assertIn(template["header_footer"]["style"],
                              HEADER_FOOTER_STYLES)
                assert_jsonable(self, template)

    def test_classic_matches_current_docx_book_look(self):
        # Values copied from docx_book.build_docx: navy/gold cover,
        # brown headings, A4, 1.9/1.8 cm margins, Noto Serif fonts.
        classic = LAYOUT_TEMPLATES["classic"]
        self.assertEqual(classic["colors"]["cover_background"], "#0B3556")
        self.assertEqual(classic["colors"]["border"], "#D9A441")
        self.assertEqual(classic["colors"]["cover_accent"], "#F6C453")
        self.assertEqual(classic["colors"]["cover_text"], "#FFF7E6")
        self.assertEqual(classic["colors"]["heading"], "#6B3410")
        self.assertEqual(classic["fonts"]["telugu"], "Noto Serif Telugu")
        self.assertEqual(classic["fonts"]["devanagari"],
                         "Noto Serif Devanagari")
        self.assertEqual(classic["margins_cm"]["top"], 1.9)
        self.assertEqual(classic["margins_cm"]["left"], 1.8)
        self.assertEqual(classic["font_sizes"]["body_pt"], 12)
        self.assertEqual(classic["font_sizes"]["cover_title_pt"], 34)
        self.assertEqual(classic["line_spacing"], 1.55)
        self.assertTrue(
            classic["header_footer"]["different_first_page"])

    def test_templates_are_visually_distinct(self):
        covers = {t["colors"]["cover_background"]
                  for t in LAYOUT_TEMPLATES.values()}
        self.assertEqual(len(covers), 4)
        self.assertEqual(
            LAYOUT_TEMPLATES["temple"]["colors"]["cover_background"],
            "#5C1A1B")
        self.assertEqual(LAYOUT_TEMPLATES["minimal"]["fonts"]["telugu"],
                         "Noto Sans Telugu")
        self.assertEqual(
            LAYOUT_TEMPLATES["scholarly"]["header_footer"]["style"],
            "chapter_and_page")

    def test_get_template_returns_safe_copy_and_aliases(self):
        template = get_template("temple-maroon")
        self.assertEqual(template["id"], "temple")
        template["colors"]["primary"] = "#000000"
        self.assertNotEqual(
            LAYOUT_TEMPLATES["temple"]["colors"]["primary"], "#000000")
        self.assertEqual(get_template("navy/gold")["id"], "classic")
        self.assertEqual(get_template()["id"], "classic")
        self.assertEqual([t["id"] for t in list_templates()],
                         list(LAYOUT_TEMPLATES))
        with self.assertRaises(ValueError):
            get_template("neon")


class ColorAndFontTests(unittest.TestCase):
    def test_normalize_color(self):
        self.assertEqual(normalize_color("#0b3556"), "#0B3556")
        self.assertEqual(normalize_color(" d9a441 "), "#D9A441")
        self.assertEqual(docx_color("#0B3556"), "0B3556")

    def test_unsafe_colors_rejected(self):
        for bad in ("red", "#FFF", "#0B3556FF", "rgb(1,2,3)",
                    "url(evil)", "#0B3556; background:url(x)", "",
                    None, 0x0B3556, "#GGGGGG"):
            with self.subTest(color=bad):
                with self.assertRaises(ValueError):
                    normalize_color(bad)

    def test_font_whitelist(self):
        self.assertEqual(validate_font("noto  serif telugu"),
                         "Noto Serif Telugu")
        self.assertIn("Kohinoor Telugu", ALLOWED_FONTS)
        for bad in ("Comic Sans MS", "Arial", "Noto Serif Telugu'; }",
                    "", None, 12):
            with self.subTest(font=bad):
                with self.assertRaises(ValueError):
                    validate_font(bad)

    def test_script_specific_font_slots(self):
        # A Devanagari font cannot be the Telugu body font and vice versa.
        with self.assertRaises(ValueError):
            validate_design({"fonts": {"telugu": "Noto Serif Devanagari"}})
        with self.assertRaises(ValueError):
            validate_design({"fonts": {"devanagari": "Noto Serif Telugu"}})


class ValidateDesignTests(unittest.TestCase):
    def test_empty_design_is_classic_default(self):
        for design in (None, {}, "classic"):
            validated = validate_design(design)
            self.assertEqual(validated["template"], "classic")
            self.assertEqual(validated["colors"]["cover_background"],
                             "#0B3556")
            self.assertEqual(validated["page"]["size"], "A4")
            assert_jsonable(self, validated)

    def test_template_rebases_defaults(self):
        validated = validate_design({"template": "temple"})
        self.assertEqual(validated["label"], "Temple maroon")
        self.assertEqual(validated["colors"]["heading"], "#5C1A1B")
        self.assertEqual(validated["header_footer"]["style"],
                         "title_and_page")
        self.assertEqual(default_design("minimal")["fonts"]["body"],
                         "Noto Sans Telugu")

    def test_partial_overrides_merge(self):
        validated = validate_design({
            "template": "minimal",
            "colors": {"accent": "#123abc", "cover_bg": "112233"},
            "margins_cm": {"left": "2.5"},
            "font_sizes": {"body_pt": 13},
            "line_spacing": 1.7,
            "title": "  వరుణ   పురాణం ",
            "author": "Sarat",
        })
        self.assertEqual(validated["colors"]["accent"], "#123ABC")
        self.assertEqual(validated["colors"]["cover_background"], "#112233")
        # Untouched minimal defaults survive.
        self.assertEqual(validated["colors"]["heading"], "#263238")
        self.assertEqual(validated["margins_cm"]["left"], 2.5)
        self.assertEqual(validated["margins_cm"]["top"], 2.2)
        self.assertEqual(validated["font_sizes"]["body_pt"], 13)
        self.assertEqual(validated["font_sizes"]["heading1_pt"], 16)
        self.assertEqual(validated["cover"]["title"], "వరుణ పురాణం")
        self.assertEqual(validated["cover"]["author"], "Sarat")

    def test_single_font_drives_heading_body_cover(self):
        validated = validate_design({"font": "Noto Sans Telugu"})
        self.assertEqual(validated["fonts"]["telugu"], "Noto Sans Telugu")
        self.assertEqual(validated["fonts"]["heading"], "Noto Sans Telugu")
        self.assertEqual(validated["fonts"]["cover"], "Noto Sans Telugu")
        self.assertEqual(validated["fonts"]["devanagari"],
                         "Noto Serif Devanagari")
        explicit = validate_design({"fonts": {
            "telugu_font": "Noto Sans Telugu",
            "cover_font": "Tiro Telugu"}})
        self.assertEqual(explicit["fonts"]["body"], "Noto Sans Telugu")
        self.assertEqual(explicit["fonts"]["cover"], "Tiro Telugu")

    def test_round_trip_and_input_not_mutated(self):
        design = {"template": "scholarly",
                  "colors": {"primary": "#101010"},
                  "toc": {"levels": 2},
                  "front_back_matter": {"preface": {"enabled": True,
                                                    "text": "ముందుమాట."}}}
        original = copy.deepcopy(design)
        validated = validate_design(design)
        self.assertEqual(design, original)
        self.assertEqual(validate_design(validated), validated)
        validated["colors"]["primary"] = "#FFFFFF"
        self.assertNotEqual(
            LAYOUT_TEMPLATES["scholarly"]["colors"]["primary"], "#FFFFFF")

    def test_invalid_designs_rejected(self):
        bad_designs = [
            {"template": "neon"},
            {"colours": {}},                       # unknown key / typo
            {"colors": {"primary": "navy"}},
            {"colors": {"sparkle": "#FFFFFF"}},
            {"fonts": {"body": "Arial"}},
            {"margins_cm": {"left": 0.1}},
            {"margins_cm": {"left": 4, "right": 4, "top": 4, "bottom": 4,
                            "header": 9}},
            {"font_sizes": {"body_pt": 40}},
            {"font_sizes": {"body_pt": True}},
            {"line_spacing": 3},
            {"page": {"size": "A5"}},
            {"header_footer": {"style": "fancy"}},
            {"header_footer": {"page_number_position": "middle"}},
            {"cover": {"border_style": "groove"}},
            {"title": "x" * 301},
            {"title": 42},
            [],
            42,
        ]
        for design in bad_designs:
            with self.subTest(design=design):
                with self.assertRaises(ValueError):
                    validate_design(design)

    def test_margin_range(self):
        validated = validate_design(
            {"margins_cm": {"left": 4.0, "right": 4.0}})
        self.assertEqual(validated["margins_cm"]["left"], 4.0)
        # A single number sets all four page margins.
        uniform = validate_design({"margins": 2.0})
        self.assertEqual(
            [uniform["margins_cm"][side]
             for side in ("top", "bottom", "left", "right")],
            [2, 2, 2, 2])
        with self.assertRaises(ValueError):
            validate_design({"margins_cm": {"left": 4.1}})

    def test_header_footer_style_none_turns_off_page_numbers(self):
        validated = validate_design({"header_footer_style": "none"})
        self.assertEqual(validated["header_footer"]["style"], "none")
        self.assertFalse(validated["header_footer"]["show_page_numbers"])
        explicit = validate_design({"header_footer": {
            "style": "none", "show_page_numbers": True}})
        self.assertTrue(explicit["header_footer"]["show_page_numbers"])

    def test_design_css_preview_is_safe(self):
        css = design_css_preview({"template": "temple",
                                  "title": "</style><script>x</script>"})
        self.assertIn("--book-primary:#5C1A1B", css)
        self.assertIn("Noto Serif Telugu", css)
        self.assertNotIn("script", css)


class CoverDesignTests(unittest.TestCase):
    def test_default_cover_spec_and_css(self):
        cover = cover_design("వరుణ పురాణం", "ఉపపురాణం", "Sarat")
        self.assertEqual(cover["title"], "వరుణ పురాణం")
        self.assertEqual(cover["author"], "Sarat")
        self.assertEqual(cover["colors"]["background"], "#0B3556")
        self.assertEqual(cover["colors"]["accent"], "#F6C453")
        self.assertEqual(cover["font"], "Noto Serif Telugu")
        self.assertEqual(cover["font_sizes"]["title_pt"], 34)
        self.assertEqual(cover["border"]["style"], "double")
        self.assertEqual(cover["css"], cover["css_preview"])
        self.assertIn("background:#0B3556", cover["css"])
        self.assertIn("aspect-ratio:210/297", cover["css"])
        assert_jsonable(self, cover)

    def test_blank_title_falls_back(self):
        self.assertEqual(cover_design()["title"], "Telugu Book")
        self.assertEqual(cover_design("  \n ")["title"], "Telugu Book")

    def test_colors_and_font_overrides(self):
        cover = cover_design("T", colors={"background": "#5c1a1b",
                                          "text": "#fff3d6"},
                             font="tiro telugu", template="minimal")
        self.assertEqual(cover["colors"]["background"], "#5C1A1B")
        self.assertEqual(cover["colors"]["text"], "#FFF3D6")
        # Untouched colours still come from the minimal template.
        self.assertEqual(cover["colors"]["border"], "#CFD8DC")
        self.assertEqual(cover["font"], "Tiro Telugu")
        single = cover_design("T", colors="#123456")
        self.assertEqual(single["colors"]["background"], "#123456")

    def test_design_dict_supplies_cover_defaults(self):
        design = {"template": "temple", "title": "గీత", "author": "A"}
        cover = cover_design(design=design)
        self.assertEqual(cover["title"], "గీత")
        self.assertEqual(cover["colors"]["background"], "#5C1A1B")
        # Explicit arguments win over the design.
        self.assertEqual(cover_design("Other", design=design)["title"],
                         "Other")

    def test_cover_text_never_reaches_css(self):
        cover = cover_design("</style><script>alert(1)</script>")
        self.assertNotIn("script", cover["css"])
        self.assertNotIn("<", cover["css"].split("{")[0])

    def test_invalid_cover_inputs_rejected(self):
        with self.assertRaises(ValueError):
            cover_design("T", colors={"background": "maroon"})
        with self.assertRaises(ValueError):
            cover_design("T", font="Papyrus")
        with self.assertRaises(ValueError):
            cover_design("x" * 301)


class TocAndMatterTests(unittest.TestCase):
    def test_toc_defaults_match_current_book(self):
        toc = toc_options()
        self.assertTrue(toc["enabled"])
        self.assertEqual(toc["title"], "విషయ సూచిక")
        self.assertTrue(toc["show_page_numbers"])
        self.assertTrue(toc["show_verse_counts"])
        self.assertTrue(toc["hyperlink"])
        self.assertEqual(toc["levels"], 1)
        self.assertEqual(toc["leader"], "dots")
        assert_jsonable(self, toc)

    def test_toc_overrides_aliases_and_round_trip(self):
        toc = toc_options({"page_numbers": False, "levels": "2",
                           "leader": "none"}, show_counts=False)
        self.assertFalse(toc["show_page_numbers"])
        self.assertFalse(toc["show_verse_counts"])
        self.assertEqual(toc["levels"], 2)
        self.assertEqual(validate_toc_options(toc), toc)
        self.assertFalse(toc_options(False)["enabled"])
        for bad in ({"levels": 0}, {"levels": 4}, {"leader": "stars"},
                    {"enabled": "maybe"}, {"depth": 2}):
            with self.subTest(toc=bad):
                with self.assertRaises(ValueError):
                    toc_options(bad)

    def test_front_back_matter_defaults(self):
        matter = front_back_matter()
        self.assertEqual(matter["order"], list(FRONT_BACK_SECTIONS))
        self.assertEqual(matter["enabled_sections"],
                         ["introduction", "glossary"])
        self.assertEqual(matter["introduction"]["position"], "front")
        self.assertEqual(matter["bibliography"]["position"], "back")
        self.assertEqual(matter["introduction"]["source"], "generated")
        self.assertFalse(matter["dedication"]["enabled"])
        assert_jsonable(self, matter)

    def test_front_back_matter_editor_forms(self):
        matter = front_back_matter({
            "dedication": "గురువు గారికి అంకితం.",
            "preface": {"enabled": True, "title": "నా మాట",
                        "text": "మొదటి పేరా.\n\nరెండో పేరా."},
            "show_index": True,
            "bibliography_text": "గ్రంథం 1\nగ్రంథం 2",
            "introduction": False,
        })
        # Bare custom text turns its section on.
        self.assertTrue(matter["dedication"]["enabled"])
        self.assertEqual(matter["dedication"]["source"], "custom")
        self.assertEqual(matter["preface"]["title"], "నా మాట")
        self.assertIn("\n\n", matter["preface"]["text"])
        self.assertTrue(matter["index"]["enabled"])
        self.assertEqual(matter["index"]["source"], "generated")
        self.assertEqual(matter["bibliography"]["source"], "custom")
        self.assertFalse(matter["introduction"]["enabled"])
        self.assertEqual(matter["enabled_sections"],
                         ["dedication", "preface", "bibliography",
                          "index", "glossary"])

    def test_front_back_matter_bool_strings_and_kept_text(self):
        matter = front_back_matter({"preface": "true",
                                    "introduction": "false"})
        self.assertTrue(matter["preface"]["enabled"])
        self.assertEqual(matter["preface"]["text"], "")
        self.assertFalse(matter["introduction"]["enabled"])
        # Explicitly off + custom text: text is kept, section stays off.
        kept = front_back_matter({"show_preface": False,
                                  "preface_text": "ముందుమాట."})
        self.assertFalse(kept["preface"]["enabled"])
        self.assertEqual(kept["preface"]["text"], "ముందుమాట.")

    def test_front_back_matter_round_trip(self):
        matter = front_back_matter({"preface": True})
        self.assertEqual(validate_front_back_matter(matter), matter)
        self.assertEqual(
            front_back_matter({"sections": {"preface": True}}), matter)

    def test_front_back_matter_rejects_bad_input(self):
        for bad in ({"appendix": True},
                    {"preface": {"enabled": True, "html": "<b>x</b>"}},
                    {"preface": {"text": "x" * 20001}},
                    {"index": {"enabled": "perhaps"}},
                    []):
            with self.subTest(matter=bad):
                with self.assertRaises(ValueError):
                    front_back_matter(bad)

    def test_design_embeds_toc_and_matter(self):
        validated = validate_design({
            "toc": {"enabled": False},
            "front_matter": {"dedication": True},
            "back_matter": {"index": True, "glossary": False},
        })
        self.assertFalse(validated["toc"]["enabled"])
        self.assertTrue(validated["front_back_matter"]["dedication"]
                        ["enabled"])
        self.assertTrue(validated["front_back_matter"]["index"]["enabled"])
        self.assertFalse(validated["front_back_matter"]["glossary"]
                         ["enabled"])


class HeaderFooterTests(unittest.TestCase):
    def test_page_only_is_current_default(self):
        spec = header_footer_spec()
        self.assertEqual(spec["style"], "page_only")
        self.assertFalse(spec["header"]["show"])
        self.assertEqual(spec["footer"]["center"], "{page}")
        self.assertTrue(spec["page_number"]["show"])
        self.assertEqual(spec["page_number"]["field"], "PAGE")
        self.assertTrue(spec["different_first_page"])
        self.assertFalse(spec["show_on_cover"])
        assert_jsonable(self, spec)

    def test_title_and_chapter_styles(self):
        spec = header_footer_spec("title-and-page", "వరుణ పురాణం")
        self.assertEqual(spec["style"], "title_and_page")
        self.assertEqual(spec["header"]["center"], "వరుణ పురాణం")
        placeholder = header_footer_spec("chapter_and_page")
        self.assertEqual(placeholder["header"]["left"], "{chapter}")
        self.assertEqual(placeholder["header"]["right"], "{title}")
        named = header_footer_spec("scholarly", "గీత", "మొదటి అధ్యాయం")
        self.assertEqual(named["header"]["left"], "మొదటి అధ్యాయం")
        self.assertEqual(named["header"]["right"], "గీత")

    def test_none_and_page_number_overrides(self):
        spec = header_footer_spec("none", "గీత")
        self.assertFalse(spec["header"]["show"])
        self.assertFalse(spec["footer"]["show"])
        self.assertFalse(spec["page_number"]["show"])
        forced = header_footer_spec("none", show_page_numbers=True,
                                    page_number_position="right")
        self.assertEqual(forced["footer"]["right"], "{page}")
        suppressed = header_footer_spec("title_and_page", "గీత",
                                        show_page_numbers=False)
        self.assertTrue(suppressed["header"]["show"])
        self.assertFalse(suppressed["footer"]["show"])

    def test_template_dict_input_and_validation(self):
        spec = header_footer_spec(
            LAYOUT_TEMPLATES["scholarly"]["header_footer"], "గీత")
        self.assertEqual(spec["style"], "chapter_and_page")
        with self.assertRaises(ValueError):
            header_footer_spec("fancy")
        with self.assertRaises(ValueError):
            header_footer_spec("page_only", page_number_position="middle")
        # Newlines/control characters cannot smuggle extra header lines.
        spec = header_footer_spec("title_and_page", "గీత\nరహస్యం")
        self.assertEqual(spec["header"]["center"], "గీత రహస్యం")


def sample_images():
    return [
        {"id": "cover", "path": "images/cover.png", "kind": "cover",
         "caption": "Cover art", "status": "pending"},
        {"id": "v000012", "path": "images/scene-12.png", "kind": "scene",
         "verse_id": "v000012", "caption": "వరుణుడు"},
        {"path": "images/scene-24.png", "status": "approved"},
    ]


class ImageGalleryTests(unittest.TestCase):
    def test_gallery_normalises_and_counts(self):
        gallery = image_gallery(sample_images())
        self.assertEqual(gallery["counts"],
                         {"pending": 2, "approved": 1, "rejected": 0,
                          "regenerate": 0, "total": 3})
        self.assertFalse(gallery["all_approved"])
        self.assertEqual(gallery["needs_attention"], 2)
        third = gallery["images"][2]
        self.assertEqual(third["id"], "image-3")
        self.assertTrue(third["approved"])
        self.assertFalse(third["needs_regeneration"])
        assert_jsonable(self, gallery)
        # Round-trip through the gallery dict.
        self.assertEqual(image_gallery(gallery), gallery)

    def test_empty_gallery(self):
        gallery = image_gallery()
        self.assertEqual(gallery["counts"]["total"], 0)
        self.assertFalse(gallery["all_approved"])
        self.assertEqual(image_gallery([])["images"], [])

    def test_string_paths_and_status_aliases(self):
        gallery = image_gallery(["a.png",
                                 {"path": "b.png", "status": "accepted"},
                                 {"path": "c.png",
                                  "status": "needs_regeneration"}])
        self.assertEqual([i["status"] for i in gallery["images"]],
                         ["pending", "approved", "regenerate"])
        self.assertTrue(gallery["images"][2]["needs_regeneration"])

    def test_approve_reject_regenerate_transitions_are_pure(self):
        images = sample_images()
        original = copy.deepcopy(images)

        approved = approve_image(images, "cover")
        self.assertEqual(approved[0]["status"], "approved")
        self.assertTrue(approved[0]["approved"])
        self.assertEqual(images, original)

        rejected = reject_image(approved, "cover")
        self.assertEqual(rejected[0]["status"], "rejected")
        self.assertFalse(rejected[0]["approved"])
        self.assertEqual(approved[0]["status"], "approved")

        queued = mark_regenerate(rejected, "cover",
                                 prompt="more gold, no text")
        self.assertEqual(queued[0]["status"], "regenerate")
        self.assertTrue(queued[0]["needs_regeneration"])
        self.assertEqual(queued[0]["prompt"], "more gold, no text")

        # Approving a queued image cancels the regeneration.
        reapproved = approve_image(queued, "cover")
        self.assertEqual(reapproved[0]["status"], "approved")
        self.assertFalse(reapproved[0]["needs_regeneration"])
        assert_jsonable(self, reapproved)
        self.assertTrue(image_gallery(
            [approve_image(reapproved, "v000012")[0],
             approve_image(reapproved, "v000012")[1],
             reapproved[2]])["all_approved"])

    def test_replace_image_returns_to_pending(self):
        replaced = replace_image(sample_images(), "v000012",
                                 "uploads/new-scene.png",
                                 caption="కొత్త చిత్రం")
        image = replaced[1]
        self.assertEqual(image["path"], "uploads/new-scene.png")
        self.assertEqual(image["previous_path"], "images/scene-12.png")
        self.assertEqual(image["status"], "pending")
        self.assertEqual(image["caption"], "కొత్త చిత్రం")
        # Other images untouched.
        self.assertEqual(replaced[0]["path"], "images/cover.png")

    def test_gallery_accepts_gallery_dict_for_transitions(self):
        gallery = image_gallery(sample_images())
        approved = approve_image(gallery, "cover")
        self.assertIsInstance(approved, list)
        self.assertEqual(approved[0]["status"], "approved")

    def test_gallery_rejects_bad_input(self):
        for bad in ([{"id": "x", "path": "a.png"},
                     {"id": "x", "path": "b.png"}],          # duplicate id
                    [{"path": ""}],
                    [{"path": "javascript:alert(1)"}],
                    [{"path": "data:image/png;base64,AAAA"}],
                    [{"path": "a.png", "status": "maybe"}],
                    [{"path": "a.png", "kind": "banner"}],
                    [{"caption": "no path"}],
                    "a.png"):
            with self.subTest(images=bad):
                with self.assertRaises(ValueError):
                    image_gallery(bad)
        with self.assertRaises(ValueError):
            approve_image(sample_images(), "nope")
        with self.assertRaises(ValueError):
            replace_image(sample_images(), "cover", "")
        for status in IMAGE_STATUSES:
            self.assertIn(status, image_gallery(
                [{"path": "a.png", "status": status}])["counts"])


class ConfigMappingTests(unittest.TestCase):
    def test_overrides_use_only_existing_config_fields(self):
        overrides = design_to_config_overrides({
            "title": "వరుణ పురాణం", "subtitle": "ఉపపురాణం",
            "author": "Sarat", "font": "Noto Sans Telugu",
            "front_back_matter": {
                "introduction": {"enabled": True, "text": "నా పరిచయం."},
                "glossary": False},
        })
        self.assertEqual(overrides, {
            "telugu_font": "Noto Sans Telugu",
            "devanagari_font": "Noto Serif Devanagari",
            "include_glossary": False,
            "title": "వరుణ పురాణం",
            "subtitle": "ఉపపురాణం",
            "introduction": "నా పరిచయం.",
        })
        # Every override is a real Config field, author is not.
        config_fields = set(Config.__dataclass_fields__)
        self.assertLessEqual(set(overrides), config_fields)
        self.assertNotIn("author", overrides)

    def test_blank_fields_do_not_override_existing_job(self):
        overrides = design_to_config_overrides()
        self.assertNotIn("title", overrides)
        self.assertNotIn("subtitle", overrides)
        self.assertNotIn("introduction", overrides)
        self.assertTrue(overrides["include_glossary"])
        # Disabling the introduction has no Config switch; it must not
        # blank Config.introduction (that would trigger generation).
        disabled = design_to_config_overrides(
            {"front_back_matter": {"introduction": False}})
        self.assertNotIn("introduction", disabled)

    def test_apply_to_dict_config_is_pure(self):
        config = {"title": "Old title", "workers": 4,
                  "telugu_font": "Noto Serif Telugu"}
        original = copy.deepcopy(config)
        result = apply_design_to_config(
            {"template": "temple", "title": "కొత్త శీర్షిక"}, config)
        self.assertEqual(config, original)
        self.assertEqual(result["title"], "కొత్త శీర్షిక")
        self.assertEqual(result["workers"], 4)
        self.assertEqual(result["book_design"]["template"], "temple")
        self.assertEqual(result["book_design"]["cover"]["title"],
                         "కొత్త శీర్షిక")
        assert_jsonable(self, result)

    def test_apply_to_config_object_reads_without_mutating(self):
        config = Config(title="గీత", subtitle="భాష్యం")
        result = apply_design_to_config({"template": "minimal"}, config)
        self.assertEqual(config.telugu_font, "Noto Serif Telugu")
        self.assertEqual(result["telugu_font"], "Noto Sans Telugu")
        # Design has no title, so the job's title is preserved in the
        # mapping even though it is not an override.
        self.assertEqual(result["title"], "గీత")
        self.assertEqual(result["subtitle"], "భాష్యం")
        self.assertIn("book_design", result)

    def test_apply_with_no_config(self):
        result = apply_design_to_config()
        self.assertEqual(result["telugu_font"], "Noto Serif Telugu")
        self.assertEqual(result["book_design"]["template"], "classic")
        assert_jsonable(self, result)


if __name__ == "__main__":
    unittest.main()
