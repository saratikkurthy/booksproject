from __future__ import annotations
import argparse, sys
from pathlib import Path
from . import BUILD
from .pipeline import Options, make_video
from . import tts


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="telugu-video",
        description="Telugu Word (.docx) script -> photorealistic-motion MP4 (local, not cartoon).")
    p.add_argument("script", nargs="?", help="Telugu script .docx (or .txt/.md)")
    p.add_argument("--duration", type=float, default=60, help="target video length in seconds (default 60)")
    p.add_argument("--minutes", type=float, help="target length in minutes (overrides --duration)")
    p.add_argument("--aspect", default="16:9", choices=["16:9", "9:16", "1:1", "4:5"],
                   help="16:9 YouTube, 9:16 Shorts/Reels, 1:1, 4:5")
    p.add_argument("--quality", default="720", choices=["720", "1080"])
    p.add_argument("--visual", default="real",
                   choices=["real", "photos", "ai", "backdrop", "cartoon"],
                   help="real (default, photorealistic: photos > local AI > backdrop), "
                        "photos, ai, backdrop, or cartoon only if explicitly wanted")
    p.add_argument("--style", default="cinematic",
                   choices=["cinematic", "temple", "nature", "night", "minimal"],
                   help="mood / colour grade")
    p.add_argument("--images", default="", help="folder of your photos (scene order); default ./photos")
    p.add_argument("--image-model", default="Tongyi-MAI/Z-Image-Turbo",
                   help="local AI photoreal image model id or preset z-image/flux2-klein/sdxl")
    p.add_argument("--video-model", default="",
                   help="optional local AI video model id (LTX/Wan/CogVideoX/Hunyuan); "
                        "falls back to photoreal still + camera motion on failure")
    p.add_argument("--visual-check", action="store_true",
                   help="show which real-motion sources are available here")
    p.add_argument("--voice", default="auto",
                   choices=["auto", "piper", "say", "windows", "espeak", "edge", "none"],
                   help="Telugu narration voice; edge = online (opt-in), none = subtitles+music")
    p.add_argument("--no-subtitles", action="store_true")
    p.add_argument("--no-music", action="store_true")
    p.add_argument("--title", default="")
    p.add_argument("--out", default="", help="output .mp4 path")
    p.add_argument("--web", action="store_true", help="start the Web UI")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--voices", action="store_true", help="show which Telugu voices are available")
    args = p.parse_args(argv)
    print(f"Telugu Real-Motion Video {BUILD}")
    if args.visual_check:
        from . import ai_images
        photos = ai_images.photos_in(args.images or None)
        print(f"  your photos: {len(photos)} found" + (f" ({photos[0].parent})" if photos else " (put .jpg/.png in photos/)"))
        ok, detail = ai_images.available(args.image_model)
        print(f"  local AI photoreal images: {'available' if ok else 'not available'} - {detail}")
        ok, detail = ai_images.video_available(args.video_model)
        print(f"  local AI video model: {'available' if ok else 'not selected/available'} - {detail}")
        print("  photographic backdrop: always available (fallback, no cartoon shapes)")
        return 0
    if args.voices:
        for name, ok in tts.available().items():
            print(f"  {name}: {'available' if ok else 'not available'}")
        return 0
    if args.web or not args.script:
        from .web import serve
        serve(args.port)
        return 0
    duration = args.minutes * 60 if args.minutes else args.duration
    out = args.out or str(Path(args.script).with_suffix("").with_name(
        Path(args.script).stem + "-video.mp4"))
    opts = Options(duration=duration, aspect=args.aspect, quality=args.quality,
                   style=args.style, visual=args.visual, images_dir=args.images,
                   image_model=args.image_model, video_model=args.video_model,
                   voice=args.voice,
                   subtitles=not args.no_subtitles, music=not args.no_music, title=args.title)
    result = make_video(args.script, out, opts, log=print)
    print(f"\n✅ Video ready: {result['output']} "
          f"({result['actual_seconds']}s, target {result['target_seconds']:.0f}s, "
          f"{result['scenes']} scenes, visual={result['visual']}/{result['visual_source']}, "
          f"voice={result['voice']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
