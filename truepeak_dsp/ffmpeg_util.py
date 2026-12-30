"""Portable FFmpeg binary lookup (PATH first, falling back to imageio-ffmpeg)."""
import shutil


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("Install FFmpeg on PATH or pip install imageio-ffmpeg.") from exc
