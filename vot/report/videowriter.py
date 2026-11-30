"""Video writers: one class per encoder.

:class:`vot.report.Video` picks a writer for the requested format and falls back to the
next one when a writer is not installed or fails.
"""

import os
import shutil
import subprocess
from typing import Any

import numpy as np
import numpy.typing as npt

from vot.dataset.layout import DEFAULT_FPS

Frame = npt.NDArray[np.uint8]

#: Writer classes that raised in this process; they are not tried again.
RUNTIME_BROKEN_WRITERS: set[type] = set()


class VideoWriter:
    """Abstract interface for writing a stream of rendered frames."""

    def __init__(self, filename: str, fps: int = DEFAULT_FPS) -> None:
        """Initialize writer target and frame rate."""
        self._filename = filename
        self._fps = fps

    def __call__(self, frame: Frame) -> None:
        """Append a frame to the output stream."""
        raise NotImplementedError()

    def close(self) -> None:
        """Finalize and close underlying resources."""
        raise NotImplementedError()


class VideoWriterFFmpeg(VideoWriter):
    """H.264 writer that pipes the frames to the ``ffmpeg`` program.

    First choice for ``.mp4``: plays in every browser and has a constant frame rate,
    which the interactive previews rely on. The program is taken from the search path
    or from the ``imageio-ffmpeg`` package.
    """

    DEFAULT_CRF = 23

    #: ffmpeg pixel format of the raw frames, by number of channels.
    PIXEL_FORMATS = {1: "gray", 3: "rgb24", 4: "rgba"}

    #: A key frame this often keeps seeking quick.
    KEYFRAME_SECONDS = 2

    def __init__(self, filename: str, fps: int = DEFAULT_FPS, crf: int | None = None) -> None:
        """Initialize the writer.

        :param filename: Path to the output file.
        :param fps: Frames per second of the output stream.
        :param crf: Constant rate factor, 0 to 51 (lower is better quality); the encoder
            default if ``None``.
        """
        super().__init__(filename, fps)
        self._crf = self.DEFAULT_CRF if crf is None else crf
        self._process: subprocess.Popen[bytes] | None = None
        self._shape: tuple[int, ...] | None = None

    @staticmethod
    def program() -> str | None:
        """Returns the path of the ``ffmpeg`` program, or ``None`` if there is none."""
        found = shutil.which("ffmpeg")
        if found is not None:
            return found

        try:
            import imageio_ffmpeg  # type: ignore[import-not-found]
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None

    def _command(self, program: str, frame: Frame) -> list[str]:
        """The ffmpeg call that encodes raw frames of the size and layout of ``frame``."""
        height, width = frame.shape[:2]
        channels = 1 if frame.ndim == 2 else frame.shape[2]
        keyframe_interval = max(1, int(round(self.KEYFRAME_SECONDS * self._fps)))

        raw_input = ["-f", "rawvideo", "-pix_fmt", self.PIXEL_FORMATS[channels],
                     "-s", "{}x{}".format(width, height), "-r", str(self._fps), "-i", "-"]
        # The encoder needs even sides: pad at the bottom and right, so coordinates stay.
        even_sides = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
        encoding = ["-c:v", "libx264", "-crf", str(self._crf), "-pix_fmt", "yuv420p",
                    "-g", str(keyframe_interval), "-movflags", "+faststart"]

        return [program, "-loglevel", "error", "-y"] + raw_input + even_sides + encoding + [self._filename]

    def _start(self, frame: Frame) -> subprocess.Popen[bytes]:
        program = self.program()
        if program is None:
            raise RuntimeError("The ffmpeg program was not found")

        self._shape = frame.shape
        return subprocess.Popen(self._command(program, frame), stdin=subprocess.PIPE,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    def __call__(self, frame: Frame) -> None:
        """Append one frame (grey, RGB or RGBA) to the stream."""
        if self._process is None:
            self._process = self._start(frame)

        if frame.shape != self._shape:
            raise ValueError("Frames of a video must have the same size")

        assert self._process.stdin is not None
        try:
            self._process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        except BrokenPipeError:
            # ffmpeg has exited; close() reports its stderr.
            self.close()

    def close(self) -> None:
        """Finish the file and report an ffmpeg error, if any."""
        if self._process is None:
            return

        process, self._process = self._process, None
        _, errors = process.communicate()

        if process.returncode != 0:
            raise RuntimeError("ffmpeg failed: {}".format(errors.decode("utf-8", "replace").strip()))


class VideoWriterScikitH264(VideoWriter):
    """FFmpeg-backed H.264 writer implemented via scikit-video."""

    def __init__(self, filename: str, fps: int = DEFAULT_FPS) -> None:
        super().__init__(filename, fps)
        self._writer: Any = None

    def _handle(self) -> Any:
        """Create or return the underlying FFmpeg writer handle."""
        try:
            import skvideo.io  # type: ignore[import-untyped]
        except ImportError:
            raise ImportError("The scikit-video package is required for video export.")

        if self._writer is None:
            options = {"-r": str(self._fps), "-vcodec": "libx264"}
            self._writer = skvideo.io.FFmpegWriter(self._filename, inputdict=options)

        return self._writer

    def __call__(self, frame: Frame) -> None:
        """Write a single RGB frame to the H.264 stream."""
        self._handle().writeFrame(frame)

    def close(self) -> None:
        """Close the FFmpeg writer if it was initialized."""
        if self._writer is not None:
            self._writer.close()
            self._writer = None


class VideoWriterOpenCV(VideoWriter):
    """Video writer that uses OpenCV codecs.

    For ``.mp4`` it prefers ``avc1`` (H.264), which browsers play, and falls back to
    ``mp4v`` if the OpenCV build has no H.264 encoder.
    """

    DEFAULT_CODECS = {
        ".mp4": ("avc1", "mp4v"),
        ".m4v": ("avc1", "mp4v"),
        ".avi": ("xvid", "mjpg"),
        ".mov": ("avc1", "mp4v"),
    }
    FALLBACK_CODECS = ("mp4v",)

    def __init__(self, filename: str, fps: int = DEFAULT_FPS, codec: str | None = None) -> None:
        """Initialize OpenCV writer.

        :param filename: Path to the output file.
        :param fps: Frames per second of the output stream.
        :param codec: Fourcc codec to use. By default the codecs for the file extension
            in :data:`DEFAULT_CODECS` are tried in order.
        """
        super().__init__(filename, fps)
        self._codecs = (codec,) if codec is not None else self._codecs_for(filename)
        self._writer: Any = None

    @classmethod
    def _codecs_for(cls, filename: str) -> tuple[str, ...]:
        extension = os.path.splitext(filename)[1].lower()
        return cls.DEFAULT_CODECS.get(extension, cls.FALLBACK_CODECS)

    def _open(self, cv2: Any, frame: Frame) -> Any:
        """Opens a writer with the first codec that the OpenCV build accepts."""
        height, width = frame.shape[:2]
        fourcc = getattr(cv2, "VideoWriter_fourcc")

        for codec in self._codecs:
            writer = cv2.VideoWriter(self._filename, fourcc(*codec.lower()), self._fps, (width, height))
            if writer.isOpened():
                return writer
            writer.release()

        raise RuntimeError("OpenCV could not open a VideoWriter for {} with any of {} (last tried: {})".format(
            self._filename, ", ".join(self._codecs), self._codecs[-1]))

    def __call__(self, frame: Frame) -> None:
        """Append one RGB frame to the OpenCV stream."""
        try:
            import cv2
        except ImportError:
            raise ImportError("The OpenCV package is required for video export.")

        if self._writer is None:
            self._writer = self._open(cv2, frame)

        self._writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        """Release the OpenCV writer if it was initialized."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None


class VideoWriterGif(VideoWriter):
    """Pillow-backed writer for animated GIF output."""

    def __init__(self, filename: str, fps: int = DEFAULT_FPS) -> None:
        super().__init__(filename, fps)
        self._frames: list[Any] = []

    def __call__(self, frame: Frame) -> None:
        """Append one RGB frame to the GIF."""
        from PIL import Image

        self._frames.append(Image.fromarray(frame).convert("RGB"))

    def close(self) -> None:
        """Write all accumulated frames to the animated GIF."""
        if not self._frames:
            return

        first, rest = self._frames[0], self._frames[1:]
        frame_duration = max(1, round(1000 / self._fps))

        first.save(self._filename, format="GIF", save_all=True, append_images=rest,
                   duration=frame_duration, loop=0, disposal=2, optimize=False)
        self._frames = []
