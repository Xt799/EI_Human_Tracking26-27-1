"""Record raw live camera frames independently of inference. Frames are placed on the video's timeline by their arrival time,
so the file plays at real speed whatever rate the camera actually delivers."""
import csv
import re
import sys
import time
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from uuid import uuid4

import cv2

QUEUE_FRAMES = 8
RECORD_FPS = 25.0    # frame rate of the video files (lower if the camera reports a lower rate); the camera's maximum overstates
                     # what reaches the computer (157.9 reported, about 25 delivered over USB with two cameras)
MAX_AHEAD_S = 0.2    # frames arriving faster than RECORD_FPS are written until the video runs this far ahead of real time
MPEG4_MAX_TIMEBASE_DENOMINATOR = 65535


def open_recorders(stack, directory, sources):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    prefix = f"live_recording_{stamp}_{uuid4().hex}"
    recorders = {}
    for view, source in sources.items():
        serial = re.sub(r"[^a-zA-Z0-9_-]", "_", source.serial)
        stem = directory / f"{prefix}_{view}_{serial}"
        try:
            fps = min(source.recording_fps(), RECORD_FPS)
            size = source.geometry["Width"], source.geometry["Height"]
            recorder = LiveRecorder(stem, fps, size)
        except (OSError, RuntimeError, cv2.error) as exc:
            raise RuntimeError(f"Could not record {view} ({source.serial}) to {stem}.mp4: {exc}") from exc
        stack.callback(recorder.close)
        recorders[view] = recorder
    return recorders


class LiveRecorder:
    """Encode one view with a single capture producer and a separate consumer."""

    def __init__(self, stem, fps, size):
        self.path = stem.with_suffix(".mp4")
        self.times_path = stem.with_name(f"{stem.name}_times.csv")
        # OpenCV expresses FPS as a decimal fraction whose numerator becomes the
        # MPEG-4 time-base denominator. Keep as much precision as the codec allows.
        self.fps = min(max(fps, 0.01), MPEG4_MAX_TIMEBASE_DENOMINATOR)
        for scale in (1000, 100, 10, 1):
            numerator = round(self.fps * scale)
            if numerator <= MPEG4_MAX_TIMEBASE_DENOMINATOR:
                self.fps = numerator / scale
                break
        self.pad_right, self.pad_bottom = size[0] % 2, size[1] % 2
        self.frames = Queue(maxsize=QUEUE_FRAMES)
        self.finished = Event()
        self.failed = Event()
        self.saved = self.offered = 0        # saved: video frames written, repeats included
        self.taken = self.repeated = 0       # camera frames written, and video frames that repeat the previous one
        self.last = None                     # (image, time, elapsed) of the last camera frame written
        self.video = self.times = None
        self.owns_video = False
        self.worker = Thread(target=self.write_frames, name=f"Record {stem.name}")
        try:
            encoded_size = size[0] + self.pad_right, size[1] + self.pad_bottom
            self.path.touch(exist_ok=False)
            self.owns_video = True
            self.video = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, encoded_size)
            if not self.video.isOpened():
                raise RuntimeError("OpenCV could not open the MP4 writer.")
            self.times = self.times_path.open("x", newline="", buffering=1)
            self.timestamps = csv.writer(self.times)
            self.timestamps.writerow(("frame", "time", "elapsed_s"))
        except BaseException:
            self.close()
            raise

    def start(self, started_at, started_epoch):
        self.started_at = started_at
        self.started_epoch = started_epoch
        print(f"Recording to {self.path} ({self.fps:g} FPS)", flush=True)
        self.worker.start()

    def offer(self, frame):
        self.offered += 1
        if self.failed.is_set():
            return
        try:
            self.frames.put_nowait(frame)
        except Full:
            pass  # The capture worker must stay responsive even when the encoder falls behind.

    def write_frames(self):
        try:
            while True:
                try:
                    frame = self.frames.get(timeout=0.1)
                except Empty:
                    if self.finished.is_set() and self.frames.empty():
                        return
                    continue
                elapsed = frame.received_at - self.started_at
                if self.saved / self.fps - elapsed > MAX_AHEAD_S:
                    continue                 # faster than the file's rate: skip, or the video would play slower than real time
                while self.last is not None and elapsed - self.saved / self.fps > 1 / self.fps:
                    self.write(*self.last)   # slower than the file's rate: show the previous frame again, as a live screen would
                    self.repeated += 1
                image = frame.image
                if self.pad_right or self.pad_bottom:
                    image = cv2.copyMakeBorder(image, 0, self.pad_bottom, 0, self.pad_right, cv2.BORDER_CONSTANT)
                self.last = image, self.started_epoch + elapsed, elapsed
                self.write(*self.last)
                self.taken += 1
        except Exception as exc:
            self.report_error(exc)

    def write(self, image, epoch_s, elapsed_s):
        """One video frame and its row in the times file: the wall-clock moment the camera frame it shows arrived."""
        self.video.write(image)
        self.timestamps.writerow((self.saved, f"{epoch_s:.9f}", f"{elapsed_s:.9f}"))
        self.saved += 1

    def report_error(self, error):
        self.failed.set()
        print(f"Recording error for {self.path}: {error}", file=sys.stderr, flush=True)

    def close(self):
        self.finished.set()
        if self.worker.ident is not None:
            self.worker.join()
        for resource, release in ((self.video, "release"), (self.times, "close")):
            if resource is not None:
                try:
                    getattr(resource, release)()
                except (OSError, RuntimeError, cv2.error) as exc:
                    self.report_error(exc)
        if self.saved == 0:
            for path, owned in ((self.path, self.owns_video), (self.times_path, self.times is not None)):
                if not owned:
                    continue
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    self.report_error(exc)
        else:
            self.check_video()
        if self.worker.ident is not None:
            status = " (incomplete)" if self.failed.is_set() else ""
            repeated = f", {self.repeated} repeated to keep real time" if self.repeated else ""
            print(f"Recording {self.path.name}: {self.taken} saved, {self.offered - self.taken} dropped{status}{repeated}")

    def check_video(self):
        # VideoWriter.write() can return normally even when the encoder cannot persist a frame.
        try:
            video = cv2.VideoCapture(str(self.path))
            try:
                if not video.isOpened() or video.get(cv2.CAP_PROP_FRAME_COUNT) != self.saved:
                    self.report_error(f"Final video does not contain the expected {self.saved} frames.")
            finally:
                video.release()
        except cv2.error as exc:
            self.report_error(exc)
