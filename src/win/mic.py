"""The microphone on Windows, shaped like the pw-record process the listener
reads on Linux: 16 kHz mono 16-bit samples from `stdout.read(n)`.
Needs the `sounddevice` package (PortAudio)."""

from __future__ import annotations

import queue


class _Reader:
    def __init__(self, chunks: "queue.Queue[bytes | None]"):
        self.chunks = chunks
        self.left = b""

    def read(self, n: int) -> bytes:
        while len(self.left) < n:
            chunk = self.chunks.get()
            if chunk is None:
                return b""
            self.left += chunk
        out, self.left = self.left[:n], self.left[n:]
        return out


class MicStream:
    def __init__(self, rate: int, frame_samples: int):
        import sounddevice as sd

        self.chunks: "queue.Queue[bytes | None]" = queue.Queue(maxsize=400)
        self.stdout = _Reader(self.chunks)
        self.stderr = None
        self.closed = False

        def callback(data, _frames, _time, _status) -> None:
            try:
                self.chunks.put_nowait(bytes(data))
            except queue.Full:
                pass  # the listener is busy transcribing: drop, do not grow

        self.stream = sd.RawInputStream(
            samplerate=rate, channels=1, dtype="int16", blocksize=frame_samples, callback=callback
        )
        self.stream.start()

    def poll(self):
        return 0 if self.closed else None

    def terminate(self) -> None:
        if not self.closed:
            self.closed = True
            try:
                self.stream.stop()
                self.stream.close()
            finally:
                self.chunks.put(None)

    kill = terminate

    def wait(self, timeout=None) -> int:
        return 0
