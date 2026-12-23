"""MedGemma 2 E4B, run locally by llama.cpp.

The official 4-bit GGUF is 5.65 GB, but 2.2 GB of it is a per-layer word table that is
only looked up, never multiplied. llama.cpp keeps that table on disk (``--lazy-mode``),
puts as many of the 42 layers on the GPU as fit, and runs the rest on the CPU. The
vision encoder stays on the CPU, which leaves the 4 GB card to the layers.

There is no stand-in. If the model cannot answer, :class:`GenerationError` is raised.
"""

from __future__ import annotations

import base64
import json
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from m1.inference.harness import InferenceError
from m1.inference.telemetry import NO_WINDOW, MemoryWatch


class GenerationError(InferenceError):
    """The model did not start, did not see the image, or did not answer."""


@dataclass(frozen=True)
class PinnedFile:
    """A download identified by its exact size and SHA-256."""

    name: str
    url: str
    size: int
    sha256: str


MODEL_ID = "google/medgemma-2-E4B-it"
MODEL_REPO = "ggml-org/medgemma-2-E4B-it-GGUF"
MODEL_REVISION = "4f44cb925ca052cb7152d759c0edfcfea68a6116"
MODEL_TERMS = "https://developers.google.com/health-ai-developer-foundations/terms"
MODEL_DIR = "medgemma-2-e4b"
_HF = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/"

MODEL_FILE = PinnedFile(
    "medgemma-2-E4B-it-Q4_K_M.gguf",
    _HF + "medgemma-2-E4B-it-Q4_K_M.gguf",
    5_648_984_352,
    "dd1faa93f7ad4c163101340870d38a33d16d1006701290d96fc515fe5341da6f",
)
PROJECTOR_FILE = PinnedFile(
    "mmproj-medgemma-2-E4B-it-Q8_0.gguf",
    _HF + "mmproj-medgemma-2-E4B-it-Q8_0.gguf",
    559_874_688,
    "86798ce6d3173405129548f89a0f61f1ef136e30c5d1d54fccdfcece9b3e4f4a",
)

#: The Vulkan build works with any current NVIDIA driver and also runs on the CPU alone.
RUNTIME_TAG = "b13638"
RUNTIME_DIR = f"llama.cpp-{RUNTIME_TAG}"
RUNTIME_ZIP = PinnedFile(
    f"llama-{RUNTIME_TAG}-bin-win-vulkan-x64.zip",
    f"https://github.com/ggml-org/llama.cpp/releases/download/{RUNTIME_TAG}/"
    f"llama-{RUNTIME_TAG}-bin-win-vulkan-x64.zip",
    31_158_109,
    "3fcf65cb3fcf67e4d8f5aef195891af0b5f789bd2da34deddda16f36cd773b05",
)

CONTEXT_TOKENS = 4096
#: Google scored single 2D images at the model's largest image budget.
IMAGE_TOKENS = 1120
MAX_ANSWER_TOKENS = 400
#: Greedy, so the same files on the same machine give the same answer.
SAMPLING = {"temperature": 0, "seed": 0}

#: Server log lines worth keeping in the record: devices, layer split, buffers over 1 MiB.
_PLACEMENT = re.compile(
    r"using device|offloaded|projected to use|will leave|lazy read|no usable GPU"
    r"|MiB free\)|buffer size = +[1-9]", re.I)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class LlamaServer:
    """One llama-server process on 127.0.0.1, used as a context manager."""

    def __init__(
        self,
        executable: Path,
        model: Path,
        projector: Path,
        log_path: Path,
        *,
        identity: Mapping[str, Any],
        cpu_only: bool = False,
        image_tokens: int = IMAGE_TOKENS,
        start_timeout_s: float = 900,
        answer_timeout_s: float = 1800,
    ) -> None:
        #: What the caller verified about the files: copied into every record as is.
        self.identity = dict(identity)
        self.port = _free_port()
        self.log_path = Path(log_path)
        self.image_tokens = image_tokens
        self.start_timeout_s = start_timeout_s
        self.answer_timeout_s = answer_timeout_s
        self.load_s: float | None = None
        self.memory = MemoryWatch()
        self.command = [
            str(executable), "-m", str(model), "--mmproj", str(projector),
            "--host", "127.0.0.1", "--port", str(self.port),
            "-c", str(CONTEXT_TOKENS), "-np", "1", "--cache-ram", "0",
            "--lazy-mode", "on", "--no-mmproj-offload", "--fit-target", "512",
            "--image-min-tokens", str(image_tokens),
            "--image-max-tokens", str(image_tokens),
            "--reasoning", "off", "--jinja", "--offline", "--no-ui",
            "-lv", "4",  # below this the log does not say what went to the GPU
        ]
        if cpu_only:
            self.command += ["--device", "none"]
        self._process: subprocess.Popen[bytes] | None = None
        # A proxy configured in Windows must not see requests to this machine.
        self._open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open

    # ------------------------------------------------------------- lifetime
    def __enter__(self) -> "LlamaServer":
        started = time.perf_counter()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "wb") as log:
            try:
                self._process = subprocess.Popen(
                    self.command, stdout=log, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, creationflags=NO_WINDOW,
                )
            except OSError as exc:
                raise GenerationError(f"cannot start {self.command[0]}: {exc}") from exc
        self.memory.start(self._process.pid)
        try:
            self._wait_until_ready(started + self.start_timeout_s)
            if not self._get("/props").get("modalities", {}).get("vision"):
                raise GenerationError("the model loaded without image support")
        except BaseException:
            self.close()
            raise
        self.load_s = time.perf_counter() - started
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.memory.stop()
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=20)

    def _wait_until_ready(self, deadline: float) -> None:
        while time.perf_counter() < deadline:
            self._check_alive()
            try:
                if self._get("/health", timeout=5).get("status") == "ok":
                    return
            except GenerationError:
                pass  # still loading
            time.sleep(0.5)
        raise GenerationError(f"the model did not load in {self.start_timeout_s:.0f} s")

    def _check_alive(self) -> None:
        code = self._process.poll() if self._process else None
        if code is not None:
            raise GenerationError(
                f"llama-server stopped with exit code {code}. Last log lines:\n"
                + "\n".join(self.log_lines()[-15:])
            )

    # ------------------------------------------------------------- requests
    def _get(self, path: str, *, timeout: float = 30) -> dict[str, Any]:
        return self._send(urllib.request.Request(self._url(path)), timeout)

    def _url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def _send(self, request: urllib.request.Request, timeout: float) -> dict[str, Any]:
        try:
            with self._open(request, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise GenerationError(f"llama-server returned {exc.code}: {detail}") from exc
        except (OSError, ValueError) as exc:
            raise GenerationError(f"no valid reply from llama-server: {exc}") from exc

    def _post(self, path: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        return self._send(urllib.request.Request(
            self._url(path), data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        ), timeout)

    def _count_tokens(self, text: str) -> int:
        return len(self._post("/tokenize", {"content": text}, 60)["tokens"])

    def answer(self, image_png: bytes, prompt: str) -> dict[str, Any]:
        """Send one image and prompt; return the text and the server's own timings."""
        body = {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(image_png).decode()}},
                {"type": "text", "text": prompt},
            ]}],
            "max_tokens": MAX_ANSWER_TOKENS, "cache_prompt": False, "stream": False,
            **SAMPLING,
        }
        try:
            reply = self._post("/v1/chat/completions", body, self.answer_timeout_s)
        except GenerationError:
            self._check_alive()  # a crash explains more than a dropped connection
            raise
        try:
            choice = reply["choices"][0]
            message, usage = choice["message"], reply["usage"]
            text = (message.get("content") or "").strip()
            prompt_tokens = int(usage["prompt_tokens"])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise GenerationError(f"unexpected reply: {str(reply)[:500]}") from exc
        image_tokens = prompt_tokens - self._count_tokens(prompt)
        if image_tokens < self.image_tokens // 2:
            raise GenerationError(
                f"the model received {image_tokens} tokens besides the text, "
                f"not the {self.image_tokens} of an image"
            )
        if not text:
            raise GenerationError(f"the model returned no answer: {str(reply)[:500]}")
        return {
            "text": text,
            "reasoning": message.get("reasoning_content") or None,
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": prompt_tokens,
            "image_tokens": image_tokens,
            "answer_tokens": usage.get("completion_tokens"),
            "timings": reply.get("timings"),
        }

    # ------------------------------------------------------------------ log
    def log_lines(self) -> list[str]:
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []

    def placement(self) -> list[str]:
        """What the server reported about devices and memory while loading."""
        return [re.sub(r"^[\d.]+ [A-Z] +", "", line).strip()
                for line in self.log_lines() if _PLACEMENT.search(line)]
