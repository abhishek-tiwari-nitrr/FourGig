"""FourGig: a friendly chat page for an AI model that runs on this laptop.

Everything stays in this folder:
  models/    the model weights (GGUF) and the Ollama recipe (Modelfile)
  web/       the chat page (HTML, CSS, JS)
  runtime/   a private Ollama model store and logs (created on first run)

Start:  python server.py        (or double-click start.bat)
Then open http://127.0.0.1:8765

Needs Python 3.9+ (standard library only) and Ollama (https://ollama.com/download).
The app runs its own Ollama instance on port 11435, so your normal Ollama
(port 11434) and its models are never touched.
"""
from __future__ import annotations

import datetime as dt
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
MODELS_DIR = ROOT / "models"
RUNTIME_DIR = ROOT / "runtime"
MODELFILE = MODELS_DIR / "Modelfile"
GGUF_FILE = MODELS_DIR / "Qwen3.5-4B-Q4_K_M.gguf"
GGUF_URL = "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf"

APP_NAME = "FourGig"
MODEL_LABEL = "Qwen3.5-4B · 4-bit · runs on this laptop"
MODEL_NAME = "fourgig"                    # the model's name inside the private Ollama store
WEB_HOST, WEB_PORT = "127.0.0.1", 8765
OLLAMA_HOST = "127.0.0.1:11435"           # not 11434, so your normal Ollama is untouched

# Ollama settings tuned for a 4 GB GPU (measured with bench/tune.py, see README).
OLLAMA_ENV = {
    "OLLAMA_HOST": OLLAMA_HOST,
    "OLLAMA_MODELS": str(RUNTIME_DIR / "ollama-models"),
    "OLLAMA_FLASH_ATTENTION": "1",
    "OLLAMA_KV_CACHE_TYPE": "q8_0",          # 8-bit memory for past tokens: half the VRAM, same quality
    "LLAMA_ARG_FIT_TARGET": "256",           # keep 256 MB of VRAM free instead of 1 GB: whole model fits
                                             # on the GPU, 18 vs 12.7 tokens/s on a GTX 1050
    "LLAMA_ARG_CACHE_RAM": "0",              # no RAM cache of old prompts (default 8 GB; it filled 5.8 GB
                                             # in a long session). The current chat stays cached on the GPU.
    "LLAMA_ARG_CTX_CHECKPOINTS": "4",        # at most 4 saved model states per chat (~50 MB each, default 32)
    "OLLAMA_KEEP_ALIVE": "30m",
    "OLLAMA_NUM_PARALLEL": "1",
    "OLLAMA_MAX_LOADED_MODELS": "1",
}

# The two answer modes shown on the page. Sampling values are Qwen's recommendations.
MODES = {
    "quick": {"think": False, "options": {"temperature": 0.7, "top_p": 0.8, "top_k": 20,
                                           "presence_penalty": 1.5, "num_predict": 2048}},
    "think": {"think": True, "options": {"temperature": 1.0, "top_p": 0.95, "top_k": 20,
                                          "presence_penalty": 1.5, "num_predict": 8192}},
}
MAX_BODY_BYTES = 1_000_000
MAX_MESSAGE_CHARS = 12_000      # one message (~3k tokens)
HISTORY_CHAR_BUDGET = 16_000    # chat history sent to the model; leaves room for long answers


# ------------------------------------------------------------------ Ollama process
def ollama_json(path: str, payload: dict | None = None, timeout: float = 30) -> dict:
    """Call the private Ollama API and return its JSON reply."""
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(f"http://{OLLAMA_HOST}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def ollama_is_up() -> bool:
    try:
        ollama_json("/api/version", timeout=2)
        return True
    except (OSError, ValueError):
        return False


def find_ollama() -> str | None:
    exe = shutil.which("ollama")
    if exe:
        return exe
    default = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    return str(default) if default.is_file() else None


_JOBS: dict[int, int] = {}   # Ollama pid -> Windows job handle


def _tie_to_this_process(proc: subprocess.Popen) -> None:
    """Windows: put Ollama (and the model runners it spawns) in a job object, so they all
    exit with this app, even when the window is simply closed. That frees the GPU memory."""
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    class IoCounters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("r", "w", "o", "rb", "wb", "ob")]

    class BasicLimits(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                    ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("Basic", BasicLimits), ("Io", IoCounters),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = k32.CreateJobObjectW(None, None)
    info = ExtendedLimits()
    info.Basic.LimitFlags = 0x2000                     # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (job and k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
            and k32.AssignProcessToJobObject(job, int(proc._handle))):
        _JOBS[proc.pid] = job


def start_ollama(overrides: dict | None = None) -> subprocess.Popen | None:
    """Start the private Ollama instance, or reuse one already running on our port."""
    if ollama_is_up():
        return None
    exe = find_ollama()
    if not exe:
        sys.exit("Ollama is not installed. Get it from https://ollama.com/download, then run this again.")
    RUNTIME_DIR.mkdir(exist_ok=True)
    env = {**os.environ, **OLLAMA_ENV, **(overrides or {})}
    with open(RUNTIME_DIR / "ollama.log", "ab") as log:
        proc = subprocess.Popen([exe, "serve"], env=env, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    _tie_to_this_process(proc)
    for _ in range(120):
        if ollama_is_up():
            return proc
        if proc.poll() is not None:
            break
        time.sleep(0.5)
    stop_ollama(proc)
    sys.exit(f"Ollama did not start. See the log: {RUNTIME_DIR / 'ollama.log'}")


def stop_ollama(proc: subprocess.Popen | None) -> None:
    """Stop an Ollama instance we started, including its model runner (frees GPU memory)."""
    if proc is None:
        return
    job = _JOBS.pop(proc.pid, None)
    if job:
        import ctypes
        ctypes.WinDLL("kernel32").TerminateJobObject(ctypes.c_void_p(job), 0)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()


def ensure_model() -> None:
    """Add the GGUF to the private Ollama store the first time (takes about a minute)."""
    try:
        ollama_json("/api/show", {"model": MODEL_NAME})
        return
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    if not GGUF_FILE.is_file():
        sys.exit(f"Model file not found: {GGUF_FILE}\n"
                 f"Download it (2.7 GB) from\n  {GGUF_URL}\ninto the models folder, then run this again.")
    exe = find_ollama() or sys.exit("Ollama is not installed: https://ollama.com/download")
    print("First run: adding the model to the private Ollama store (one-time, about a minute)...")
    done = subprocess.run([exe, "create", MODEL_NAME, "-f", str(MODELFILE)], cwd=MODELS_DIR,
                          env={**os.environ, "OLLAMA_HOST": OLLAMA_HOST})
    if done.returncode != 0:
        sys.exit("Could not add the model to Ollama (see the messages above).")


_loading = threading.Event()


def warm_up() -> None:
    """Load the model into GPU memory now, so the first answer starts quickly."""
    _loading.set()
    try:
        ollama_json("/api/generate", {"model": MODEL_NAME, "stream": False}, timeout=600)
    except (OSError, ValueError) as e:
        print(f"(Could not pre-load the model: {e})")
    finally:
        _loading.clear()


def model_status() -> dict:
    if not ollama_is_up():
        return {"state": "offline", "text": "Model server offline"}
    if _loading.is_set():
        return {"state": "loading", "text": "Loading model into the GPU..."}
    try:
        loaded = [m for m in ollama_json("/api/ps", timeout=5).get("models", [])
                  if m.get("name", "").split(":")[0] == MODEL_NAME]
    except (OSError, ValueError):
        loaded = []
    if not loaded:
        return {"state": "idle", "text": "Ready (model loads on first message)"}
    gpu = round(100 * loaded[0].get("size_vram", 0) / max(loaded[0].get("size", 1), 1))
    return {"state": "ready", "text": "Ready - running fully on GPU" if gpu >= 99 else f"Ready - {gpu}% on GPU"}


# ------------------------------------------------------------------ chat logic
def system_prompt() -> str:
    """The SYSTEM text from the Modelfile (one source of truth) plus today's date."""
    match = re.search(r'^SYSTEM\s+"""(.*?)"""', MODELFILE.read_text(encoding="utf-8"), re.S | re.M)
    if not match:
        return ""
    return f"{match.group(1).strip()}\n\nToday's date is {dt.date.today():%A, %d %B %Y}."


def clean_messages(raw) -> list[dict]:
    """Validate the chat history sent by the page and trim it to fit the context window."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("'messages' must be a non-empty list")
    msgs = []
    for m in raw:
        if not (isinstance(m, dict) and m.get("role") in ("user", "assistant")
                and isinstance(m.get("content"), str)):
            raise ValueError("Each message needs a role (user or assistant) and text content.")
        if m["content"].strip():
            msgs.append({"role": m["role"], "content": m["content"]})
    if not msgs or msgs[-1]["role"] != "user":
        raise ValueError("The last message must come from the user.")
    if len(msgs[-1]["content"]) > MAX_MESSAGE_CHARS:
        raise ValueError(f"That message is too long for this small model "
                         f"(max {MAX_MESSAGE_CHARS:,} characters). Please send a shorter piece.")
    kept, used = [], 0
    for m in reversed(msgs):                 # keep the most recent turns that fit
        used += len(m["content"])
        if kept and used > HISTORY_CHAR_BUDGET:
            break
        kept.append(m)
    kept.reverse()
    while kept[0]["role"] != "user":         # never start with an assistant turn
        kept.pop(0)
    return kept


def ollama_error_text(err: urllib.error.HTTPError) -> str:
    try:
        return json.loads(err.read()).get("error") or f"Model server error ({err.code})"
    except ValueError:
        return f"Model server error ({err.code})"


def _error_line(text: str) -> bytes:
    return (json.dumps({"error": text}) + "\n").encode()


def _stream_chat(payload: dict):
    """Yield the JSON lines Ollama streams for one /api/chat call. Connection errors raise;
    a failure half-way becomes an error line, so the page can show it."""
    req = urllib.request.Request(f"http://{OLLAMA_HOST}/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        while True:
            try:
                line = resp.readline()
            except OSError as e:
                yield _error_line(f"The model stopped unexpectedly ({e}).")
                return
            if not line:
                return
            yield line


def chat_stream(messages: list[dict], mode: dict):
    """One chat turn, streamed as Ollama JSON lines (bytes). Used by the web page and the benchmark.

    Small thinking models sometimes put the whole answer inside their reasoning and stop without
    a visible reply. Then we ask once more, without thinking, handing the model its own notes,
    so the user always gets an answer."""
    system = system_prompt()
    convo = ([{"role": "system", "content": system}] if system else []) + messages
    payload = {"model": MODEL_NAME, "stream": True, "think": mode["think"],
               "options": mode["options"], "messages": convo}
    thinking, answered, held = [], False, None
    first = _stream_chat(payload)
    for line in first:
        try:
            chunk = json.loads(line)
        except ValueError:
            chunk = {}
        msg = chunk.get("message") or {}
        thinking.append(msg.get("thinking") or "")
        answered = answered or bool((msg.get("content") or "").strip())
        if chunk.get("done") and mode["think"] and not answered and "".join(thinking).strip():
            held = chunk                     # don't finish yet: recover the answer below
            break
        yield line
    first.close()
    if held is None:
        return
    notes = "".join(thinking).strip()[-6000:]
    retry = {**payload, "think": False, "options": MODES["quick"]["options"],
             "messages": convo + [{"role": "user", "content": "Here are your notes on my question:\n\n"
                                   + notes + "\n\nUsing them, please write your final answer to my question now."}]}
    try:
        for line in _stream_chat(retry):
            try:
                chunk = json.loads(line)
            except ValueError:
                chunk = {}
            if chunk.get("done"):            # report the work of both calls in the final stats
                for key in ("eval_count", "eval_duration", "total_duration"):
                    chunk[key] = chunk.get(key, 0) + held.get(key, 0)
                chunk["recovered"] = True
                line = (json.dumps(chunk) + "\n").encode()
            yield line
    except OSError as e:
        yield _error_line(f"Could not finish the answer ({e}).")


# ------------------------------------------------------------------ web server
class AppServer(ThreadingHTTPServer):
    # Python's default (True) lets a second copy of the app silently share the port on Windows.
    allow_reuse_address = os.name != "nt"


class Handler(SimpleHTTPRequestHandler):
    # Explicit types: on some Windows PCs the registry maps .js to text/plain.
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                      ".html": "text/html", ".js": "text/javascript", ".css": "text/css",
                      ".svg": "image/svg+xml", ".json": "application/json"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def log_message(self, *args):            # keep the console quiet
        pass

    def list_directory(self, path):          # no folder listings
        self.send_error(404)
        return None

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/config":
            return self.send_json(200, {"name": APP_NAME, "model": MODEL_LABEL})
        if path == "/api/status":
            return self.send_json(200, model_status())
        return super().do_GET()

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/chat":
            return self.send_json(404, {"error": "Not found"})
        # JSON only: a plain cross-site form post cannot use this content type.
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            return self.send_json(415, {"error": "Send JSON"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY_BYTES:
                return self.send_json(413, {"error": "Request too large"})
            body = json.loads(self.rfile.read(length))
            messages = clean_messages(body.get("messages"))
            mode = MODES.get(body.get("mode"), MODES["quick"])
        except (ValueError, AttributeError) as e:
            return self.send_json(400, {"error": str(e)})

        stream = chat_stream(messages, mode)
        try:
            first = next(stream, b"")        # opens the connection, so start-up errors can still be reported
        except urllib.error.HTTPError as e:
            return self.send_json(502, {"error": ollama_error_text(e)})
        except OSError:
            return self.send_json(503, {"error": "The model server is not running. Please restart the app."})
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        try:
            for line in itertools.chain([first], stream):   # one JSON object per line
                self.wfile.write(line)
                self.wfile.flush()
        except OSError:                      # Stop pressed or tab closed
            pass
        finally:
            stream.close()                   # closes the connection to Ollama, which stops the model


def main() -> None:
    print(f"Starting {APP_NAME}...")
    proc = start_ollama()
    try:
        ensure_model()
        try:
            httpd = AppServer((WEB_HOST, WEB_PORT), Handler)
        except OSError:
            print(f"Port {WEB_PORT} is busy. Is the app already open at http://{WEB_HOST}:{WEB_PORT} ?")
            return
        threading.Thread(target=warm_up, daemon=True).start()
        url = f"http://{WEB_HOST}:{WEB_PORT}"
        print(f"\nReady! Chat at {url}\nKeep this window open while you chat. Close it or press Ctrl+C to stop.\n")
        if "--no-browser" not in sys.argv:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("Stopping...")
        finally:
            httpd.server_close()
    finally:
        stop_ollama(proc)


if __name__ == "__main__":
    main()
