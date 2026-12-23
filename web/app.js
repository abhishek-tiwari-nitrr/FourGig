/* FourGig - chat page logic. Plain JavaScript, no build step. */
(() => {
  "use strict";

  const STORE_KEY = "fourgig.chat.v1";
  const MODE_HINTS = {
    quick: "Fast answers for everyday questions.",
    think: "Slower, but much better at math, logic and tricky questions.",
  };

  const $ = (sel) => document.querySelector(sel);
  const scrollEl = $("#scroll");
  const listEl = $("#messages");
  const welcomeEl = $("#welcome");
  const formEl = $("#composer");
  const inputEl = $("#input");
  const sendBtn = $("#send");
  const stopBtn = $("#stop");
  const statusEl = $("#status");

  let messages = [];       // {role, content, thinking?, mode?, stats?, error?, stopped?, thoughtFor?}
  let mode = "quick";
  let controller = null;   // AbortController of the answer being written

  /* ---------- markdown: marked + DOMPurify (both kept in web/vendor) ---------- */
  marked.use({ gfm: true });
  DOMPurify.addHook("afterSanitizeAttributes", (node) => {
    if (node.tagName === "A") {
      node.setAttribute("target", "_blank");
      node.setAttribute("rel", "noopener noreferrer");
    }
  });

  function renderMarkdown(el, text) {
    el.innerHTML = DOMPurify.sanitize(marked.parse(text));
    for (const pre of el.querySelectorAll("pre")) {
      const code = pre.innerText;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "copy-code";
      btn.textContent = "Copy";
      btn.addEventListener("click", () => copyText(code, btn));
      pre.appendChild(btn);
    }
  }

  async function copyText(text, btn) {
    const label = btn.textContent;
    try {
      await navigator.clipboard.writeText(text);
      btn.textContent = "Copied!";
    } catch {
      btn.textContent = "Couldn't copy";
    }
    setTimeout(() => { btn.textContent = label; }, 1500);
  }

  /* ---------- drawing messages ---------- */
  const secondsSince = (t) => Math.max(1, Math.round((Date.now() - t) / 1000));
  const span = (text) => Object.assign(document.createElement("span"), { textContent: text });

  function buildMessage(m) {
    const el = document.createElement("article");
    el.className = `msg ${m.role}`;
    if (m.role === "user") {
      const bubble = document.createElement("div");
      bubble.className = "bubble";
      bubble.textContent = m.content;          // shown exactly as typed
      el.appendChild(bubble);
      return el;
    }
    el.innerHTML = `<div class="avatar" aria-hidden="true">4</div>
      <div class="body">
        <details class="thinking" hidden><summary></summary><div class="thinking-text"></div></details>
        <div class="answer md"></div>
        <div class="extra"></div>
      </div>`;
    paintAssistant(el, m);
    return el;
  }

  function paintAssistant(el, m) {
    const think = el.querySelector(".thinking");
    const answer = el.querySelector(".answer");
    const extra = el.querySelector(".extra");

    // 1) The model's reasoning (Think deeply mode), folded away unless the user opens it.
    if (m.thinking) {
      const thinkingNow = m.live && !m.content;
      const secs = m.thoughtFor ?? secondsSince(m.startedAt);
      think.hidden = false;
      think.classList.toggle("live", thinkingNow);
      think.querySelector("summary").textContent = thinkingNow
        ? `Thinking… ${secs}s (click to watch)`
        : `Thought for ${secs} second${secs === 1 ? "" : "s"}`;
      const box = think.querySelector(".thinking-text");
      const followEnd = box.scrollHeight - box.scrollTop - box.clientHeight < 30;
      // Qwen3.5-4B ends its reasoning with a stray "cw" (a learned quirk, ~95% likely); hide it.
      box.textContent = m.thinking.trim().replace(/([.!?*])cw$/, "$1");
      if (followEnd) box.scrollTop = box.scrollHeight;
    }

    // 2) The answer.
    if (m.content) renderMarkdown(answer, m.content.trimStart());
    else if (m.live && !m.thinking) answer.innerHTML = '<span class="typing" aria-label="Writing"><i></i><i></i><i></i></span>';
    else answer.replaceChildren();

    // 3) Under the answer: problems, or stats and a copy button.
    extra.replaceChildren();
    if (m.live) return;
    const isLast = messages[messages.length - 1] === m;
    if (m.error) {
      extra.appendChild(notice(`⚠️ ${m.error}`, "error", isLast && (() => retry(m))));
    } else if (!m.content) {
      extra.appendChild(notice(m.stopped ? "Stopped before answering."
        : "The model ran out of room before it could answer. Try again, or ask more simply.", "", isLast && (() => retry(m))));
    } else {
      const meta = document.createElement("div");
      meta.className = "meta";
      if (m.stopped) meta.appendChild(span("Stopped"));
      if (m.stats) {
        meta.append(span(`${m.stats.secs}s`), span(`${m.stats.tokens} tokens`), span(`${m.stats.tps} tokens/s`));
        if (m.stats.truncated) meta.appendChild(span("cut off at the length limit"));
      }
      meta.appendChild(span(m.mode === "think" ? "🧠 Think deeply" : "⚡ Quick"));
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.textContent = "Copy answer";
      copyBtn.addEventListener("click", () => copyText(m.content.trim(), copyBtn));
      meta.appendChild(copyBtn);
      extra.appendChild(meta);
    }
  }

  function notice(text, kind, onRetry) {
    const div = document.createElement("div");
    div.className = `notice ${kind}`;
    div.textContent = text;
    if (onRetry) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = "Try again";
      b.addEventListener("click", onRetry);
      div.appendChild(b);
    }
    return div;
  }

  const nearBottom = () => scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight < 140;

  function paintKeepingScroll(el, m) {
    const stick = nearBottom();
    paintAssistant(el, m);
    if (stick) scrollEl.scrollTop = scrollEl.scrollHeight;
  }

  let paintQueued = false;
  function repaint(el, reply) {                // at most one repaint per frame while streaming
    if (paintQueued) return;
    paintQueued = true;
    requestAnimationFrame(() => {
      paintQueued = false;
      if (reply.live) paintKeepingScroll(el, reply);
    });
  }

  function renderAll() {
    listEl.replaceChildren(...messages.map(buildMessage));
    welcomeEl.hidden = messages.length > 0;
    scrollEl.scrollTop = scrollEl.scrollHeight;
  }

  /* ---------- talking to the model ---------- */
  function send(text) {
    text = text.trim();
    if (!text || controller) return;
    messages.push({ role: "user", content: text });
    listEl.appendChild(buildMessage(messages[messages.length - 1]));
    inputEl.value = "";
    autosize();
    ask();
  }

  function retry(m) {
    if (controller || messages[messages.length - 1] !== m) return;
    messages.pop();
    listEl.lastElementChild?.remove();
    ask();
  }

  async function ask() {
    const history = messages
      .filter((m) => m.role === "user" || (m.content && !m.error))
      .map((m) => ({ role: m.role, content: m.content }));
    const reply = { role: "assistant", content: "", thinking: "", mode, live: true, startedAt: Date.now() };
    messages.push(reply);
    const el = buildMessage(reply);
    listEl.appendChild(el);
    welcomeEl.hidden = true;
    scrollEl.scrollTop = scrollEl.scrollHeight;
    setBusy(true);
    controller = new AbortController();
    const ticker = setInterval(() => repaint(el, reply), 1000);   // keeps the "Thinking… 12s" clock moving

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: history, mode: reply.mode }),
        signal: controller.signal,
      });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.error || `The app answered with an error (${res.status}).`);
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop();                  // keep a half-received line for the next round
        for (const line of lines) if (line.trim()) applyChunk(reply, JSON.parse(line));
        repaint(el, reply);
      }
      if (buffer.trim()) applyChunk(reply, JSON.parse(buffer));
      if (!reply.stats) reply.error = "The answer was cut off. Please try again.";
    } catch (err) {
      if (err.name === "AbortError") reply.stopped = true;
      else reply.error = /Failed to fetch|NetworkError|Load failed/i.test(err.message)
        ? "Can't reach the app. Is the start.bat window still open?"
        : err.message || String(err);
    } finally {
      clearInterval(ticker);
      controller = null;
      reply.live = false;
      if (reply.thinking && reply.thoughtFor == null) reply.thoughtFor = secondsSince(reply.startedAt);
      paintKeepingScroll(el, reply);
      setBusy(false);
      save();
    }
  }

  function applyChunk(reply, chunk) {         // one line of Ollama's streamed reply
    if (chunk.error) throw new Error(chunk.error);
    const msg = chunk.message || {};
    if (msg.thinking) reply.thinking += msg.thinking;
    if (msg.content) {
      if (!reply.content && reply.thinking && reply.thoughtFor == null) reply.thoughtFor = secondsSince(reply.startedAt);
      reply.content += msg.content;
    }
    if (chunk.done) {
      const genSeconds = (chunk.eval_duration || 0) / 1e9;
      reply.stats = {
        secs: Math.round((chunk.total_duration || 0) / 1e8) / 10,
        tokens: chunk.eval_count || 0,
        tps: genSeconds ? Math.round((chunk.eval_count / genSeconds) * 10) / 10 : 0,
        truncated: chunk.done_reason === "length",
      };
    }
  }

  /* ---------- small UI helpers ---------- */
  function setBusy(busy) {
    sendBtn.hidden = busy;
    stopBtn.hidden = !busy;
    sendBtn.disabled = !inputEl.value.trim();
  }

  function autosize() {
    inputEl.style.height = "auto";
    inputEl.style.height = `${Math.min(inputEl.scrollHeight, 200)}px`;
    sendBtn.disabled = !inputEl.value.trim();
  }

  function setMode(next) {
    mode = next === "think" ? "think" : "quick";
    for (const b of document.querySelectorAll(".modes [data-mode]")) {
      b.setAttribute("aria-checked", String(b.dataset.mode === mode));
    }
    $("#mode-hint").textContent = MODE_HINTS[mode];
    save();
  }

  function save() {
    try {
      const plain = messages.map(({ live, startedAt, ...m }) => m);
      localStorage.setItem(STORE_KEY, JSON.stringify({ messages: plain, mode }));
    } catch { /* storage disabled or full: the chat still works, it just isn't remembered */ }
  }

  function load() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORE_KEY) || "null");
      if (saved && Array.isArray(saved.messages)) {
        messages = saved.messages.filter((m) => m && ["user", "assistant"].includes(m.role) && typeof m.content === "string");
      }
      if (saved && saved.mode) mode = saved.mode;
    } catch {
      messages = [];
    }
  }

  async function refreshStatus() {
    try {
      const s = await (await fetch("/api/status", { cache: "no-store" })).json();
      statusEl.dataset.state = s.state;
      statusEl.textContent = s.text;
    } catch {
      statusEl.dataset.state = "offline";
      statusEl.textContent = "App offline - run start.bat";
    }
  }

  /* ---------- wiring ---------- */
  formEl.addEventListener("submit", (e) => { e.preventDefault(); send(inputEl.value); });
  inputEl.addEventListener("input", autosize);
  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      formEl.requestSubmit();
    }
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") controller?.abort(); });
  stopBtn.addEventListener("click", () => controller?.abort());
  for (const b of document.querySelectorAll(".modes [data-mode]")) b.addEventListener("click", () => setMode(b.dataset.mode));
  for (const b of document.querySelectorAll(".suggestions [data-prompt]")) {
    b.addEventListener("click", () => {
      if (b.dataset.mode) setMode(b.dataset.mode);
      send(b.dataset.prompt);
    });
  }
  $("#new-chat").addEventListener("click", () => {
    controller?.abort();
    messages = [];
    save();
    renderAll();
    inputEl.focus();
  });

  fetch("/api/config").then((r) => r.json()).then((c) => {
    $("#app-name").textContent = c.name;
    $("#model-label").textContent = c.model;
    document.title = c.name;
  }).catch(() => {});

  load();
  setMode(mode);
  renderAll();
  autosize();
  inputEl.focus();
  refreshStatus();
  setInterval(refreshStatus, 4000);
})();
