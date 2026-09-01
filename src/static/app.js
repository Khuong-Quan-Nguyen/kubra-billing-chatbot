const chatEl = document.getElementById("chat");
const formEl = document.getElementById("composer");
const inputEl = document.getElementById("input");
const sendEl = document.getElementById("send");
const chipsEl = document.getElementById("suggestions");
const dotEl = document.getElementById("status-dot");
const statusTextEl = document.getElementById("status-text");

function scrollToBottom() {
  chatEl.scrollTop = chatEl.scrollHeight;
}

/** Append a message bubble. Returns the element so it can be replaced later. */
function addMessage(role, text, extraClass) {
  const msg = document.createElement("div");
  msg.className = "msg " + role + (extraClass ? " " + extraClass : "");

  if (role === "bot") {
    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = "\u{1F916}";
    msg.appendChild(avatar);
  }

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  // The API returns paragraphs separated by blank lines.
  String(text).split(/\n\n+/).forEach((para) => {
    const p = document.createElement("p");
    p.textContent = para;
    bubble.appendChild(p);
  });

  msg.appendChild(bubble);
  chatEl.appendChild(msg);
  scrollToBottom();
  return msg;
}

function addTyping() {
  const msg = document.createElement("div");
  msg.className = "msg bot";
  msg.innerHTML =
    '<div class="avatar">\u{1F916}</div>' +
    '<div class="bubble"><div class="typing"><span></span><span></span><span></span></div></div>';
  chatEl.appendChild(msg);
  scrollToBottom();
  return msg;
}

/** Confidence score + cited FAQ questions, appended under a bot bubble. */
function addMeta(msgEl, confidence, sources) {
  const bubble = msgEl.querySelector(".bubble");
  const meta = document.createElement("div");
  meta.className = "meta";

  const pct = Math.round((confidence || 0) * 100);
  const conf = document.createElement("div");
  conf.className = "confidence";
  conf.innerHTML =
    '<span>Confidence</span><span class="bar"><i style="width:' +
    pct +
    '%"></i></span><span>' +
    pct +
    "%</span>";
  meta.appendChild(conf);

  if (sources && sources.length) {
    const label = document.createElement("div");
    label.textContent = "Sources";
    meta.appendChild(label);

    const ul = document.createElement("ul");
    ul.className = "sources";
    sources.forEach((s) => {
      const li = document.createElement("li");
      li.textContent = s;
      ul.appendChild(li);
    });
    meta.appendChild(ul);
  }

  bubble.appendChild(meta);
  scrollToBottom();
}

async function ask(question) {
  addMessage("user", question);
  inputEl.value = "";
  sendEl.disabled = true;
  const typing = addTyping();

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });

    typing.remove();

    if (!res.ok) {
      const detail = await res.json().catch(() => ({}));
      addMessage("bot", detail.detail || "Request failed (" + res.status + ").", "error");
      return;
    }

    const data = await res.json();
    const msg = addMessage("bot", data.response);
    addMeta(msg, data.confidence, data.sources);
  } catch (err) {
    typing.remove();
    addMessage("bot", "Could not reach the server. Is the API running?", "error");
  } finally {
    sendEl.disabled = false;
    inputEl.focus();
  }
}

formEl.addEventListener("submit", (e) => {
  e.preventDefault();
  const question = inputEl.value.trim();
  if (question) ask(question);
});

/** Health badge + suggestion chips, both sourced from the API. */
async function init() {
  try {
    const health = await fetch("/health").then((r) => r.json());
    dotEl.classList.add("ok");
    const generator =
      health.generator === "template" ? "template mode" : health.generator;
    statusTextEl.textContent = health.faq_count + " topics · " + generator;
  } catch {
    dotEl.classList.add("err");
    statusTextEl.textContent = "API offline";
    return;
  }

  try {
    const faq = await fetch("/faq").then((r) => r.json());
    faq.topics.slice(0, 6).forEach((topic) => {
      const chip = document.createElement("button");
      chip.className = "chip";
      chip.type = "button";
      chip.textContent = topic;
      chip.addEventListener("click", () => ask(topic));
      chipsEl.appendChild(chip);
    });
  } catch {
    /* chips are optional */
  }
}

init();
inputEl.focus();
