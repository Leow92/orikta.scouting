/* orikta.scouting — chat frontend
 *
 * Talks to the FastAPI backend (server.py):
 *   POST /api/chat  — SSE stream of progress events, then one result event
 *   GET  /api/conversations, /api/auth/check, POST /api/login
 */

"use strict";

// ------------------------------------------------------------------ //
// State                                                               //
// ------------------------------------------------------------------ //
const state = {
  anon: false,
  messages: [],                       // {role, content(raw), elapsed, mode, logs}
  conversationId: null,
  busy: false,
  fastPreview: localStorage.getItem("orikta_fast") === "1",
  verbose: localStorage.getItem("orikta_verbose") === "1",
};

const SUGGESTIONS = [
  "Désiré Doué est blessé, qui peut le remplacer en Ligue 1 ?",
  "Compare Mbappe et Yamal, qui fait une meilleure saison ?",
  "Trouve les 5 meilleurs defenseurs centraux de Premier League",
  "Qui sont les 10 meilleurs buteurs des 5 grands championnats ?",
];

const TYPEWRITER_Q = [
  "Is Mbappe better as a number 9 or as a left winger?",
  "Who fits a transition play style better — Bellingham or Vinícius Jr.?",
  "Is Bellingham better as a box-to-box or a deep-lying playmaker?",
  "Who would thrive more in a crossing-heavy system — Saka or Salah?",
  "Can Pedri adapt to a high-press system?",
  "Should we sign Haaland or Mbappé for a possession-based side?",
  "Is Yamal ready to lead the line at a Champions League club?",
  "Who fits a low-block counter-attack better — Osimhen or Lukaku?",
  "Is Tchouaméni better suited as a pivot or a box-to-box midfielder?",
  "Find the best U21 left-backs in Ligue 1",
  "Compare Pedri vs Bellingham for a 4-3-3 pressing system",
  "Which striker profiles best for a false 9 role?",
  "Is Vinicius Jr. better suited for counter-attack or possession play?",
];

const LEVEL_ICON = { info: "ℹ️", success: "✅", warning: "⚠️", error: "❌" };

// ------------------------------------------------------------------ //
// DOM helpers                                                         //
// ------------------------------------------------------------------ //
const $ = (id) => document.getElementById(id);
const messagesEl = $("messages");
const chatScroll = $("chatScroll");
const inputEl = $("input");
const sendBtn = $("sendBtn");

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function scrollBottom() {
  chatScroll.scrollTop = chatScroll.scrollHeight;
}

// ------------------------------------------------------------------ //
// Auth                                                                //
// ------------------------------------------------------------------ //
function showLogin() {
  $("loginOverlay").hidden = false;
  $("loginUser").focus();
}

function enterTrial() {
  state.anon = true;
  $("trialBanner").hidden = false;
  $("chatHistory").innerHTML =
    '<p class="muted">Sign in to keep your history.</p>';
}

function leaveTrial() {
  state.anon = false;
  $("trialBanner").hidden = true;
}

async function checkAuth() {
  try {
    const res = await fetch("/api/auth/check");
    if (res.status === 401) { enterTrial(); return false; }
    if (res.ok) {
      const d = await res.json();
      const adminLink = document.getElementById("adminLink");
      if (adminLink) adminLink.hidden = !d.is_owner;
    }
    return res.ok;
  } catch {
    return false;
  }
}

async function handleLogin(ev) {
  ev.preventDefault();
  $("loginError").hidden = true;
  const res = await fetch("/api/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      user: $("loginUser").value.trim(),
      password: $("loginPass").value,
    }),
  });
  if (res.ok) {
    $("loginOverlay").hidden = true;
    $("loginPass").value = "";
    leaveTrial();
    refreshHistory();
  } else {
    $("loginError").hidden = false;
  }
}

// ------------------------------------------------------------------ //
// Chat history                                                        //
// ------------------------------------------------------------------ //
function timeAgo(ts) {
  const s = Math.max(0, Math.floor(Date.now() / 1000 - ts));
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  if (s < 7 * 86400) return `${Math.floor(s / 86400)}d ago`;
  return new Date(ts * 1000).toLocaleDateString();
}

async function refreshHistory() {
  try {
    if (state.anon) return;
    const res = await fetch("/api/conversations");
    if (res.status === 401) { if (!state.anon) showLogin(); return; }
    if (!res.ok) return;
    const data = await res.json();
    const box = $("chatHistory");
    box.innerHTML = "";
    const convs = data.conversations || [];
    if (!convs.length) {
      box.appendChild(el("p", "muted", "No conversations yet."));
      return;
    }
    for (const c of convs) {
      const item = el("div", "history-item");
      if (c.id === state.conversationId) item.classList.add("active");
      const btn = el("button", "history-load");
      btn.appendChild(el("span", "history-title", c.title));
      btn.appendChild(el("span", "history-when", timeAgo(c.updated_at)));
      btn.addEventListener("click", () => loadConversation(c.id));
      const del = el("button", "history-delete", "×");
      del.title = "Delete conversation";
      del.addEventListener("click", async (e) => {
        e.stopPropagation();
        await deleteConversation(c.id);
      });
      item.appendChild(btn);
      item.appendChild(del);
      box.appendChild(item);
    }
  } catch { /* sidebar is non-critical */ }
}

async function loadConversation(id) {
  if (state.busy) return;
  try {
    const res = await fetch(`/api/conversations/${id}`);
    if (res.status === 401) { showLogin(); return; }
    if (!res.ok) return;
    const conv = await res.json();
    newChatState();
    state.conversationId = conv.id;
    for (const m of conv.messages) {
      if (m.role === "user") {
        appendUserMsg(m.content);
        state.messages.push({ role: "user", content: m.content });
      } else {
        appendAssistantMsg(m);
        state.messages.push({
          role: "assistant", content: m.content,
          elapsed: m.elapsed, mode: m.mode, logs: m.logs,
        });
      }
    }
    closeSidebar();
    refreshHistory();
  } catch { /* ignore */ }
}

async function deleteConversation(id) {
  try {
    const res = await fetch(`/api/conversations/${id}`, { method: "DELETE" });
    if (res.status === 401) { showLogin(); return; }
    if (res.ok && id === state.conversationId) newChatState();
    refreshHistory();
  } catch { /* ignore */ }
}

// ------------------------------------------------------------------ //
// Rendering                                                           //
// ------------------------------------------------------------------ //
function fmtLogs(logs) {
  return (logs || [])
    .map((e) => `[+${Number(e.elapsed).toFixed(2).padStart(6)}s] ` +
      `${LEVEL_ICON[e.level] || "ℹ️"}  ${e.message}`)
    .join("\n");
}

function appendUserMsg(text) {
  const row = el("div", "msg msg-user");
  const bubble = el("div", "bubble", text);
  row.appendChild(bubble);
  messagesEl.appendChild(row);
  scrollBottom();
}

/** Insert HTML and execute any <script> tags it contains (plotly). */
function insertWithScripts(container, html) {
  const tpl = document.createElement("template");
  tpl.innerHTML = html.trim();
  container.appendChild(tpl.content);
  container.querySelectorAll("script").forEach((old) => {
    const s = document.createElement("script");
    for (const a of old.attributes) s.setAttribute(a.name, a.value);
    s.textContent = old.textContent;
    old.replaceWith(s);
  });
}

function buildBodyAndMeta(ev, div) {
  const body = el("div", "body");
  for (const seg of ev.body_segments || []) {
    if (seg.type === "md") {
      const block = el("div", "md-block");
      block.innerHTML = seg.html;
      body.appendChild(block);
    } else if (seg.type === "plotly") {
      const block = el("div", "plotly-block");
      insertWithScripts(block, seg.html);
      body.appendChild(block);
    }
  }
  div.appendChild(body);

  const meta = el("div", "meta");
  if (ev.elapsed) {
    meta.appendChild(el("span", null,
      `${ev.elapsed}s · ${ev.mode === "fast" ? "Fast" : "Full"}`));
  }
  if (ev.rewritten) {
    const r = el("span", null, `standalone: ${ev.rewritten}`);
    r.title = "Follow-up resolved into a standalone question";
    meta.appendChild(r);
  }
  if (ev.logs && ev.logs.length) {
    const d = el("details");
    d.appendChild(el("summary", null, "Pipeline logs"));
    const pre = el("pre", null, fmtLogs(ev.logs));
    d.appendChild(pre);
    meta.appendChild(d);
  }
  if (meta.childNodes.length) div.appendChild(meta);
}

function appendAssistantMsg(ev) {
  const div = el("div", "msg assistant");

  if (ev.answer_html) {
    const ans = el("div", "answer");
    ans.innerHTML = ev.answer_html;
    div.appendChild(ans);
  }

  buildBodyAndMeta(ev, div);
  messagesEl.appendChild(div);
  scrollBottom();
}

// ------------------------------------------------------------------ //
// Live answer streaming — the answer arrives token by token and is    //
// rendered into a bubble at the top of the message; the final        //
// result event replaces it with the fully rendered deliverable       //
// (citation pills + report body) and pins the viewport to the        //
// answer, not to the bottom of the report.                           //
// ------------------------------------------------------------------ //
let liveAnswer = null;

/** Minimal markdown for the constrained answer format: paragraphs and
 * "- " bullets.  The final payload re-renders server-side anyway. */
function renderAnswerMd(text) {
  const esc = text.replace(/&/g, "&amp;")
    .replace(/</g, "&lt;").replace(/>/g, "&gt;");
  let html = "";
  let inList = false;
  for (const line of esc.split("\n")) {
    const m = line.match(/^\s*-\s+(.*)$/);
    if (m) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${m[1]}</li>`;
    } else {
      if (inList) { html += "</ul>"; inList = false; }
      if (line.trim()) html += `<p>${line}</p>`;
    }
  }
  if (inList) html += "</ul>";
  return html;
}

function streamAnswer(status, text) {
  if (!liveAnswer) {
    status.div.remove();
    const div = el("div", "msg assistant");
    const ans = el("div", "answer streaming");
    div.appendChild(ans);
    messagesEl.appendChild(div);
    liveAnswer = { div, ans, raw: "" };
  }
  liveAnswer.raw += text;
  liveAnswer.ans.innerHTML = renderAnswerMd(liveAnswer.raw);
  liveAnswer.ans.scrollIntoView({ block: "end" });
}

function finalizeLiveAnswer(ev) {
  const div = liveAnswer.div;
  liveAnswer = null;
  div.innerHTML = "";
  if (ev.answer_html) {
    const ans = el("div", "answer");
    ans.innerHTML = ev.answer_html;
    div.appendChild(ans);
  }
  buildBodyAndMeta(ev, div);
  // show the deliverable from the top — the answer, not the report's end
  div.scrollIntoView({ block: "start" });
}

function appendStatus() {
  const div = el("div", "status");
  const head = el("div", "status-head");
  head.appendChild(el("span", "pulse"));
  const thinking = el("span", "thinking", "Orikta — starting…");
  head.appendChild(thinking);
  div.appendChild(head);
  const logs = el("pre", null, "");
  logs.hidden = !state.verbose;
  div.appendChild(logs);
  messagesEl.appendChild(div);
  scrollBottom();
  return { div, thinking, logs };
}

function updateStatus(status, ev) {
  status.thinking.innerHTML = ev.thinking || "Orikta — working…";
  if (state.verbose && ev.logs && ev.logs.length) {
    status.logs.hidden = false;
    status.logs.textContent = fmtLogs(ev.logs);
    status.logs.scrollTop = status.logs.scrollHeight;
  }
  scrollBottom();
}

function renderError(status, message) {
  status.div.classList.add("error");
  status.thinking.textContent = "Failed — " + message;
  status.logs.hidden = true;
}

// ------------------------------------------------------------------ //
// Chat flow                                                           //
// ------------------------------------------------------------------ //
async function send(text) {
  text = (text || "").trim();
  if (!text || state.busy) return;

  state.busy = true;
  sendBtn.disabled = true;
  $("emptyState").style.display = "none";

  const history = state.messages.map((m) => ({ role: m.role, content: m.content }));
  appendUserMsg(text);
  state.messages.push({ role: "user", content: text });
  const status = appendStatus();
  const conversationIdAtSend = state.conversationId;

  let done = false;
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: text,
        history,
        fast_preview: state.fastPreview,
        conversation_id: conversationIdAtSend,
      }),
    });
    if (res.status === 401) { showLogin(); return; }
    if (res.status === 413 || res.status === 429) {
      const d = await res.json().catch(() => ({}));
      renderError(status, d.detail || "Request rejected");
      if (res.status === 429 && String(d.detail || "").includes("Trial")) {
        showLogin();
      }
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { done: rdone, value } = await reader.read();
      if (rdone) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) !== -1) {
        const chunk = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        const line = chunk.split("\n").find((l) => l.startsWith("data:"));
        if (!line) continue;
        const ev = JSON.parse(line.slice(5).trim());
        if (ev.type === "progress") {
          updateStatus(status, ev);
        } else if (ev.type === "answer_delta") {
          streamAnswer(status, ev.text || "");
        } else if (ev.type === "result") {
          done = true;
          status.div.remove();
          if (liveAnswer) {
            finalizeLiveAnswer(ev);
          } else {
            appendAssistantMsg(ev);
          }
          state.messages.push({
            role: "assistant",
            content: ev.content,
            elapsed: ev.elapsed,
            mode: ev.mode,
            logs: ev.logs,
          });
          if (ev.conversation_id) state.conversationId = ev.conversation_id;
          refreshHistory();
        } else if (ev.type === "error") {
          done = true;
          if (liveAnswer) {
            liveAnswer.div.remove();
            liveAnswer = null;
            messagesEl.appendChild(status.div);   // status was removed by the stream
          }
          renderError(status, ev.message || "unknown error");
          if (ev.conversation_id) state.conversationId = ev.conversation_id;
          refreshHistory();
        }
      }
    }
  } catch {
    if (!done) renderError(status, "connection lost — please retry.");
  } finally {
    state.busy = false;
    sendBtn.disabled = !inputEl.value.trim();
  }
}

// ------------------------------------------------------------------ //
// Composer: auto-grow, Enter to send, typewriter placeholder           //
// ------------------------------------------------------------------ //
function autoGrow() {
  inputEl.style.height = "auto";
  inputEl.style.height = Math.min(inputEl.scrollHeight, 160) + "px";
}

function setSendEnabled() {
  sendBtn.disabled = state.busy || !inputEl.value.trim();
}

function startTypewriter() {
  const BASE = inputEl.getAttribute("data-base-placeholder") ||
    inputEl.getAttribute("placeholder");
  inputEl.setAttribute("data-base-placeholder", BASE);
  let qi = 0, ci = 0, del = false;

  function tick() {
    if (document.activeElement === inputEl || inputEl.value) {
      inputEl.placeholder = BASE;
      setTimeout(tick, 400);
      return;
    }
    const q = TYPEWRITER_Q[qi];
    if (!del) {
      if (ci < q.length) {
        inputEl.placeholder = q.slice(0, ++ci);
        setTimeout(tick, 52 + Math.random() * 36);
      } else {
        setTimeout(() => { del = true; tick(); }, 2200);
      }
    } else {
      if (ci > 0) {
        inputEl.placeholder = q.slice(0, --ci);
        setTimeout(tick, 26 + Math.random() * 18);
      } else {
        del = false;
        qi = (qi + 1) % TYPEWRITER_Q.length;
        setTimeout(tick, 450);
      }
    }
  }
  setTimeout(tick, 900);
}

// ------------------------------------------------------------------ //
// Init                                                                //
// ------------------------------------------------------------------ //
function renderSuggestions() {
  const box = $("suggestions");
  box.innerHTML = "";
  for (const s of SUGGESTIONS) {
    const btn = el("button", "suggestion", s);
    btn.addEventListener("click", () => send(s));
    box.appendChild(btn);
  }
}

function bindEvents() {
  inputEl.addEventListener("input", () => { autoGrow(); setSendEnabled(); });
  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      const v = inputEl.value;
      inputEl.value = "";
      autoGrow();
      send(v);
    }
  });
  sendBtn.addEventListener("click", () => {
    const v = inputEl.value;
    inputEl.value = "";
    autoGrow();
    send(v);
  });

  $("fastPreview").checked = state.fastPreview;
  $("verboseLogs").checked = state.verbose;
  $("fastPreview").addEventListener("change", (e) => {
    state.fastPreview = e.target.checked;
    localStorage.setItem("orikta_fast", e.target.checked ? "1" : "0");
  });
  $("verboseLogs").addEventListener("change", (e) => {
    state.verbose = e.target.checked;
    localStorage.setItem("orikta_verbose", e.target.checked ? "1" : "0");
  });

  $("newChat").addEventListener("click", () => {
    newChatState();
    closeSidebar();
    refreshHistory();
  });

  $("menuBtn").addEventListener("click", () => {
    $("sidebar").classList.add("open");
    $("sidebarBackdrop").classList.add("show");
  });
  $("sidebarClose").addEventListener("click", closeSidebar);
  $("sidebarBackdrop").addEventListener("click", closeSidebar);

  $("loginCard").addEventListener("submit", handleLogin);
}

function closeSidebar() {
  $("sidebar").classList.remove("open");
  $("sidebarBackdrop").classList.remove("show");
}

// ------------------------------------------------------------------ //
// Citation panel — one interaction for all citations:                //
// click a green citation → panel shows the exact evidence           //
//   · answer pill  → the cited source chunk (rendered excerpt)      //
//   · metric pill  → the exact table row                            //
// ------------------------------------------------------------------ //
function openPanel(kicker, title, buildBody) {
  $("sourcePanelKicker").textContent = kicker;
  $("sourcePanelTitle").textContent = title;
  const body = $("sourcePanelBody");
  body.innerHTML = "";
  buildBody(body);
  $("sourcePanel").classList.add("open");
  $("sourcePanelBackdrop").classList.add("show");
  document.body.classList.add("panel-open");
}

function closeSourcePanel() {
  $("sourcePanel").classList.remove("open");
  $("sourcePanelBackdrop").classList.remove("show");
  document.body.classList.remove("panel-open");
}

function findMetricRow(msg, want, val) {
  // pass 1 — exact cell match (analyze/compare metric tables), or an
  // inline "Name (XXp)" reference matching the cited value (discover)
  const withVal = val ? `${want} (${val}p)` : null;
  for (const tr of msg.querySelectorAll("table tr")) {
    for (const cell of tr.querySelectorAll("td, th")) {
      const t = cell.textContent.toLowerCase();
      if (t.trim() === want || (withVal && t.includes(withVal))) return tr;
    }
  }
  // pass 2 — any cell containing the metric name
  for (const tr of msg.querySelectorAll("table tr")) {
    for (const cell of tr.querySelectorAll("td, th")) {
      if (cell.textContent.toLowerCase().includes(want)) return tr;
    }
  }
  return null;
}

document.addEventListener("click", (e) => {
  const metric = e.target.closest(".orikta-metric");
  if (metric) {
    const msg = metric.closest(".msg");
    const want = (metric.dataset.metric || "").toLowerCase().trim();
    const val = metric.dataset.value || "";
    const row = msg && want ? findMetricRow(msg, want, val) : null;
    if (row) {
      openPanel("Metric", metric.dataset.metric, (body) => {
        // the exact row, with its table's header for context
        const table = row.closest("table");
        const header = table ? table.querySelector("thead tr") : null;
        const mini = el("table");
        if (header) mini.appendChild(header.cloneNode(true));
        mini.appendChild(row.cloneNode(true));
        body.appendChild(mini);
      });
    }
    return;
  }

  if (e.target.closest("#sourcePanelClose") ||
      e.target.id === "sourcePanelBackdrop") {
    closeSourcePanel();
  }
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeSourcePanel();
});

function newChatState() {
  state.messages = [];
  state.conversationId = null;
  messagesEl.innerHTML = "";
  $("emptyState").style.display = "";
}

async function init() {
  bindEvents();
  renderSuggestions();
  startTypewriter();
  const authed = await checkAuth();
  if (authed) refreshHistory();
}

init();


// ------------------------------------------------------------------ //
// Trial banner + access request                                       //
// ------------------------------------------------------------------ //
$("trialSignin").addEventListener("click", showLogin);
$("trialRequest").addEventListener("click", () => {
  showLogin();
  $("loginCard").hidden = true;
  $("requestCard").hidden = false;
});
$("showRequest").addEventListener("click", () => {
  $("loginCard").hidden = true;
  $("requestCard").hidden = false;
});
$("backToLogin").addEventListener("click", () => {
  $("requestCard").hidden = true;
  $("loginCard").hidden = false;
});
$("continueTrial").addEventListener("click", () => {
  $("loginOverlay").hidden = true;
});

$("requestCard").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("reqError").hidden = true;
  $("reqOk").hidden = true;
  const res = await fetch("/api/access-request", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name: $("reqName").value.trim(),
      email: $("reqEmail").value.trim(),
      message: $("reqMessage").value.trim(),
    }),
  });
  if (res.ok) {
    $("reqOk").hidden = false;
    $("reqName").value = ""; $("reqEmail").value = ""; $("reqMessage").value = "";
  } else {
    const d = await res.json().catch(() => ({}));
    $("reqError").textContent = d.detail || "Could not send request";
    $("reqError").hidden = false;
  }
});
