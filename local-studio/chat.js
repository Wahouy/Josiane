"use strict";
const $ = id => document.getElementById(id);
const input = $("question"), thread = $("thread");
const historyKey = "josianne.chat.v1";
let messages = [], busy = false, cancelled = false;
function status(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}
function save() {
  try { sessionStorage.setItem(historyKey, JSON.stringify(messages.slice(-60))); }
  catch { status("Historique indisponible après actualisation.", true); }
}
function add(role, text) {
  $("welcome").hidden = true;
  const item = document.createElement("article");
  item.className = role;
  item.textContent = text;
  thread.append(item);
  return item;
}
async function copyText(text) {
  try { await navigator.clipboard.writeText(text); status("Copié dans le presse-papiers."); }
  catch { status("Copie indisponible. Sélectionne le texte pour le copier.", true); }
}
function formatCode(item, text) {
  const fences = /^```([^\r\n`]*)\r?\n([\s\S]*?)^```[ \t]*\r?$/gm;
  const blocks = document.createDocumentFragment();
  let start = 0;
  for (const match of text.matchAll(fences)) {
    blocks.append(text.slice(start, match.index));
    const section = document.createElement("div");
    section.className = "snippet";
    const tools = document.createElement("div");
    tools.textContent = match[1].trim() || "Code";
    const copy = document.createElement("button");
    copy.textContent = "Copier le code";
    copy.onclick = () => copyText(match[2]);
    tools.append(copy);
    const pre = document.createElement("pre");
    pre.textContent = match[2];
    section.append(tools, pre);
    blocks.append(section);
    start = match.index + match[0].length;
  }
  if (start) item.replaceChildren(blocks, text.slice(start));
}
function actions(text) {
  formatCode(thread.lastElementChild, text);
  const bar = document.createElement("nav");
  function button(label, fn) {
    const b = document.createElement("button");
    b.textContent = label;
    b.onclick = fn;
    bar.append(b);
  }
  button("Copier", () => copyText(text));
  if (parent !== window) button("Utiliser comme idée", () => {
    parent.postMessage({type:"studio-prompt", text}, location.origin);
  });
  thread.append(bar);
}
window.addEventListener("message", e => {
  if (e.origin === location.origin && e.source === parent && e.data?.type === "studio-busy")
    status("Rendu en cours. Tu peux copier la réponse ou attendre pour l’utiliser.", true);
});
try {
  const saved = JSON.parse(sessionStorage.getItem(historyKey) || "[]");
  if (Array.isArray(saved) && saved.length % 2 === 0 && saved.every((m,i) =>
      m?.role === (i%2 ? "assistant" : "user") && typeof m.content === "string")) messages = saved;
} catch {}
for (const m of messages) {
  add(m.role, m.content);
  if (m.role === "assistant") actions(m.content);
}
thread.scrollTop = thread.scrollHeight;
if (messages.length) status("Conversation restaurée dans cet onglet.");
function lock(on) {
  busy = on;
  input.readOnly = $("clear").disabled = $("release").disabled = $("send").hidden = on;
  $("cancel").hidden = !on;
}
async function post(path, body) {
  const res = await fetch("/chat/" + path, {method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify(body)});
  if (!res.ok) throw new Error("Chat local indisponible · HTTP " + res.status);
  return res;
}
async function release() {
  $("release").disabled = $("cancel").disabled = true;
  try {
    const answer = await (await post("release", {})).json();
    if (!answer.done) throw new Error();
    status("Mémoire libérée. Dolphin se rechargera au prochain message.");
  } catch { status("Libération de la mémoire non confirmée.",true); }
  finally { $("release").disabled = busy; $("cancel").disabled = false; }
}
$("release").onclick = release;
$("cancel").onclick = () => { cancelled = true; status("Arrêt en cours…"); release(); };
$("clear").onclick = () => {
  if (messages.length && !confirm("Effacer la conversation de cet onglet ?")) return;
  messages = [];
  save();
  thread.replaceChildren($("welcome"));
  $("welcome").hidden = false;
  status("Nouvelle conversation.");
  input.focus();
};
input.onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    input.form.requestSubmit();
  }
};
input.form.onsubmit = async e => {
  e.preventDefault();
  if (busy || !input.value.trim()) return;
  lock(true);
  cancelled = false;
  const question = {role:"user", content:input.value};
  const items = [...messages.slice(-30), question];
  const user = add("user", question.content);
  const reply = add("assistant", "");
  input.value = "";
  thread.scrollTop = thread.scrollHeight;
  const start = Date.now();
  let label = "Connexion locale", text = "", carry = "", done;
  const elapsed = () => ((Date.now()-start)/1000).toFixed(1) + " s";
  const update = () => status(label + " · " + elapsed());
  update();
  const timer = setInterval(update, 500);
  try {
    const response = await post("message", {messages:items});
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    while (!done) {
      const chunk = await reader.read();
      if (chunk.done) throw new Error("Réponse locale interrompue.");
      const lines = (carry + chunk.value).split("\n");
      carry = lines.pop();
      for (const line of lines) {
        const part = JSON.parse(line);
        if (part.error) throw new Error(part.error);
        if (part.status) { label = part.status; update(); }
        if (part.text) {
          const follow = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 70;
          text += part.text;
          reply.textContent = text;
          label = "Rédaction";
          if (follow) thread.scrollTop = thread.scrollHeight;
        }
        if (part.done) done = part;
      }
    }
    messages.push(question, {role:"assistant", content:text});
    if (messages.length > 60) {
      messages.splice(0, 2);
      for (let i = 0; i < 3; i++) thread.children[1].remove();
    }
    actions(text);
    if (thread.scrollHeight - thread.scrollTop - thread.clientHeight < 140) thread.scrollTop = thread.scrollHeight;
    status("Réponse locale · " + elapsed() + (done.truncated ? " · Limite atteinte, demande la suite" : "") +
      (done.context < messages.length-1 ? " · Seuls les derniers échanges sont en contexte" : ""));
    save();
  } catch (error) {
    input.value = question.content;
    user.remove();
    reply.remove();
    $("welcome").hidden = messages.length > 0;
    status(cancelled ? "Réponse interrompue." : error.message, !cancelled);
  } finally {
    clearInterval(timer);
    lock(false);
    input.focus();
  }
};
