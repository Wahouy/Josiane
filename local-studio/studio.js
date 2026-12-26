"use strict";
const $ = id => document.getElementById(id);
let state = {}, working = false, stopping = false, mode = "video", previous, current, picked;
let first = true, requestId = 0;
const destinations = {public_sfw:"Réseaux", exclusive_nsfw:"Exclusif"};
let queued = null, stockKey = "";
const labels = {
  indexing:"Enregistrement du média et de sa fiche", receipt:"Confirmation du transfert et purge", idle:"Tâche terminée", failed:"Échec de la tâche",
  starting:"Lancement du moteur", comfy:"Calcul ComfyUI", inspection:"Examen visuel Qwen",
  dedup:"Comparaison des scénarios sur le PC", reconnect:"Reconnexion au suivi Runpod", recovered:"LoRA partiel récupéré",
  catalog:"Vérification des GPU Serverless", known_pools:"Catalogue restreint · groupes Runpod H100 et A100 de 80 Go",
  templates:"Recherche du modèle Serverless", hub_search:"Recherche de l’image dans le Hub Runpod",
  balance:"Lecture du solde initial", search:"Recherche du studio", github:"Vérification du dépôt GitHub public",
  hub:"Image du Hub disponible", template:"Modèle Serverless du studio", bootstrap:"Installation depuis GitHub au démarrage du GPU · temps facturable",
  build:"Build Docker Runpod", install:"Installation du worker depuis GitHub", create:"Création de l’endpoint",
  reuse:"Réutilisation de l’endpoint", endpoint:"Endpoint configuré", wake:"Réveil du GPU",
  resuming:"Réactivation de la file Runpod en cours",
  verification:"Vérification du cache", download:"Téléchargement des modèles", cached:"Modèles en cache",
  gpu:"Chargement de Qwen en VRAM", ready:"GPU prêt", writing:"Écriture du scénario",
  direction:"Direction de la scène", storyboard:"Découpage des plans", keyframe:"Image clé FLUX.1 Schnell",
  animation:"Animation Wan", quality:"Contrôle visuel", selected:"Prise retenue", speech:"Synthèse vocale",
  voice_design:"Création de la voix", transcription:"Transcription", dataset:"Création des portraits",
  training:"Entraînement du LoRA", validate_lora:"Vérification du LoRA", lipsync:"Synchronisation labiale", foley:"Bruitages", music:"Musique",
  mix:"Mixage", encoding:"Encodage", receive:"Réception", upload:"Envoi", export:"Préparation des fichiers",
  rollback:"Échec ou annulation du démarrage · fermeture", purge:"Nettoyage distant", purge_pending:"Purge à confirmer",
  shutdown:"Mise à zéro des workers", drain:"Workers encore présents", unconfirmed:"Arrêt à confirmer",
  billing:"Rapprochement des montants", reconcile:"Dernier bilan actualisé", stopped:"Aucun worker actif · arrêt confirmé"
};
function node(tag, value) {
  const n = document.createElement(tag);
  if (value !== undefined) n.textContent = value;
  return n;
}
function notice(text = "", error = false) {
  $("notice").hidden = !text;
  $("notice").classList.toggle("error", error);
  $("notice").textContent = text;
}
function clock(seconds) {
  const n = Math.max(0, Math.floor(seconds));
  return [Math.floor(n/3600), Math.floor(n/60)%60, n%60].map(v=>String(v).padStart(2,"0")).join(":");
}
function tick() {
  $("timer").hidden = !state.session;
  if (state.session) $("timer").textContent = clock(Date.now()/1000 - state.session.start);
}
let measuring = false;
async function monitor() {
  if (measuring) return;
  if (!state.session && !working && !stopping) { $("meter").hidden = true; return; }
  measuring = true;
  try {
    const response = await fetch("/monitor");
    if (!response.ok) throw new Error();
    const m = await response.json();
    $("meter").hidden = !m.active;
    if (!m.active) return;
    const p = m.progress || {};
    const age = Math.max(0, Math.floor(m.now - (m.advanced || m.start)));
    const signal = Math.floor(m.now - m.signal);
    const quiet = age >= 90 && (state.busy || working || stopping);
    $("phase").textContent = (p.passIndex ? "Wan · passe " + p.passIndex + "/" + p.passCount :
      p.phase || p.node || labels[m.stage] || (m.stage === "IN_QUEUE" ? "File GPU" : "Connexion")) +
      " · " + clock(m.now - (m.since || m.start));
    $("activity").textContent = age + " s";
    $("load").textContent = m.now - m.sampled < 25 ? m.gpu + " % · " + (m.vram/1024).toFixed(1) + " Gio" : "Non mesuré";
    $("cost").textContent = money(m.spent) + " provisoire";
    $("balance").textContent = money(m.balance) + " · il y a " + Math.floor(m.now-m.measured) + " s";
    $("meter").classList.toggle("alert",Boolean(quiet || m.disk_error));
    $("health").textContent = [
      m.disk_error ? "Journal local inaccessible." : "",
      quiet ? "Aucune avancée mesurable depuis " + age + " s. Vérifiez le GPU et le journal." : "",
      Number.isFinite(signal) ? "Dernier signal du worker il y a " + Math.max(0, signal) + " s." : "",
      "Le solde peut être retardé et inclure d’autres tâches."
    ].filter(Boolean).join(" ");
  } catch {
    $("meter").hidden = false;
    $("meter").classList.add("alert");
    for (const id of ["phase","activity","load","cost","balance"]) $(id).textContent = "—";
    $("health").textContent = "Suivi local indisponible. Vérifiez la console Runpod.";
  } finally { measuring = false; }
}
function log(text, date = new Date()) {
  const box = $("logs");
  if (box.lastChild?.lastChild?.textContent === text) return;
  const li = node("li");
  li.append(node("time", date.toLocaleTimeString("fr-FR")), node("span", text));
  box.append(li);
  if (box.childElementCount > 150) box.firstChild.remove();
  box.scrollTop = box.scrollHeight;
}
function progress(event, time) {
  const p = event.progress || {};
  const bits = [labels[p.stage] || (event.status === "IN_QUEUE" ? "En attente du GPU" : "Traitement sur Runpod")];
  if (p.label || p.file) bits.push(p.label || p.file);
  if (p.stage === "resuming") bits.push(p.elapsed + " s écoulées · délai maximal " + p.limit + " s");
  if (p.stage === "download") bits.push((p.bytes / 1e9).toFixed(2) + " / " + (p.total / 1e9).toFixed(2) + " Go");
  if (p.index) bits.push(p.index + "/" + p.total);
  if (p.passIndex) bits.push("Wan · passe " + p.passIndex + "/" + p.passCount);
  else if (p.node) bits.push(p.node);
  if (p.samples) bits.push("étape " + p.sample + "/" + p.samples);
  if (p.steps && Number.isInteger(p.step)) bits.push(p.step + "/" + p.steps + " étapes");
  if (p.stage === "training") {
    if (p.saved) bits.push("sauvegarde " + p.saved);
    if (Number.isFinite(p.gpu)) bits.push("GPU " + p.gpu + " % · " + p.vram + " Mio");
    if (p.elapsed) bits.push(clock(p.elapsed));
    if (p.idle >= 15) bits.push("aucune avancée depuis " + p.idle + " s");
    if (p.idle >= 90) bits.push("Blocage possible · arrêt de l’entraînement à 300 s sans progrès", p.trace || "");
  }
  if (p.stage === "cached" && p.files) bits.push(p.reused + "/" + p.files + " fichiers réutilisés");
  if (p.shot) bits.push("plan " + p.shot);
  if (p.attempt) bits.push("essai " + p.attempt + "/3");
  if (p.audioTotal && p.audioPercent < 100) bits.push("modèles audio " + p.audioPercent + " % en parallèle");
  if (Number.isFinite(p.score)) bits.push(p.score + "/100");
  if (Number.isFinite(p.percent)) {
    $("bar").value = p.percent;
    bits.push(p.percent + " %");
  } else $("bar").removeAttribute("value");
  $("step").textContent = bits.join(" · ");
  log($("step").textContent, time);
}
function controls() {
  const busy = working || stopping || state.busy || state.stopping;
  const locked = busy || state.recovery || state.connected && !state.ready;
  const pending = state.connected && !state.ready;
  $("start").hidden = state.connected;
  $("start").disabled = !!busy;
  $("start").textContent = state.recovery ? "Reprendre l’arrêt de la session" : "Démarrer & Préparer le Studio";
  $("state").textContent = stopping || state.stopping ? "Arrêt en cours" :
    state.recovery ? "Arrêt à vérifier" : pending ? (busy ? "Préparation" : "Arrêt non confirmé") :
    state.ready ? (state.warm ? "Studio prêt · GPU chaud" : "Connecté · GPU à vérifier") :
    state.last ? "Déconnecté · 0 worker confirmé" : "Déconnecté";
  $("state").className = pending || stopping || state.recovery ? "pending" : state.ready && state.warm ? "live" : "";
  $("stop").disabled = stopping || state.stopping || !(state.connected || state.recovery || working === "start");
  $("recap").hidden = !state.last || !!busy;
  for (const id of ["improve","full","generate","new"]) $(id).disabled = !!locked;
  $("branch").disabled = !!busy;
  $("generate").textContent = state.ready ? "Générer ↗" : "Préparer ↗";
  for (const button of $("stocks").querySelectorAll("button")) button.disabled = !!busy;
  for (const id of ["rename","delete","ratio","undo","reuse","scripts"]) $(id).disabled = !!busy;
  for (const el of document.querySelectorAll("#media button,#cast button")) el.disabled = !!busy;
  $("prompt").readOnly = !!busy;
  $("duration").disabled = $("audio").disabled = busy || mode === "photo";
  $("progress").hidden = !busy;
  tick();
}
function profiles() {
  const list = $("cast");
  list.replaceChildren();
  const active = state.characters.find(c => c.id === state.selected);
  for (const person of [{id:null,name:"Sans personnage"}, ...state.characters]) {
    const btn = node("button");
    btn.setAttribute("aria-pressed", String(person.id === (active?.id || null)));
    if (person.id) {
      const photo = node("img");
      photo.alt = "";
      photo.src = "/media/characters/" + person.id + "/reference.png";
      btn.append(photo);
    }
    const partial = person.training;
    btn.append(node("span", person.name + (partial ? " · LoRA partiel " + partial.step + "/" + partial.steps : "")));
    btn.onclick = () => {
      if (person.id !== (active?.id || null)) submit({action:"select",character_id:person.id});
    };
    list.append(btn);
  }
  $("person").hidden = !active;
  const url = active ? "/media/characters/" + active.id + "/voice.wav" : null;
  if ($("voice").getAttribute("src") !== url) {
    $("voice").pause();
    if (url) $("voice").src = url;
    else $("voice").removeAttribute("src");
  }
}
function preview(item) {
  current = item;
  const video = item.action === "video";
  $("movie").pause();
  $("movie").hidden = !video;
  $("image").hidden = video;
  $(video ? "movie" : "image").src = item.url;
  $("empty").hidden = true;
  $("details").hidden = false;
  $("caption").textContent = (item.branch ? destinations[item.branch] + (item.approved ? "" : " · À vérifier") + " · " : "") + item.prompt;
  $("download").href = item.url;
  $("format").textContent = [item.options?.ratio, video ? "MP4" : "PNG"].filter(Boolean).join(" · ");
  for (const b of $("gallery").children) b.setAttribute("aria-pressed", String(b.dataset.id === item.id));
}
function gallery() {
  const list = $("gallery");
  $("count").textContent = state.history.length + " rendu" + (state.history.length > 1 ? "s" : "");
  list.replaceChildren();
  for (const item of state.history) {
    const button = node("button"), video = item.action === "video";
    button.title = new Date(item.time*1000).toLocaleString("fr-FR") + " · " + item.prompt.slice(0,100);
    button.dataset.id = item.id;
    const thumb = node(video ? "video" : "img");
    if (video) { thumb.muted = true; thumb.preload = "metadata"; thumb.playsInline = true; }
    else { thumb.alt = ""; thumb.loading = "lazy"; }
    thumb.src = item.url + (video ? "#t=0.1" : "");
    button.append(thumb, node("span",video ? "▶ MP4" : "PNG"));
    button.onclick = () => preview(item);
    list.append(button);
  }
  if (state.history.length) {
    const next = state.history.find(x => x.id === (picked || current?.id)) || state.history[0];
    if (current?.id !== next.id) preview(next);
    else list.querySelector('[data-id="' + next.id + '"]')?.setAttribute("aria-pressed","true");
    picked = null;
  } else list.append(node("p","Aucun rendu enregistré pour le moment."));
}
const money = (v, unit="USD") => v == null ? "En attente" :
    v.toLocaleString("fr-FR",{style:"currency",currency:unit,maximumFractionDigits:5});
function summary(result) {
  const rows = [
    ["Début",new Date(result.start*1000).toLocaleString("fr-FR")],
    ["Durée de session",clock(result.elapsed)],["Photos / Vidéos",result.photo + " / " + result.video],
    ["Exécution des tâches", (result.jobMs/1000).toFixed(2) + " s"],
    ["Temps facturé publié",result.billedSeconds == null ? "En attente" : result.billedSeconds.toFixed(2) + " s"],
    ["Solde initial",money(result.balance)],["Solde final",money(result.finalBalance)],
    ["Variation du compte",money(result.delta)],["Montant publié pour l’endpoint",money(result.billedUSD)],
    ["Total provisoire",money(result.usd)],["Estimation en euros",money(result.eur,"EUR")]
  ];
  $("metrics").replaceChildren();
  for (const [k,v] of rows) $("metrics").append(node("dt",k),node("dd",v));
  const sources = {endpoint:"Différence des relevés horaires de l’endpoint.",account:"Estimation par variation du compte, autres dépenses incluses.",
    catalog:"Estimation GPU au tarif catalogue maximal sur la durée de session, hors disque.",pending:"Runpod n’a pas encore fourni de montant exploitable."};
  $("billing").textContent = "Arrêt vérifié · 0 worker. " + sources[result.method] +
    " Les relevés Runpod peuvent arriver en décalé." + (result.rate ? " Conversion au taux de référence BCE." : "") +
    (result.checked ? "\nRelevé relu avant la session suivante." : "") +
    (result.delta != null && result.billedUSD != null && Math.abs(result.delta-result.billedUSD) > .005 ?
      "\nÉcart avec le solde du compte. Vérifiez les autres dépenses et les délais de publication." : "") +
    (result.purge === "unconfirmed" ? "\nLa purge applicative n’a pas été confirmée." : "");
  $("summary").showModal();
}
function login(task = null) {
  queued = task;
  $("repo").value = state.repo || "";
  $("key").value = "";
  $("welcome").textContent = state.recovery ? "Vérifier l’arrêt" : "Ouvrir le studio";
  $("launch").textContent = state.recovery ? "Arrêter la session précédente" : "Démarrer & Préparer le Studio";
  $("explain").textContent = state.recovery ? "Une session a été interrompue. Reconnectez le même compte pour vérifier et arrêter son endpoint." :
    "Un seul GPU Runpod à la demande. Les personnages et les rendus restent enregistrés sur cet ordinateur.";
  if (task) {
    const taskLabel = {create_character:"créer le personnage",photo:"générer la photo",video:"générer la vidéo",generate_prompt:"écrire le scénario"};
    $("explain").textContent = "Le GPU démarrera pour " + taskLabel[task.action] + ". La tâche sera lancée automatiquement après préparation.";
  }
  $("connect").showModal();
}
function stocks() {
  const list = $("stocks");
  const next = JSON.stringify([state.selected, state.stocks]);
  if (next === stockKey) return;
  stockKey = next;
  list.replaceChildren();
  if (!state.stocks) {
    list.append(node("p","Registre indisponible. Vérifiez la bibliothèque locale."));
    return;
  }
  const empty = [];
  for (const [key,label] of Object.entries(destinations)) {
    const count = state.stocks[key];
    const row = node("div");
    row.className = "row";
    row.append(node("span",label + " · " + count));
    if (!count) {
      empty.push(label);
      const b = node("button","Relancer la production (Branche vide)");
      b.onclick = async () => {
        try {
          const result = await post({action:"stock_idea",branch:key,resource:mode});
          $("branch").value = key;
          setText(result.prompt);
          $("prompt").focus();
          notice("Idée préparée sur ce PC · " + label + ". Relisez-la avant de générer.");
        } catch (e) { notice(e.message,true); }
      };
      row.append(b);
    }
    list.append(row);
  }
  const alertKey = "stock-" + (state.selected || "studio");
  if (empty.length && "Notification" in window && Notification.permission === "granted" &&
      localStorage.getItem(alertKey) !== empty.join()) {
    new Notification("Josianne · Branche vide",{body:empty.join(" et "),tag:alertKey});
  }
  localStorage.setItem(alertKey,empty.join());
}
$("alerts").hidden = !("Notification" in window) || Notification.permission !== "default";
$("alerts").onclick = async () => {
  const enabled = await Notification.requestPermission() === "granted";
  $("alerts").hidden = true;
  localStorage.removeItem("stock-" + (state.selected || "studio"));
  stockKey = "";
  stocks();
  notice(enabled ? "Alertes du navigateur activées." : "Les alertes restent visibles dans le studio.");
};
async function refresh() {
  const id = ++requestId;
  const response = await fetch("/state");
  if (!response.ok) throw new Error("Bibliothèque inaccessible");
  const next = await response.json();
  if (id !== requestId) return;
  const changed = key => JSON.stringify(state[key]) !== JSON.stringify(next[key]);
  const castChanged = changed("characters") || changed("selected");
  const galleryChanged = changed("history");
  const scriptsChanged = changed("scripts");
  const logChanged = changed("logs");
  state = next;
  stocks();
  if (castChanged) profiles();
  if (galleryChanged) gallery();
  if (scriptsChanged) {
    const list = $("scripts");
    list.hidden = !state.scripts.length;
    list.replaceChildren(new Option("Reprendre un scénario enregistré", ""));
    for (const script of state.scripts) {
      const sample = script.prompt.replace(/^Plan 1[^\n]*\nAction — /,"").slice(0,55);
      list.add(new Option((script.resource === "photo" ? "Photo" : "Vidéo") + " · " +
        (destinations[script.branch] || "Réseaux") + " · " + sample,script.id));
    }
  }
  if ((first || state.busy) && logChanged && !working && !stopping) {
    $("logs").replaceChildren();
    for (const line of state.logs) progress(line.event, new Date(line.time*1000));
  }
  if (first) {
    first = false;
    if (!state.logs.length) log("Bibliothèque locale ouverte");
    if (state.recovery || (!state.connected && !state.repo)) login();
    if (state.damaged) notice("Fichiers incomplets ignorés · " + state.damaged, true);
  }
  controls();
}
async function post(input) {
  const response = await fetch("/job",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({input})});
  if (!response.ok) throw new Error("Requête locale refusée · HTTP " + response.status);
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "", output;
  for (;;) {
    const {value,done} = await reader.read();
    if (done) break;
    buffer += value;
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines) {
      const event = JSON.parse(line);
      if (event.error) throw new Error(event.error);
      if (event.output) output = event.output;
      else progress(event);
    }
  }
  if (!output) throw new Error("Réponse interrompue. Vérifiez le journal et l’état Runpod.");
  return output;
}
function setText(value) {
  previous = $("prompt").value;
  $("undo").hidden = false;
  $("prompt").value = value;
  $("prompt").scrollTop = 0;
}
async function submit(input) {
  if (!state.ready && ["photo","video","create_character","generate_prompt"].includes(input.action)) {
    if (["photo","video"].includes(input.action)) {
      try { await post({...input,action:"preflight"}); } catch (e) { notice(e.message,true); return; }
    }
    login(input);
    return;
  }
  const stop = input.action === "stop";
  if (stopping || (working && !stop)) return;
  if (stop) stopping = true;
  else working = input.action;
  if (input.action === "start") $("logs").replaceChildren();
  notice();
  $("step").textContent = stop ? "Arrêt demandé" : "Transmission de la demande";
  $("bar").removeAttribute("value");
  controls();
  try {
    const result = await post(input);
    if (result.status === "stopped") summary(result);
    else if (input.action === "generate_prompt") {
      setText(result.prompt);
      notice((input.resource === "photo" ? "Un cadrage photo" : result.shots.length + " plans de 5 s") + " · Relisez ou modifiez avant de générer.");
    } else if (result.path) {
      picked = result.id;
      const warnings = (result.metadata.quality || []).filter(t => !t.accepted).length;
      const training = result.metadata.training;
      const text = (input.action === "create_character" ? "Personnage enregistré" : "Rendu enregistré") +
        " dans studio_data/" + result.path + (warnings ? " · Seuil qualité non atteint pour " + warnings + " prise(s)." : "") +
        (training?.partial ? " · LoRA partiel " + training.step + "/" + training.steps + " · " + training.reason : "") +
        (result.approved === false ? " · Diffusion bloquée, contrôle à vérifier." : "") +
        (result.purged ? "" : " · Purge distante non confirmée.");
      log(text);
      notice(text, Boolean(warnings || training?.partial || result.approved === false || !result.purged));
    }
    return result;
  } catch (error) {
    log(error.message);
    notice(error.message,true);
  } finally {
    if (stop) stopping = false;
    else working = false;
    try { await refresh(); } catch { notice("Serveur local indisponible. Vérifiez l’arrêt dans Runpod.",true); }
    controls();
  }
}
function options() {
  return {prompt:$("prompt").value, duration:Number($("duration").value),ratio:$("ratio").value,
          resource:mode,branch:$("branch").value};
}
function bytes(file, max) {
  if (!file.size || file.size > max * 1048576) throw new Error("Fichier vide ou trop volumineux");
  return new Promise((resolve,reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(new Error("Lecture impossible"));
    reader.readAsDataURL(file);
  });
}
for (const el of document.querySelectorAll("[data-close]")) el.onclick = () => el.closest("dialog").close();
const embeddedChat = fetch("/chat", {method:"HEAD"}).then(r => r.ok).catch(() => false);
$("chatOpen").onclick = async () => {
  if (!await embeddedChat) {
    window.open("http://127.0.0.1:8766/chat", "_blank", "noopener");
    return;
  }
  if (!$("chatFrame").src) $("chatFrame").src = "/chat";
  $("chatDialog").showModal();
};
window.addEventListener("message", event => {
  if (event.origin !== location.origin || event.source !== $("chatFrame").contentWindow ||
      !$("chatDialog").open || event.data?.type !== "studio-prompt" || typeof event.data.text !== "string") return;
  if (working || stopping || state.busy || state.stopping) {
    event.source.postMessage({type:"studio-busy"}, location.origin);
    return;
  }
  setText(event.data.text);
  $("chatDialog").close();
  $("prompt").focus();
});
$("connect").onclose = () => { $("key").value = ""; queued = null; };
$("start").onclick = () => login();
$("login").onsubmit = async e => {
  e.preventDefault();
  const key = $("key").value, task = queued;
  $("connect").close();
  const result = await submit({action:state.recovery ? "stop" : "start", repo:$("repo").value,key});
  if (result?.status === "ready" && state.ready && !stopping && task) await submit(task);
};
$("stop").onclick = () => state.recovery ? login() : submit({action:"stop"});
$("recap").onclick = () => summary(state.last);
$("new").onclick = () => {
  $("profile").reset();
  $("style").required = true;
  $("style").disabled = false;
  $("character").showModal();
};
$("sample").onchange = () => {
  $("style").disabled = !!$("sample").files.length;
  $("style").required = !$("style").disabled;
};
$("profile").onsubmit = async e => {
  e.preventDefault();
  const portrait = $("portrait").files[0], wav = $("sample").files[0], name = $("name").value.trim();
  const style = $("style").value.trim();
  $("character").close();
  try {
    if (!name || (!wav && !style)) throw new Error("Renseignez le nom et la voix.");
    const files = {"reference.png":await bytes(portrait,24)};
    if (wav) files["voice.wav"] = await bytes(wav,12);
    await submit({action:"create_character",name,voice_style:style,files});
  } catch (error) { notice(error.message,true); }
};
$("rename").onclick = () => {
  const name = window.prompt("Nom du personnage",state.characters.find(c=>c.id === state.selected).name);
  if (name?.trim()) submit({action:"rename",character_id:state.selected,name});
};
$("delete").onclick = () => {
  if (confirm("Supprimer définitivement ce personnage, sa voix, son portrait et son LoRA du disque ? Les rendus seront conservés.")) {
    $("voice").pause();
    $("voice").removeAttribute("src");
    $("voice").load();
    submit({action:"delete",character_id:state.selected});
  }
};
$("improve").onclick = () => options().prompt.trim() ? submit({action:"generate_prompt",mode:"improve",...options()}) : notice("Saisissez une idée à améliorer.",true);
$("full").onclick = () => submit({action:"generate_prompt",mode:"full",...options()});
$("undo").onclick = () => { $("prompt").value = previous; $("undo").hidden = true; };
$("scripts").onchange = () => {
  const script = state.scripts.find(s=>s.id === $("scripts").value);
  if (!script) return;
  setText(script.prompt);
  $("branch").value = script.branch || "public_sfw";
  document.querySelector('#media [data-value="' + (script.resource === "photo" ? "photo" : "video") + '"]').click();
  $("duration").value = script.duration;
  $("ratio").value = script.ratio;
  $("scripts").selectedIndex = 0;
  $("prompt").focus();
};
$("reuse").onclick = () => {
  $("branch").value = current.branch || "public_sfw";
  document.querySelector('#media [data-value="' + current.action + '"]').click();
  setText(current.prompt); $("prompt").focus();
};
for (const b of $("media").children) b.onclick = () => {
  mode = b.dataset.value;
  for (const other of $("media").children) other.setAttribute("aria-pressed",String(other === b));
  controls();
};
$("generate").onclick = () => options().prompt.trim() ?
  submit({action:mode,...options(),audio:mode === "photo" ? "mute" : $("audio").value}) : notice("Décrivez votre scène avant de lancer le rendu.",true);
controls();
refresh().catch(e=>notice(e.message,true));
setInterval(tick,1000);
setInterval(monitor,2000);
setInterval(()=>{
  if (!stopping && (!working || working === "start")) refresh().catch(()=>notice("Connexion au serveur local interrompue.",true));
},5000);
