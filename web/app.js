"use strict";

// The only place in the app that talks to the server: GET /api/index once on
// load, POST /api/ask per question. If streaming or conversation history (A3)
// ever arrives, it changes here and in server.py, and nowhere else.

const form = document.getElementById("ask");
const input = document.getElementById("question");
const send = document.getElementById("send");
const messages = document.getElementById("messages");
const template = document.getElementById("bubble");
const hero = document.getElementById("hero");
const status = document.getElementById("status");
const topk = document.getElementById("topk");
const retrievalOnly = document.getElementById("retrieval-only");

/* ---------------------------------------------------------------- sidebar */

/** Fill the header pill and the two sidebar lists from the live index. */
async function loadIndex() {
  try {
    const response = await fetch("/api/index");
    if (!response.ok) throw new Error(response.status);
    const data = await response.json();

    status.dataset.state = "ready";
    status.textContent = `indeks spreman · ${data.chunks} chunkova`;

    const files = document.getElementById("files");
    for (const file of data.files) {
      const item = document.createElement("li");
      const name = document.createElement("div");
      name.className = "file-name";
      name.textContent = file.file;
      const meta = document.createElement("div");
      meta.className = "file-meta";
      meta.textContent = `${file.pages} strana · ${file.chunks} chunkova`;
      item.append(name, meta);
      files.append(item);
    }

    const pipeline = document.getElementById("pipeline");
    for (const line of data.pipeline) {
      const row = document.createElement("div");
      row.className = "pipe";
      row.textContent = line;
      pipeline.append(row);
    }
  } catch {
    // The design shows "indeks spreman - 412 chunkova" as static text. Static
    // text cannot be wrong out loud; this can, and should.
    status.dataset.state = "error";
    status.textContent = "indeks nedostupan";
  }
}

/* --------------------------------------------------------------- messages */

/** Clone the <template> into one message. `kind` picks the modifier class. */
function addBubble(kind, text) {
  hero.hidden = true;            // state 1 leaves on the first question
  messages.hidden = false;

  const node = template.content.firstElementChild.cloneNode(true);
  node.classList.add("msg--" + kind);
  // textContent, never innerHTML: this string comes from the model. innerHTML
  // would run any markup inside it as markup.
  node.querySelector(".msg-text").textContent = text;
  messages.append(node);
  // Without this the answer lands below the fold and it reads as "nothing
  // happened" - measured on the second question, with the first one expanded.
  messages.scrollTop = messages.scrollHeight;
  return node;
}

/** "Izvor: X.pdf, str. 3" lines under an answer. Empty on a refusal. */
function addSources(node, sources) {
  const box = node.querySelector(".msg-sources");
  for (const source of sources) {
    const line = document.createElement("div");
    line.textContent = source;
    box.append(line);
  }
}

/** The collapsed list of excerpts the model actually received (A1). */
function addExcerpts(node, excerpts, label) {
  const details = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = `${label} (${excerpts.length})`;
  details.append(summary);

  const list = document.createElement("ul");
  for (const excerpt of excerpts) {
    const item = document.createElement("li");
    // score === null means retriever.expand() pulled this one in as a neighbour,
    // so it was never ranked against the question. Saying so beats a blank.
    const score = excerpt.score === null
      ? "sused"
      : `${Math.round(excerpt.score * 100)}%`;
    item.textContent = `[${excerpt.n}] ${excerpt.file}, str. ${excerpt.page} - ${score}`;

    const quote = document.createElement("span");
    quote.className = "quote";
    quote.textContent = excerpt.text;
    item.append(quote);
    list.append(item);
  }
  details.append(list);
  node.querySelector(".msg-excerpts").append(details);
}

/* ---------------------------------------------------------------- controls */

// aria-pressed is the single source of truth for the active pill: the CSS
// selector reads it, and so does this function. No parallel `let currentK`.
function selectedK() {
  return Number(topk.querySelector('[aria-pressed="true"]').dataset.k);
}

topk.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-k]");
  if (!button) return;
  for (const other of topk.querySelectorAll("button")) {
    other.setAttribute("aria-pressed", String(other === button));
  }
});

document.getElementById("chips").addEventListener("click", (event) => {
  const chip = event.target.closest(".chip");
  if (!chip) return;
  input.value = chip.textContent.trim();
  form.requestSubmit();          // exactly what pressing Enter does
});

document.getElementById("reset").addEventListener("click", () => {
  messages.replaceChildren();
  messages.hidden = true;
  hero.hidden = false;
  input.value = "";
  input.focus();
});

/** Lock the form while one question is in flight. */
function setBusy(busy) {
  input.disabled = busy;
  send.disabled = busy;
  if (!busy) input.focus();     // so the next question needs no click
}

/* ------------------------------------------------------------------- ask */

form.addEventListener("submit", async (event) => {
  // Without this the <form> does what forms have done since 1995: submits and
  // RELOADS the page. The whole conversation disappears and the console is
  // empty, so it reads as "the button does nothing".
  event.preventDefault();

  const question = input.value.trim();
  if (!question) return;
  input.value = "";

  const onlyRetrieval = retrievalOnly.checked;
  addBubble("user", question);
  const pending = addBubble("pending", onlyRetrieval ? "Pretrazujem..." : "Trazim odgovor...");
  // Three fast Enters would otherwise be three requests, and the free tier is
  // 5-15 per minute - a 429 in the middle of a demo.
  setBusy(true);

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, k: selectedK(), retrieval_only: onlyRetrieval }),
    });

    if (!response.ok) {
      // 422 or 500 - our bug, not a handled failure. Without this the code
      // below would put the word "undefined" on screen as the answer.
      addBubble("error", `Server je vratio gresku (HTTP ${response.status}).`);
      return;
    }

    const data = await response.json();

    if (data.error) {              // 429, bad key, no internet - already Serbian
      addBubble("error", data.error);
      return;
    }

    if (data.retrieval_only) {
      // No answer bubble at all: this mode exists to show what the SEARCH
      // returned. Inventing a bubble around it would blur that.
      const node = addBubble("info", `Pretraga bez LLM-a · ${data.elapsed_s} s`);
      addExcerpts(node, data.excerpts, "Rangirani chunkovi");
      return;
    }

    // `refused` is computed on the server, from the same NO_ANSWER constant the
    // system prompt uses. Comparing the string here would be a third copy of it.
    const node = addBubble(data.refused ? "refused" : "bot", data.answer);
    addSources(node, data.sources);
    addExcerpts(node, data.excerpts, "Odlomci poslati modelu");
  } catch (networkError) {
    // fetch throws only when the request never completed - server down, cable
    // out. Without this the pending bubble spins forever and the form stays locked.
    addBubble("error", "Server nije dostupan. Proveri da li je pokrenut.");
  } finally {
    // finally, not the happy path: every `return` above passes through here, so
    // the form can never stay locked.
    pending.remove();
    setBusy(false);
  }
});

loadIndex();
