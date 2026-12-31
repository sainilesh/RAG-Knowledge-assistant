"use strict";
const $ = (id) => document.getElementById(id);
const examples = [
  "What are the five pillars of the AWS Well-Architected Framework?",
  "How can a data producer stop sharing a piece of data?",
  "Which statuses and priorities can a task have?",
];
let history = [], busy = false, ready = false, chatNumber = 0;

const make = (tag, className, text) => {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
};

// --- Markdown: builds elements directly, so answers can never inject HTML ---

function inline(parent, text) {
  for (const part of text.split(/(`[^`]+`|\*\*.+?\*\*|(?<![\w*])\*[^*\s][^*]*\*(?!\w))/)) {
    if (/^`[^`]+`$/.test(part)) parent.append(make("code", "", part.slice(1, -1)));
    else if (/^\*\*.+\*\*$/.test(part)) inline(parent.appendChild(make("strong")), part.slice(2, -2));
    else if (/^\*[^*]+\*$/.test(part)) inline(parent.appendChild(make("em")), part.slice(1, -1));
    else parent.append(part);
  }
}

function markdown(text) {
  const root = document.createDocumentFragment();
  let lists = [], paragraph = null, code = null;
  for (const line of text.replace(/\r/g, "").split("\n")) {
    if (/^\s*```/.test(line)) {
      if (code) code = null;
      else {
        const pre = make("pre");
        code = pre.appendChild(make("code"));
        (lists.at(-1)?.item || root).append(pre);
      }
      paragraph = null;
      continue;
    }
    if (code) { code.append(line + "\n"); continue; }
    if (!line.trim()) { paragraph = null; continue; }
    const item = line.match(/^(\s*)([-*•]|\d+[.)])\s+(.*)$/);
    const heading = line.match(/^\s*(#{1,6})\s+(.*)$/);
    if (item) {
      const depth = item[1].replace(/\t/g, "    ").length;
      const tag = /\d/.test(item[2]) ? "ol" : "ul";
      while (lists.length && lists.at(-1).depth > depth) lists.pop();
      if (!lists.length || lists.at(-1).depth < depth || lists.at(-1).tag !== tag) {
        if (lists.at(-1)?.depth === depth) lists.pop();
        const list = make(tag);
        if (tag === "ol") list.start = parseInt(item[2], 10);
        (lists.at(-1)?.item || root).append(list);
        lists.push({ depth, tag, list });
      }
      const li = make("li");
      inline(li, item[3]);
      lists.at(-1).list.append(li);
      lists.at(-1).item = li;
      paragraph = null;
    } else if (heading) {
      lists = []; paragraph = null;
      const element = make(heading[1].length < 4 ? "h3" : "h4");
      inline(element, heading[2]);
      root.append(element);
    } else if (lists.length && /^\s+/.test(line)) {
      const more = make("div");
      inline(more, line.trim());
      lists.at(-1).item.append(more);
    } else {
      lists = [];
      if (paragraph) paragraph.append(document.createElement("br"));
      else root.append(paragraph = make("p"));
      inline(paragraph, line);
    }
  }
  return root;
}

// --- sources ---

function closePassage() {
  $("passage").hidden = true;
  document.querySelector(".sources [aria-pressed=true]")?.setAttribute("aria-pressed", "false");
}

function openPassage(source, button) {
  closePassage();
  button.setAttribute("aria-pressed", "true");
  $("passage-title").textContent = source.title;
  $("passage-place").textContent = source.kind === "diagram" ? `${source.place}, description of the page image` : source.place;
  $("passage-text").textContent = source.text;
  $("passage-text").className = source.kind === "code" ? "" : "prose";
  $("passage-text").scrollTop = 0;
  $("passage").hidden = false;
}

function sourceList(sources) {
  const details = make("details", "sources");
  details.append(make("summary", "", `${sources.length} ${sources.length === 1 ? "passage" : "passages"} given to the model`));
  const list = details.appendChild(make("ol"));
  for (const source of sources) {
    const button = make("button");
    button.type = "button";
    button.setAttribute("aria-pressed", "false");
    button.append(make("span", "", source.title), make("span", "", source.place));
    button.onclick = () => openPassage(source, button);
    list.appendChild(make("li")).append(button);
  }
  return details;
}

// --- chat ---

function refresh() {
  $("send").disabled = busy || !ready || !$("question").value.trim();
  $("question").style.height = "auto";
  $("question").style.height = `${$("question").scrollHeight}px`;
}

async function ask(text) {
  if (busy || !ready || !text.trim()) return;
  const thisChat = chatNumber;
  busy = true;
  $("welcome").hidden = true;
  $("question").value = "";
  refresh();
  const question = $("chat").appendChild(make("div", "question", text.trim()));
  const answer = $("chat").appendChild(make("div", "answer waiting", "Searching the documents…"));
  question.scrollIntoView({ block: "start" });
  try {
    const response = await fetch("api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: text.trim(), history: history.slice(-10) }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The question could not be answered. Please try again.");
    if (thisChat !== chatNumber) return;
    answer.className = "answer";
    answer.replaceChildren(markdown(data.answer));
    if (data.sources.length) answer.append(sourceList(data.sources));
    if (!data.blocked) {
      history.push({ role: "user", text: text.trim() }, { role: "assistant", text: data.answer.slice(0, 8000) });
    }
  } catch (error) {
    if (thisChat !== chatNumber) return;
    answer.className = "answer failed";
    answer.textContent = error instanceof TypeError ? "The server can't be reached. Check your connection and try again." : error.message;
    $("question").value = text;
  } finally {
    busy = false;
    refresh();
  }
}

$("form").onsubmit = (event) => { event.preventDefault(); ask($("question").value); };
$("question").oninput = refresh;
$("question").onkeydown = (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); ask($("question").value); }
};
$("close").onclick = closePassage;
document.addEventListener("keydown", (event) => { if (event.key === "Escape") closePassage(); });
$("new").onclick = () => {
  chatNumber += 1;
  history = [];
  $("chat").replaceChildren();
  $("welcome").hidden = false;
  closePassage();
  $("question").focus();
};
for (const text of examples) {
  const button = make("button", "", text);
  button.type = "button";
  button.onclick = () => (ready ? ask(text) : ($("question").value = text, refresh()));
  $("examples").append(button);
}

async function checkStatus() {
  try {
    const data = await (await fetch("api/status")).json();
    if (data.state === "ready") {
      ready = true;
      $("status").textContent = "";
      $("documents").replaceChildren(...data.documents.map((entry) => {
        const li = make("li", "", entry.title);
        li.append(make("small", "", entry.detail));
        return li;
      }));
      return refresh();
    }
    $("status").textContent = data.state === "failed"
      ? "The assistant could not start. The server log has the details."
      : "Starting up. The first start can take a minute.";
    if (data.state === "failed") return;
  } catch { $("status").textContent = "Connecting…"; }
  setTimeout(checkStatus, 2000);
}
checkStatus();
refresh();
