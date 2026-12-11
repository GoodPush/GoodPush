// Small controls every page reuses: look here before writing one by hand.
import {esc} from "./util.js";

// a row of buttons with one on (a view or range choice; daisyUI's join of btn join-item, the one on btn-active): a
// click marks it, then onPick(button); multi: each button turns on and off by itself (the last one on stays on),
// onPick(button) after each change
export class Segmented {
  constructor(selector, onPick, multi = false) {
    this.buttons = [...document.querySelectorAll(`${selector} button`)];
    this.multi = multi;
    this.buttons.forEach((b) => b.addEventListener("click", () => { if (this.multi ? this.toggle(b) : this.mark(b)) onPick(b); }));
  }

  mark(b) { this.buttons.forEach((x) => x.classList.toggle("btn-active", x === b)); return true; }

  toggle(b) {                    // false: it was the last one on
    if (b.classList.contains("btn-active") && this.buttons.filter((x) => x.classList.contains("btn-active")).length === 1) return false;
    b.classList.toggle("btn-active");
    return true;
  }
}

// a setting remembered in this browser (localStorage), still working where storage is off; booleans are kept as
// "1" / "0", null removes it
export class Pref {
  constructor(key, fallback) {
    this.key = key;
    let v = null;
    try { v = localStorage.getItem(key); } catch (e) { /* storage off */ }
    this.value = v === null ? fallback : typeof fallback === "boolean" ? v !== "0" : v;
  }

  set(v) {
    this.value = v;
    try {
      if (v === null) localStorage.removeItem(this.key);
      else localStorage.setItem(this.key, typeof v === "boolean" ? (v ? "1" : "0") : v);
    } catch (e) { /* storage off */ }
  }
}

// server data fetched on first use, once (asked again while it's on its way: that one answers); ready() runs when
// it's back, e.g. a redraw of the page showing it. forget() = fetch it again next time (a job changed it)
export class Lazy {
  constructor(url, ready) {
    this.url = url;              // or a function: the address can depend on a choice (the model rung)
    this.ready = ready;
    this.data = null;
    this.loading = false;
  }

  load() {
    if (this.loading || this.data) return;
    this.loading = true;
    fetch(typeof this.url === "function" ? this.url() : this.url).then((r) => r.json())
      .then((j) => { this.data = j; this.loading = false; this.ready(); })
      .catch(() => { this.loading = false; });
  }

  forget() { this.data = null; }
}

// daisyUI's dropdown opened and closed by code (a click on its button, Esc, a click outside): dropdown-open or
// dropdown-close on its box, never neither (with neither, focus alone opens it, and a second click on the button
// leaves it open), and aria-expanded on the button. box, button: selectors, looked up when used
export class Dropdown {
  constructor(box, button = "") {
    this.boxSel = box;
    this.buttonSel = button;
  }

  get open() { return !!document.querySelector(this.boxSel)?.classList.contains("dropdown-open"); }

  set(on) {
    const box = document.querySelector(this.boxSel);
    box.classList.toggle("dropdown-open", on);
    box.classList.toggle("dropdown-close", !on);
    if (this.buttonSel) document.querySelector(this.buttonSel)?.setAttribute("aria-expanded", String(on));
  }
}

// The app's own questions, in place of the browser's confirm() / prompt(): a title, the question in plain words
// and buttons that say what they do. Each one is a <dialog> shown modal (the page behind it can't be clicked, Tab
// stays inside), removed once answered; Esc, Cancel or a click outside it is "no". Keys pressed in it stay in it,
// so a modal behind it (the builder) or a page's shortcuts (the calendar's) don't see them.
// A dialog's look (daisyUI's modal; whole class names here, so the build finds them): MODAL on the overlay (a <div>
// shown with modal-open, above the page's menus), MODAL_BOX on the box with its width (max-w-140, or max-w-250 for
// a wide one), MODAL_X its close button (data-close)
export const MODAL = "modal modal-open z-40";
export const MODAL_BOX = "modal-box relative max-h-[calc(100vh-32px)] border border-line p-4.5 pb-4 shadow-modal";
export const MODAL_X = '<button class="btn btn-sm btn-circle absolute top-2.5 right-2.5 border-0 bg-surface2 text-xl font-normal text-ink2" data-close aria-label="Close">×</button>';

export class Ask {
  n = 0;

  // yes or no: true for yes. danger: yes is red and the focus starts on no (deleting, replacing, stopping)
  async confirm({title = "", text = "", yes = "OK", no = "Cancel", danger = false}) {
    return await this.open({title, text, yes, no, danger}) !== null;
  }

  // a line of text: what was typed, or null for no. input: the field's attributes, e.g. {type: "number", min: 1}
  prompt({title = "", text = "", label = "", value = "", yes = "OK", no = "Cancel", input = {}}) {
    return this.open({title, text, yes, no, field: {label, value, input}});
  }

  // yes or no with a box to tick (check: its label, off to start with): null for no, else whether it was ticked
  confirmCheck({title = "", text = "", check = "", yes = "OK", no = "Cancel", danger = false}) {
    return this.open({title, text, yes, no, danger, check});
  }

  open({title, text, yes, no, danger = false, field = null, check = ""}) {
    const id = `ask${++this.n}`, d = document.createElement("dialog");
    const attrs = Object.entries(field?.input || {}).map(([k, v]) => ` ${k}="${esc(v)}"`).join("");
    d.className = "modal";
    d.setAttribute("aria-labelledby", title ? `${id}t` : `${id}b`);
    if (title && text) d.setAttribute("aria-describedby", `${id}b`);
    d.innerHTML = `<form method="dialog" class="${MODAL_BOX} max-w-110">
      ${title ? `<h3 class="mt-0 mb-1.5 text-lg" id="${id}t">${esc(title)}</h3>` : ""}
      ${text ? `<div class="text-md text-ink2 wrap-anywhere [&_p]:mt-0 [&_p]:mb-2" id="${id}b">${this.paragraphs(text)}</div>` : ""}
      ${field ? `<label class="f mt-1.5">${esc(field.label)}<input class="input" name="answer" value="${esc(field.value)}"${attrs}></label>` : ""}
      ${check ? `<label class="mt-2 flex items-start gap-2 text-md"><input type="checkbox" class="checkbox mt-0.5" name="check">${esc(check)}</label>` : ""}
      <div class="modal-action mt-4 flex-wrap"><button type="button" class="btn" data-no>${esc(no)}</button>
        <button class="btn ${danger ? "btn-error btn-outline" : "btn-primary"}" data-yes>${esc(yes)}</button></div></form>`;
    const input = d.querySelector("input");
    return new Promise((resolve) => {
      let answer = null, down = null;
      d.querySelector("form").addEventListener("submit", (e) => { e.preventDefault(); answer = field ? input.value : check ? input.checked : true; d.close(); });
      d.querySelector("[data-no]").addEventListener("click", () => d.close());
      d.addEventListener("pointerdown", (e) => { down = e.target; });
      d.addEventListener("click", (e) => { if (e.target === d && down === d) d.close(); });   // on the backdrop
      d.addEventListener("keydown", (e) => e.stopPropagation());
      d.addEventListener("close", () => { d.remove(); resolve(answer); });
      document.body.appendChild(d);
      d.showModal();
      ((field && input) || d.querySelector(danger ? "[data-no]" : "[data-yes]")).focus();
      input?.select();
    });
  }

  // plain text as paragraphs: a blank line starts a new one, a single line break stays a line break
  paragraphs(text) {
    return String(text).split(/\n\s*\n/).map((p) => `<p>${esc(p.trim()).replace(/\n/g, "<br>")}</p>`).join("");
  }
}
export const ask = new Ask();
