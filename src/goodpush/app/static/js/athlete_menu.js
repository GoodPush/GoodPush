// The menu under the app's name in the top bar (AthleteMenu): who the app shows, switch to another athlete on this
// computer, add one, move one's folder, remove one. The server (AthleteSwitch) changes the folder it serves; the page
// then reloads whole (a move: a job, then the page reloads its data).
import {api, S, toast} from "./api.js";
import {$, esc, LOCAL} from "./util.js";
import {ask, Dropdown} from "./controls.js";

// its look: daisyUI's dropdown (#brand, the menu #athmenu its content) holding a daisyUI menu of the athletes; whole
// class names here, so the build finds them. ROW: an athlete (ITEM, the one shown menu-active) and its folder and
// remove buttons (ICON); NOTE a line of text in the list; ADD the folder and Add-athlete forms under it
const MENU = "menu w-full p-0 text-base";
const HEAD = "menu-title pt-1.5 pb-1 text-sm text-muted";
const ROW = "flex-row flex-nowrap items-center gap-0.5";
const ITEM = "min-h-10 min-w-0 flex-1 content-center";
const ICON = "size-8 flex-none place-content-center p-0 text-lg leading-none text-muted hover:text-ink2";
const NOTE = "px-3 pt-1 pb-2 text-sm text-muted";
const ADD = "mt-1 border-t border-grid px-3 pt-2 pb-1.5";

class AthleteMenu {
  open = false;
  menu = new Dropdown("#brand", "#brandbtn");

  // the button's label: the app's name and whose data it shows (your name; with more than one athlete and no name,
  // the athlete's); the ✎ next to it changes the name
  label() {
    const a = S?.athletes, who = a ? a.name || (a.athletes.length > 1 ? a.current : "") : "";
    $("#brandwho").textContent = who;
    $("#brandwho").hidden = !who;
    $("#brandname").hidden = !a;
    $("#brandname").title = who ? "Change your name" : "Add your name";
  }

  // your name ([athlete] name in goodpush.toml, as Settings > You): saved without re-analysing
  async rename() {
    const name = await ask.prompt({title: "Your name", text: "Shown in the top bar and on your reports.", label: "Name",
      value: S.athletes?.name || "", yes: "Save", input: {maxlength: 40, autocomplete: "off"}});
    if (name === null) return;
    if (!await api.action({action: "settings", section: "athlete", values: {name: name.trim()}}, "Name saved")) return;
    S.athletes.name = name.trim();
    this.label();
  }

  html() {
    const a = S.athletes, list = a.athletes.map((x) => {
      const on = x.name === a.current;
      return `<li class="${ROW}"><button type="button" class="${ITEM}${on ? " menu-active font-semibold" : ""}"
      data-athlete="${esc(x.name)}" ${on || x.missing || !LOCAL ? "disabled" : ""} title="${esc(x.folder)}">
      <span class="w-3.5 text-(--accent)">${on ? "✓" : ""}</span><span>${esc(x.label || x.name)}</span>${x.label ? `<span class="text-sm text-muted">${esc(x.name)}</span>` : ""}
      ${x.missing ? '<span class="text-sm text-muted">folder missing</span>' : x.name === a.default ? '<span class="text-sm text-muted">default</span>' : ""}</button>
      ${LOCAL ? `<button type="button" class="${ICON}" data-folder="${esc(x.name)}" title="${x.missing ? `Where is ${esc(x.name)}'s folder now?` : `Move ${esc(x.name)}'s folder (now ${esc(x.folder)})`}" aria-label="${esc(x.name)}'s folder">📁</button>` : ""}
      ${LOCAL && !on ? `<button type="button" class="${ICON}" data-remove="${esc(x.name)}" title="Remove ${esc(x.name)} from this computer" aria-label="Remove ${esc(x.name)}">×</button>` : ""}</li>`;
    }).join("");
    if (!LOCAL) return `<ul class="${MENU}"><li class="${HEAD}">Athlete</li>${list}<li class="${NOTE}">Switch or add athletes on the computer running goodpush.</li></ul>`;
    return `<ul class="${MENU}"><li class="${HEAD}">Athlete</li>
    ${list || `<li class="${NOTE}">Only this folder so far: ${esc(a.name || "unnamed")}.</li>`}</ul>
    <div class="${ADD}" id="athmove" hidden></div>
    <details class="${ADD}"><summary class="cursor-pointer font-[550] text-(--accent)">+ Add athlete</summary>
      <label class="mt-2 block text-sm">Name <input class="input" type="text" id="athname" placeholder="e.g. alex" autocomplete="off" spellcheck="false"></label>
      <label class="mt-2 block text-sm">Folder <input class="input" type="text" id="athfolder" placeholder="${esc(this.folderFor("name"))}" spellcheck="false"></label>
      <div class="text-sm text-muted">A new folder gets its own settings; the athlete signs in to Garmin etc. under Settings.</div>
      <button type="button" class="btn btn-sm btn-primary mt-2.5" id="athaddbtn">Add and switch</button>
    </details>`;
  }

  // where a new athlete's folder goes when you leave Folder empty (next to the default athlete's)
  folderFor(name) {
    const p = S.athletes.parent;
    return p + (p.includes("\\") ? "\\" : "/") + name;
  }

  toggle(show = !this.open) {
    if (!S?.athletes) return;
    this.open = show;
    if (show) { $("#athmenu").innerHTML = this.html(); this.wireMenu(); }
    this.menu.set(show);
  }

  wireMenu() {
    document.querySelectorAll("#athmenu [data-athlete]").forEach((b) => b.addEventListener("click", () => this.send({action: "athlete_switch", name: b.dataset.athlete})));
    document.querySelectorAll("#athmenu [data-remove]").forEach((b) => b.addEventListener("click", () => this.remove(b.dataset.remove)));
    document.querySelectorAll("#athmenu [data-folder]").forEach((b) => b.addEventListener("click", () => this.folderForm(b.dataset.folder)));
    $("#athname")?.addEventListener("input", () => { $("#athfolder").placeholder = this.folderFor($("#athname").value.trim().toLowerCase() || "name"); });
    $("#athaddbtn")?.addEventListener("click", () => this.send({action: "athlete_add", name: $("#athname").value, folder: $("#athfolder").value}));
  }

  // give an athlete another folder: moved there (a job: a rename, or on another drive copied, checked, the old one
  // deleted), or, when it's gone from its place, only pointed to where you moved it (athletes.FolderMove)
  folderForm(name) {
    const x = S.athletes.athletes.find((a) => a.name === name), box = $("#athmove");
    box.hidden = false;
    box.innerHTML = `<div class="text-sm"><b>${x.missing ? `Where is ${esc(name)}'s folder now?` : `Move ${esc(name)}'s folder`}</b></div>
      <div class="text-sm text-muted">${x.missing ? `It isn't at ${esc(x.folder)} any more: give the folder it's in now (the one with their goodpush.toml).`
        : `Now in ${esc(x.folder)}. Pick a new or empty folder; on another drive it's copied and checked, then the old one is deleted.`}</div>
      <label class="mt-2 block text-sm">Folder <input class="input" type="text" id="athmovepath" value="${esc(x.missing ? "" : x.folder)}" spellcheck="false"></label>
      <button type="button" class="btn btn-sm btn-primary mt-2.5" id="athmovebtn">${x.missing ? "Use this folder" : "Move"}</button>`;
    $("#athmovebtn").addEventListener("click", () => this.move(name));
    $("#athmovepath").focus();
  }

  async move(name) {
    const folder = $("#athmovepath").value.trim();
    if (folder && await api.action({action: "athlete_move", name, folder}, `Moving ${name}'s folder…`)) this.toggle(false);
  }

  // take an athlete off this computer: their sign-ins here go; their folder stays unless ticked, then it's deleted
  // with everything in it (the menu redraws, no reload)
  async remove(name) {
    const x = S.athletes.athletes.find((a) => a.name === name);
    const del = await ask.confirmCheck({title: `Remove ${x?.label || name} from this computer?`, yes: "Remove", danger: true,
      text: `Their sign-ins here (Garmin etc.) are deleted. Their folder stays, unless you tick the box:\n${x?.folder || ""}`,
      check: "Also delete their folder: rides, downloads, plan and settings, for good"});
    if (del === null) return;
    if (del && !await ask.confirm({title: `Delete ${x?.folder || name}?`, yes: "Delete for good", danger: true,
      text: "Everything in it goes, including the raw downloads and ride files. A backup (Settings > Backup) is the only way back."})) return;
    const j = await api.query({action: "athlete_remove", name, delete_folder: del});
    if (!j) return;
    S.athletes = j.athletes;
    this.label();
    this.toggle(true);
    toast.show(del ? `${name} and their folder deleted` : `${name} removed`);
  }

  async send(body) {
    const j = await api.query(body);
    if (!j) return;
    toast.show("Switching…");
    location.reload();                 // every page and cache starts again with the other athlete's data
  }

  wire() {
    $("#brandbtn").addEventListener("click", (e) => { e.stopPropagation(); this.toggle(); });
    $("#brandname").addEventListener("click", (e) => { e.stopPropagation(); this.toggle(false); this.rename(); });
    $("#athmenu").addEventListener("click", (e) => e.stopPropagation());
    document.addEventListener("click", () => { if (this.open) this.toggle(false); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && this.open) this.toggle(false); });
  }
}
export const athleteMenu = new AthleteMenu();
