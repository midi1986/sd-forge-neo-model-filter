// Runs javascript/model_filter.js against a minimal fake DOM and checks
// its sorting, dimming, badges, filter chips, progress line and refresh
// behaviour. No packages needed:
//
//     node tools/check_frontend.js
//
// Exits non-zero if any check fails. Not a substitute for a live check in
// the browser: the fake DOM only models what the script touches.
"use strict";

const fs = require("fs");
const path = require("path");

const src = fs.readFileSync(path.join(__dirname, "..", "javascript", "model_filter.js"), "utf8");

// --- a very small DOM ------------------------------------------------------

// Every wait, in the script and in the checks, is this much shorter: they
// keep their order, and the whole run takes seconds.
const SPEED = 5;
const later = function (fn, ms) { return setTimeout(fn, (ms || 0) / SPEED); };

let pendingRecords = [];
let attributeReads = 0;
let observerCallback = null;
const observed = new Set();

function note(target) {
    if (observed.has(target)) pendingRecords.push({target: target});
}

class FakeElement {
    constructor(tag) {
        this.tagName = (tag || "div").toUpperCase();
        this.children = [];
        this.parentNode = null;
        this.attrs = {};
        this.dataset = {};
        this.listeners = {};
        this.textContent = "";
        this.title = "";
        this.id = "";
        this.style = {};
        this.rect = {left: 0, top: 0, width: 100, height: 100};
        const classes = new Set();
        this.classes = classes;
        this.classList = {
            add(c) { classes.add(c); },
            remove(c) { classes.delete(c); },
            toggle(c, on) { if (on === undefined ? !classes.has(c) : on) classes.add(c); else classes.delete(c); },
            contains(c) { return classes.has(c); },
        };
    }
    get className() { return Array.from(this.classes).join(" "); }
    set className(value) { this.classes.clear(); String(value).split(/\s+/).filter(Boolean).forEach((c) => this.classes.add(c)); }
    get firstChild() { return this.children[0] || null; }
    get isConnected() { let n = this; while (n.parentNode) n = n.parentNode; return n === root; }
    getAttribute(k) { attributeReads++; return this.attrs[k] === undefined ? null : this.attrs[k]; }
    setAttribute(k, v) { this.attrs[k] = String(v); }
    removeAttribute(k) { delete this.attrs[k]; }
    get allText() {
        return [this.textContent].concat(this.children.map((c) => c.allText)).filter(Boolean).join(" | ");
    }
    hasAttribute(k) { return this.attrs[k] !== undefined; }
    _detach(child) {
        if (child.parentNode) {
            const siblings = child.parentNode.children;
            const at = siblings.indexOf(child);
            if (at !== -1) siblings.splice(at, 1);
            note(child.parentNode);
            child.parentNode = null;
        }
    }
    appendChild(child) {
        if (child.isFragment) {
            child.children.slice().forEach((c) => this.appendChild(c));
            child.children = [];
            return child;
        }
        this._detach(child);
        child.parentNode = this;
        this.children.push(child);
        note(this);
        return child;
    }
    insertBefore(child, ref) {
        this._detach(child);
        child.parentNode = this;
        const at = ref ? this.children.indexOf(ref) : -1;
        if (at === -1) this.children.push(child); else this.children.splice(at, 0, child);
        note(this);
        return child;
    }
    remove() { this._detach(this); }
    contains(node) { while (node) { if (node === this) return true; node = node.parentNode; } return false; }
    getClientRects() { return this.classes.has("hidden") || this.classes.has("model-filter-hidden") ? [] : [this.rect]; }
    getBoundingClientRect() {
        const r = this.rect;
        // A fixed popup sits where its style says; everything else at its rect.
        const left = this.style.left !== undefined ? parseFloat(this.style.left) : r.left;
        const top = this.style.top !== undefined ? parseFloat(this.style.top) : r.top;
        return {left: left, top: top, width: r.width, height: r.height, right: left + r.width, bottom: top + r.height};
    }
    closest(selector) {
        let n = this;
        while (n) {
            if (matches(n, selector)) return n;
            n = n.parentNode;
        }
        return null;
    }
    querySelectorAll(selector) {
        const out = [];
        const walk = function (node) {
            node.children.forEach(function (child) {
                if (selector.split(",").some((s) => matches(child, s.trim()))) out.push(child);
                walk(child);
            });
        };
        walk(this);
        return out;
    }
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
    addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
    dispatchEvent(event) { (this.listeners[event.type] || []).forEach((fn) => fn(event)); }
    click() { this.dispatchEvent({type: "click", target: this, preventDefault() {}, stopPropagation() {}}); }
}

// Supports: "#id", ".class", "tag.class", "tag.class.class", "a b" (descendant).
function matches(node, selector) {
    const parts = selector.split(/\s+/);
    const last = parts[parts.length - 1];
    if (!matchesSimple(node, last)) return false;
    if (parts.length === 1) return true;
    let ancestor = node.parentNode;
    const rest = parts.slice(0, -1).join(" ");
    while (ancestor) {
        if (matches(ancestor, rest)) return true;
        ancestor = ancestor.parentNode;
    }
    return false;
}

function matchesSimple(node, simple) {
    if (simple.charAt(0) === "#") return node.id === simple.slice(1);
    const bits = simple.split(".");
    const tag = bits.shift();
    if (tag && node.tagName !== tag.toUpperCase()) return false;
    return bits.every((c) => node.classes.has(c));
}

const root = new FakeElement("body");
const cardClicks = [];
const quicksettings = new FakeElement("div");
quicksettings.id = "quicksettings";
root.appendChild(quicksettings);
// Since host 2.34 #quicksettings is a column of two rows; the dropdowns are
// in the first.
const quickRows = [new FakeElement("div"), new FakeElement("div")];
quickRows.forEach((row) => { row.className = "quicksettings_row"; quicksettings.appendChild(row); });

function makePane(id) {
    const pane = new FakeElement("div");
    pane.className = "extra-network-pane";
    pane.id = id + "_pane";
    const content = new FakeElement("div");
    const container = new FakeElement("div");
    container.className = "extra-network-cards";
    container.id = id + "_cards";
    pane.appendChild(content);
    content.appendChild(container);
    root.appendChild(pane);
    return container;
}

function makeCard(container, name, arch, sub, source) {
    const card = new FakeElement("div");
    card.className = "card";
    card.name = name;
    card.attrs["data-sort-path"] = "d:\\models\\" + name + ".safetensors";
    card.addEventListener("click", function () { cardClicks.push(name); });
    if (arch !== undefined) card.attrs["data-sort-arch"] = arch;
    if (sub !== undefined) card.attrs["data-sort-subarch"] = sub;
    if (source !== undefined) card.attrs["data-sort-subsrc"] = source;
    container.appendChild(card);
    return card;
}

// Host order: alphabetical by name, as the host's default sort would give.
const lora = makePane("txt2img_lora");
[
    ["a_pony", "xl", "pony"], ["b_illu", "xl", "illustrious"], ["c_pony", "xl", "pony"],
    ["d_illu", "xl", "illustrious", "filename"], ["e_sdxl", "xl", "sdxl"], ["f_flux", "flux", undefined],
    ["g_plain", "xl", undefined], ["h_unknown", "unknown", undefined],
].forEach((c) => makeCard(lora, c[0], c[1], c[2], c[3]));

const checkpoints = makePane("txt2img_checkpoints");
[["ck_pony", "xl", "pony"], ["ck_flux", "flux", "flux1"], ["ck_illu", "xl", "illustrious"]]
    .forEach((c) => makeCard(checkpoints, c[0], c[1], c[2]));

const embeddings = makePane("txt2img_textual_inversion");
makeCard(embeddings, "emb_one");

let refreshClicks = [];
["txt2img_lora", "img2img_lora", "txt2img_checkpoints", "img2img_checkpoints"].forEach(function (id) {
    const button = new FakeElement("button");
    button.id = id + "_extra_refresh_internal";
    button.addEventListener("click", function () { refreshClicks.push(id); });
    root.appendChild(button);
});

// What the host's own applySort does: rewrite the container in its order.
function hostSort(container, order) {
    container.querySelectorAll(".model-filter-folder").forEach((heading) => heading.remove());
    order.forEach(function (name) {
        container.appendChild(container.children.find((card) => card.name === name));
    });
    const records = pendingRecords;
    pendingRecords = [];
    observerCallback(records);
}

let payload = null;
let poll = null;
const requests = [];
const documentListeners = {};
const documentOptions = {};
const windowListeners = {};
const fire = function (listeners, type, event) { (listeners[type] || []).forEach((fn) => fn(event || {})); };
const watchers = new Set();
// What the browser does when a watched element is scrolled away or hidden.
const report = function (element, isIntersecting) {
    Array.from(watchers).filter((w) => w.target === element)
        .forEach((w) => w.callback([{target: element, isIntersecting: isIntersecting}]));
};
let infoReply = null;
let overrideReply = null;
let deleteReply = null;
let optionsReply = null;
// Set to hold answers back: a list collects functions that deliver a state
// answer as it was when asked; a promise delays storing a switch.
let lateState = null;
let optionsGate = null;
const bulkReplies = {};
const cssVars = {};
const store = {};
const opts = {model_filter_enabled: true, model_filter_dim_opacity: 0.35, model_filter_related_opacity: 0};
const sandbox = {
    gradioApp() { return root; },
    opts: opts,
    document: {
        createElement(tag) { return new FakeElement(tag); },
        createDocumentFragment() { const f = new FakeElement("fragment"); f.isFragment = true; return f; },
        documentElement: {style: {setProperty(key, value) { cssVars[key] = value; }}},
        hidden: false,
        addEventListener(type, fn, options) {
            (documentListeners[type] = documentListeners[type] || []).push(fn);
            documentOptions[type] = options;
        },
    },
    window: {
        innerWidth: 1000, innerHeight: 800,
        addEventListener(type, fn) { (windowListeners[type] = windowListeners[type] || []).push(fn); },
    },
    IntersectionObserver: function (callback) {
        this.callback = callback;
        this.observe = function (target) { this.target = target; watchers.add(this); };
        this.disconnect = function () { watchers.delete(this); };
    },
    localStorage: {
        getItem(key) { return Object.prototype.hasOwnProperty.call(store, key) ? store[key] : null; },
        setItem(key, value) { store[key] = String(value); },
    },
    MutationObserver: function (callback) {
        observerCallback = callback;
        this.observe = function (target) { observed.add(target); };
        this.takeRecords = function () {
            const records = pendingRecords;
            pendingRecords = [];
            return records;
        };
    },
    WeakSet, Event: function (type) { this.type = type; }, console,
    // The script polls with setInterval(refresh, ...): keep the function so
    // the checks below can drive each poll by hand.
    setInterval(fn) { poll = fn; },
    setTimeout: later, clearTimeout,
    fetch(url, options) {
        requests.push({url: String(url), options: options || null});
        if (lateState && /\/state$/.test(String(url))) {
            const old = JSON.parse(JSON.stringify(payload));
            return new Promise(function (resolve) {
                lateState.push(function () { resolve({ok: true, json() { return Promise.resolve(old); }}); });
            });
        }
        if (optionsGate && /\/options$/.test(String(url))) {
            return optionsGate.then(function () {
                const reply = optionsReply(JSON.parse(options.body));
                return {ok: true, json() { return Promise.resolve(reply); }};
            });
        }
        // Read lazily, as a real response body would be: the first poll
        // is made while this script is still setting up.
        const body = function () {
            if (String(url).indexOf("/info") !== -1) return infoReply;
            if (String(url).indexOf("/override") !== -1) return overrideReply;
            if (String(url).indexOf("/options") !== -1) return optionsReply(JSON.parse(options.body));
            const bulk = /\/delete-(\w+)$/.exec(String(url));
            if (bulk) return bulkReplies[bulk[1]](JSON.parse(options.body));
            if (String(url).indexOf("/delete") !== -1) return deleteReply;
            return payload;
        };
        return Promise.resolve({ok: true, json() { return Promise.resolve(body()); }});
    },
    onUiLoaded(fn) { fn(); },
    // The host's side of the sort buttons; filled in by the checks on it.
    extraNetworksApplySort: {},
    extraNetworksControlSortOnClick(event, tabname, page) {
        event.target.parentNode.children.forEach((c) => c.classes.delete("extra-network-control--enabled"));
        event.target.classes.add("extra-network-control--enabled");
        later(() => sandbox.extraNetworksApplySort[tabname + "_" + page](), 1);
    },
};
new Function(...Object.keys(sandbox), src)(...Object.values(sandbox));

// --- helpers ----------------------------------------------------------------

const settle = function () { return new Promise(function (resolve) { later(resolve, 200); }); };
const order = function (container) { return container.children.filter((c) => c.name).map((card) => card.name).join(" "); };
const visible = function (container) {
    return container.children.filter((card) => !card.classes.has("model-filter-hidden")).map((card) => card.name).join(" ");
};
const find = function (name) {
    return lora.children.concat(checkpoints.children, embeddings.children).find((card) => card.name === name);
};
const look = function (name) {
    const card = find(name);
    return card.classes.has("model-filter-dim") ? "dim" : card.classes.has("model-filter-related") ? "related" : "";
};
const badge = function (name) {
    const found = find(name).querySelector(".model-filter-badge");
    return found ? found.textContent : null;
};
const bar = function (container) { return container.closest(".extra-network-pane").querySelector(".model-filter-bar"); };
const chips = function (container) {
    const found = bar(container);
    if (!found) return null;
    return found.querySelectorAll(".model-filter-chip").map(function (chip) {
        return (chip.classes.has("model-filter-chip-active") ? "*" : "") + chip.textContent.replace(/\s+/g, " ").trim();
    }).join(" | ");
};
const chip = function (container, label) {
    return bar(container).querySelectorAll(".model-filter-chip").find((c) => c.dataset.group === label);
};
const status = function (container) {
    const found = bar(container);
    const el = found ? found.querySelector(".model-filter-status") : null;
    return el ? el.textContent : null;
};

let failed = 0;
function check(label, got, want) {
    const ok = JSON.stringify(got) === JSON.stringify(want);
    console.log((ok ? "PASS  " : "FAIL  ") + label);
    if (!ok) {
        failed++;
        console.log("        got  " + JSON.stringify(got));
        console.log("        want " + JSON.stringify(want));
    }
}

async function next(newPayload) {
    payload = newPayload;
    poll();
    await settle();
}

// --- checks -----------------------------------------------------------------

(async function () {
    const base = {arch: "xl", scan_complete: true, civitai_complete: true, civitai_status: "done", civitai_done: 0, civitai_total: 0};
    const pony = Object.assign({}, base, {matches: ["pony", "sdxl"], civitai_revision: 0});

    payload = pony;
    await settle();   // the poll made by onUiLoaded
    await next(pony);

    // Sorting and dimming (LoRA pane).
    check("pony checkpoint: full, related, other-arch; host order kept inside each",
        order(lora), "a_pony c_pony e_sdxl g_plain h_unknown b_illu d_illu f_flux");
    check("pony checkpoint: classes",
        [look("a_pony"), look("e_sdxl"), look("g_plain"), look("h_unknown"), look("b_illu"), look("f_flux")],
        ["", "", "", "", "related", "dim"]);
    check("related opacity is clamped to 0.1", cssVars["--model-filter-related-opacity"], "0.1");
    check("no card refresh on the first polls", refreshClicks.length, 0);

    // Badges.
    check("badges show sub-family, else architecture, else ?",
        [badge("a_pony"), badge("b_illu"), badge("f_flux"), badge("g_plain"), badge("h_unknown")],
        ["pony", "illustrious", "flux ?", "xl ?", "?"]);
    check("a guessed sub-family is marked with ~", badge("d_illu"), "~illustrious");
    check("checkpoint cards get badges too", [badge("ck_pony"), badge("ck_flux")], ["pony", "flux1"]);
    check("untagged panes get no badges and no bar", [badge("emb_one"), bar(embeddings)], [null, null]);

    // Checkpoint pane: tagged and filterable, never dimmed or reordered.
    check("checkpoint cards are not dimmed", [look("ck_pony"), look("ck_flux"), look("ck_illu")], ["", "", ""]);
    check("checkpoint cards keep host order", order(checkpoints), "ck_pony ck_flux ck_illu");

    // Filter chips.
    check("lora chips: all, then groups by count",
        chips(lora), "*All 8 | all xl 6 | illustrious 2 | pony 2 | flux ? 1 | sdxl 1 | xl ? 1 | ? 1");
    check("checkpoint chips",
        chips(checkpoints), "*All 3 | all xl 2 | flux1 1 | illustrious 1 | pony 1");

    const writesBefore = pendingRecords.length;
    const barBefore = bar(lora);
    const chipBefore = chip(lora, "pony");
    await next(pony);
    check("an unchanged pane is not rewritten (same bar, same chip, no container writes)",
        [bar(lora) === barBefore, chip(lora, "pony") === chipBefore, pendingRecords.length], [true, true, writesBefore]);
    attributeReads = 0;
    await next(pony);
    check("a poll that changes nothing does not even look at the cards", attributeReads, 0);
    const running = Object.assign({}, pony, {civitai_status: "running", civitai_done: 1, civitai_total: 4});
    await next(running);
    check("...but still updates the progress line", [status(lora), attributeReads], ["Civitai lookup: 1 / 4 (25%)", 0]);
    const globalBox = () => quicksettings.querySelector("#model-filter-global-status");
    check("the status box sits in the row with the dropdowns", globalBox().parentNode === quickRows[0], true);
    await next(pony);

    chip(lora, "pony").click();
    await settle();
    check("selecting a group hides the others", visible(lora), "a_pony c_pony");
    check("...and marks its chip", chips(lora), "All 8 | all xl 6 | illustrious 2 | *pony 2 | flux ? 1 | sdxl 1 | xl ? 1 | ? 1");
    check("...in that pane only", visible(checkpoints), "ck_pony ck_flux ck_illu");

    chip(lora, "illustrious").click();
    await settle();
    check("groups add up", visible(lora), "a_pony c_pony b_illu d_illu");

    chip(lora, "pony").click();
    await settle();
    check("clicking a selected group again removes it", visible(lora), "b_illu d_illu");

    const rightClick = async function (group) {
        let prevented = false;
        chip(lora, group).dispatchEvent({type: "contextmenu", preventDefault() { prevented = true; }, stopPropagation() {}});
        await settle();
        return prevented;
    };
    check("a right click selects that group alone, without the browser's menu",
        [await rightClick("pony"), visible(lora)], [true, "a_pony c_pony"]);
    await rightClick("pony");
    check("...and does not take it out again", visible(lora), "a_pony c_pony");
    chip(lora, "flux").click();
    await rightClick("arch:xl");
    check("...a whole architecture likewise", visible(lora), "a_pony c_pony e_sdxl g_plain b_illu d_illu");
    await rightClick("__all__");
    check("...and All shows everything", visible(lora), order(lora));
    chip(lora, "illustrious").click();
    await settle();

    chip(lora, "__all__").click();
    await settle();
    check("All clears the selection", visible(lora), order(lora));

    // The switches below the chips.
    const row = function (container) { return bar(container).querySelector(".model-filter-options"); };
    const switches = function () {
        return row(lora).querySelectorAll("button").filter((b) => b.classes.has("model-filter-chip-active")).map((b) => b.textContent).join(" ");
    };
    const flip = async function (label) {
        row(lora).querySelectorAll("button").find((b) => b.textContent === label).click();
        await settle();
    };
    const posted = function () { return requests.filter((r) => r.url.indexOf("/options") !== -1).map((r) => JSON.parse(r.options.body)); };
    check("no switches on a server that cannot store them", row(lora), null);
    const served = Object.assign({}, pony, {options: {dim: true, last: true, hide: false, mode: "Mixed"}});
    optionsReply = function (change) { served.options = Object.assign({}, served.options, {[change.name]: change.value}); return {ok: true}; };
    await next(served);
    check("switches show the stored values and how many LoRAs do not fit",
        [switches(), row(lora).children[0].textContent], ["Dim Move down Mixed", "LoRAs that don't fit (3):"]);
    check("...above the chips, and only for LoRAs", [bar(lora).children[0] === row(lora), row(checkpoints)], [true, null]);
    const grouped = order(lora);
    const label = (name) => ["fits-partly", "fits-not"].filter((c) => find(name).classes.has("model-filter-" + c)).join(" ");
    check("what is moved down is labelled", ["a_pony", "b_illu", "f_flux", "h_unknown"].map(label), ["", "fits-partly", "fits-not", ""]);
    await flip("Move down");
    check("...and only then", [label("b_illu"), label("f_flux")], ["", ""]);
    check("Move down off: the host's own order, still dimmed",
        [order(lora), look("f_flux"), look("b_illu"), switches()], ["a_pony b_illu c_pony d_illu e_sdxl f_flux g_plain h_unknown", "dim", "related", "Dim Mixed"]);
    await flip("Dim");
    check("Dim off: nothing is faded", [look("f_flux"), look("b_illu")], ["", ""]);
    await flip("Move down");
    check("Move down on again, without Dim", [order(lora), look("f_flux")], [grouped, ""]);
    await flip("Dim");
    await flip("Hide");
    check("Hide leaves only what fits", [visible(lora), visible(checkpoints)], ["a_pony c_pony e_sdxl g_plain h_unknown", "ck_pony ck_flux ck_illu"]);
    chip(lora, "flux").click();
    await settle();
    check("...but a type selected by hand is shown", visible(lora), "f_flux");
    chip(lora, "__all__").click();
    await settle();
    check("All goes back to what fits", visible(lora), "a_pony c_pony e_sdxl g_plain h_unknown");
    await flip("Hide");
    await flip("Family");
    await flip("Family");
    check("each change is stored once", posted().map((c) => c.name + "=" + c.value).join(" "),
        "last=false dim=false last=true dim=true hide=true hide=false mode=Family");
    await flip("Mixed");

    // A poll answered with the old values, arriving late: once while the
    // change is still on its way, and once after it is stored.
    const realReply = optionsReply;
    const fits = "a_pony c_pony e_sdxl g_plain h_unknown";
    const hideButton = function () { return row(lora).querySelectorAll("button").find((b) => b.textContent === "Hide"); };
    lateState = [];
    poll();
    poll();
    const late = lateState;
    lateState = null;
    let store_ = null;
    optionsGate = new Promise(function (resolve) { store_ = resolve; });
    hideButton().click();
    check("a change shows at once", visible(lora), fits);
    late[0]();
    await settle();
    check("...an old answer does not undo it while it is being stored", visible(lora), fits);
    lateState = [];
    poll();
    const during = lateState;
    lateState = null;
    during[0]();
    await settle();
    check("...nor does one asked for after the click", visible(lora), fits);
    store_();
    optionsGate = null;
    await settle();
    late[1]();
    await settle();
    check("...nor one that arrives afterwards", [visible(lora), switches()], [fits, "Dim Move down Hide Mixed"]);
    optionsReply = function () { return {ok: false}; };
    await flip("Hide");
    check("a change the server refuses is taken back", switches(), "Dim Move down Hide Mixed");
    optionsReply = realReply;
    await flip("Hide");
    await next(Object.assign({}, served, {arch: null, preset_arch: null}));
    check("no switches without a checkpoint to compare with", row(lora), null);
    await next(pony);

    chip(checkpoints, "pony").click();
    await settle();
    check("checkpoint pane filters independently", [visible(checkpoints), visible(lora)], ["ck_pony", order(lora)]);
    check("selection is remembered", typeof store["model-filter-selection"], "string");
    chip(checkpoints, "__all__").click();
    await settle();

    // Whole-architecture chip.
    chip(lora, "arch:xl").click();
    await settle();
    check("the architecture chip selects every sub-family of it",
        visible(lora), "a_pony c_pony e_sdxl g_plain b_illu d_illu");
    check("...and shows as active", chip(lora, "arch:xl").classes.has("model-filter-chip-active"), true);
    chip(lora, "arch:xl").click();
    await settle();
    check("...and a second click takes them all out again", visible(lora), order(lora));

    // Popup: details and manual override.
    const popupEl = function () { return root.querySelector(".model-filter-popup"); };
    infoReply = {
        found: true, arch: "xl", subarch: "illustrious", source: "filename", structural_arch: "xl",
        base_model: null, hint: ["illustrious", "filename"], override: null,
        details: {model_id: 12, version_id: 77, model_name: "<b>Thing</b>", version_name: "v2", trained_words: ["trig one", "two"]},
        choices: [["xl", "pony"], ["xl", "illustrious"], ["xl", "noobai"], ["xl", "sdxl"], ["sd", "sd15"], ["flux", "flux1"]],
    };
    cardClicks.length = 0;
    find("d_illu").querySelector(".model-filter-badge").click();
    await settle();
    check("clicking a badge opens the popup and does not click the card",
        [Boolean(popupEl()), cardClicks.length], [true, 0]);
    check("the popup asks about that card's file",
        requests[requests.length - 1].url, "./sd-forge-model-filter/info?path=" + encodeURIComponent("d:\\models\\d_illu.safetensors"));
    const text = popupEl().allText;
    check("the popup shows the result, its source, and the Civitai details as plain text",
        [text.indexOf("xl / illustrious") !== -1, text.indexOf("guessed from the file name") !== -1,
            text.indexOf("<b>Thing</b> \u2014 v2") !== -1, text.indexOf("Trigger words: trig one, two") !== -1],
        [true, true, true, true]);
    check("the Civitai link points at the model version",
        popupEl().querySelector("a.model-filter-popup-link").href, "https://civitai.com/models/12?modelVersionId=77");

    check("without an explanation from the server the popup has none",
        popupEl().querySelectorAll(".model-filter-popup-note, .model-filter-popup-fact").length, 0);

    overrideReply = {ok: true, arch: "xl", subarch: "pony", source: "manual"};
    popupEl().querySelectorAll("button").find((b) => b.dataset.choice === "xl/pony").click();
    await settle();
    const sent = requests[requests.length - 1];
    check("choosing a sub-family posts it",
        [sent.url, sent.options.method, JSON.parse(sent.options.body)],
        ["./sd-forge-model-filter/override", "POST", {path: "d:\\models\\d_illu.safetensors", arch: "xl", sub: "pony"}]);
    check("...updates the card in place and closes the popup",
        [find("d_illu").getAttribute("data-sort-subarch"), find("d_illu").getAttribute("data-sort-subsrc"),
            badge("d_illu"), look("d_illu"), popupEl()],
        ["pony", "manual", "pony", "", null]);

    overrideReply = {ok: true, arch: "xl", subarch: "illustrious", source: "filename"};
    find("d_illu").querySelector(".model-filter-badge").click();
    await settle();
    popupEl().querySelectorAll("button").find((b) => b.dataset.choice === "auto").click();
    await settle();
    check("Automatic clears the manual choice",
        [JSON.parse(requests[requests.length - 1].options.body).arch, badge("d_illu"), look("d_illu")],
        ["", "~illustrious", "related"]);

    // An architecture without sub-families, for a file nothing recognised.
    const pick = async function (choice, reply) {
        overrideReply = reply;
        find("h_unknown").querySelector(".model-filter-badge").click();
        await settle();
        const option = popupEl().querySelectorAll("button").find((b) => b.dataset.choice === choice);
        const seen = [option.textContent, option.title, popupEl().allText.indexOf("Model type set by you.") !== -1];
        option.click();
        await settle();
        return seen;
    };
    const known = infoReply;
    infoReply = {found: true, arch: "unknown", subarch: "", source: "", override: null, choices: [["xl", "pony", "SDXL"], ["krea", "", "Krea 2"]]};
    check("an architecture without sub-families is offered by its name",
        await pick("krea/", {ok: true, arch: "krea", subarch: "", source: "manual"}), ["krea", "Krea 2", false]);
    check("...posted without a sub-family, and shown on the card",
        [JSON.parse(requests[requests.length - 1].options.body), badge("h_unknown"), look("h_unknown")],
        [{path: "d:\\models\\h_unknown.safetensors", arch: "krea", sub: ""}, "krea", "dim"]);
    infoReply = Object.assign({}, infoReply, {arch: "krea", source: "manual", override: ["krea", ""]});
    check("...and the popup says who set it",
        await pick("auto", {ok: true, arch: "unknown", subarch: "", source: ""}), ["Automatic", "Use what was detected", true]);
    check("...until it is taken back", [badge("h_unknown"), look("h_unknown")], ["?", ""]);
    // A page load brings the cards the host built at its start; the other
    // tab has never heard of the change.
    const byHand = Object.assign({}, pony, {manual: {"D:/Models/H_Unknown.safetensors": ["krea", "", "manual"]}});
    await next(Object.assign({}, pony, {manual: {"D:/Models/H_Unknown.safetensors": ["xl", "pony", "manual"]}}));
    check("a sub-family chosen earlier is applied to a card that does not have it", badge("h_unknown"), "pony");
    await next(byHand);
    check("a choice made earlier is applied to cards that do not have it", [badge("h_unknown"), look("h_unknown")], ["krea", "dim"]);
    find("h_unknown").setAttribute("data-sort-arch", "unknown");
    hostSort(lora, order(lora).split(" "));
    await settle();
    check("...and to those the host brings back", badge("h_unknown"), "krea");
    await next(Object.assign({}, pony, {manual: {"D:/Models/H_Unknown.safetensors": ["unknown", "", ""]}}));
    check("...as is taking it back", [badge("h_unknown"), look("h_unknown")], ["?", ""]);
    infoReply = known;

    overrideReply = {ok: false, error: "not a valid choice"};
    find("d_illu").querySelector(".model-filter-badge").click();
    await settle();
    popupEl().querySelectorAll("button").find((b) => b.dataset.choice === "xl/pony").click();
    await settle();
    check("a refused override changes nothing and leaves the popup open",
        [badge("d_illu"), Boolean(popupEl())], ["~illustrious", true]);
    infoReply = {found: false};
    find("a_pony").querySelector(".model-filter-badge").click();
    await settle();
    check("an unknown model gets a plain message", popupEl().allText, "No information about this model yet.");
    find("a_pony").querySelector(".model-filter-badge").click();
    await settle();
    check("only one popup exists at a time", root.querySelectorAll(".model-filter-popup").length, 1);

    // Popup: why the model was recognised as what it is.
    infoReply = {
        found: true, arch: "flux", subarch: "", source: "", base_model: "Illustrious", override: null, details: null, choices: [],
        evidence: {facts: ["Fact <i>one</i>.", "Fact two."], notes: ["Civitai disagrees."],
            trained_on: "base.safetensors", no_subfamily: "Sub-family not known: because."},
    };
    find("f_flux").querySelector(".model-filter-badge").click();
    await settle();
    const lines = function (c) { return popupEl().querySelectorAll("." + c).map((el) => el.textContent); };
    check("the popup lists the facts and the contradictions as plain text",
        [lines("model-filter-popup-fact"), lines("model-filter-popup-note")],
        [["Fact <i>one</i>.", "Fact two."], ["Made for another architecture than the selected checkpoint (xl).", "Civitai disagrees."]]);
    check("...why the sub-family is missing, once, and what it was trained on",
        [popupEl().allText.split("Sub-family not known").length - 1, popupEl().allText.indexOf("not known: because.") !== -1,
            popupEl().allText.indexOf("Trained on: base.safetensors") !== -1], [1, true, true]);
    find("a_pony").querySelector(".model-filter-badge").click();
    await settle();
    check("a model that fits the checkpoint gets no such warning", lines("model-filter-popup-note"), ["Civitai disagrees."]);

    // Popup: position. It belongs to its card.
    const place = function () { return [popupEl().style.left, popupEl().style.top]; };
    const openAt = async function (name, x, y) {
        fire(documentListeners, "click", {target: root});
        const target = find(name).querySelector(".model-filter-badge");
        target.dispatchEvent({type: "click", target: target, clientX: x, clientY: y, preventDefault() {}, stopPropagation() {}});
        await settle();
    };
    find("a_pony").rect = {left: 200, top: 300, width: 100, height: 100};
    await openAt("a_pony", 210, 310);
    check("the popup opens next to the click", place(), ["210px", "322px"]);
    find("a_pony").rect.top = 180;
    fire(documentListeners, "scroll", {target: lora});
    check("scrolling moves it with its card", place(), ["210px", "202px"]);
    check("...listening in the capture phase, since scroll events do not bubble", documentOptions.scroll.capture, true);
    find("a_pony").rect.top = 250;
    fire(windowListeners, "resize");
    check("so does resizing the window", place(), ["210px", "272px"]);
    report(find("a_pony"), true);
    check("it stays open while its card is in view", Boolean(popupEl()), true);
    report(find("a_pony"), false);
    check("it closes when its card leaves the view or its tab is hidden", [popupEl(), watchers.size], [null, 0]);
    fire(documentListeners, "scroll", {target: lora});

    find("a_pony").rect = {left: 950, top: 750, width: 100, height: 100};
    await openAt("a_pony", 990, 790);
    check("near the window's edge it is shifted back inside", place(), ["892px", "692px"]);
    find("a_pony").rect.top = 700;
    fire(documentListeners, "scroll", {target: lora});
    check("...and keeps that distance while scrolling", place(), ["892px", "642px"]);

    fire(documentListeners, "click", {target: popupEl().children[0]});
    check("a click inside leaves it open", Boolean(popupEl()), true);
    fire(documentListeners, "keydown", {key: "Escape"});
    check("Escape closes it", [popupEl(), watchers.size], [null, 0]);
    await openAt("a_pony", 210, 310);
    fire(documentListeners, "click", {target: lora});
    check("a click outside closes it, even one another script stops", [popupEl(), documentOptions.click], [null, true]);

    infoReply = {found: true, arch: "xl", subarch: "pony", source: "civitai", choices: [], details: {model_id: 12, model_name: "T"}};
    await openAt("a_pony", 210, 310);
    sandbox.document.hidden = true;
    fire(documentListeners, "visibilitychange");
    check("switching to another browser tab closes it", popupEl(), null);
    await openAt("a_pony", 210, 310);
    popupEl().querySelector("a.model-filter-popup-link").click();
    fire(documentListeners, "visibilitychange");
    check("...but not when its own Civitai link opened that tab", Boolean(popupEl()), true);
    fire(documentListeners, "visibilitychange");
    check("...which counts for that one time only", popupEl(), null);
    sandbox.document.hidden = false;

    // Deleting. On copies of the pane's cards that are put back afterwards.
    const press = function (label) {
        const b = popupEl().querySelectorAll("button").find((el) => el.textContent === label);
        if (b) b.click();
        return Boolean(b);
    };
    const deletes = function () { return requests.filter((r) => r.url.indexOf("/delete") !== -1).length; };
    const armed = function () { return new Promise(function (resolve) { later(resolve, 650); }); };
    infoReply = {found: true, arch: "xl", subarch: "pony", source: "civitai", choices: []};
    await openAt("c_pony", 210, 310);
    check("no Delete button unless the server offers it", press("Delete\u2026"), false);
    infoReply.delete = {files: ["c_pony.safetensors"], size: 5, blocked: "it is in use"};
    await openAt("c_pony", 210, 310);
    check("a model that cannot be deleted says why, with no button",
        [press("Delete\u2026"), popupEl().allText.indexOf("Cannot be deleted: it is in use.") !== -1], [false, true]);
    infoReply.delete = {files: ["c_pony.safetensors", "c_pony.png"], size: 228 * 1024 * 1024, blocked: null};
    await openAt("c_pony", 210, 310);
    press("Delete\u2026");
    check("Delete only asks, naming the files and their size",
        [deletes(), lines("model-filter-popup-fact"), popupEl().allText.indexOf("these 2 files to the Recycle Bin? (228 MB)") !== -1],
        [0, ["c_pony.safetensors", "c_pony.png"], true]);
    check("...without a note about the Recycle Bin", popupEl().allText.indexOf("Trash folder"), -1);
    press("Move to Recycle Bin");
    check("a double click cannot confirm it", deletes(), 0);
    press("Cancel");
    await armed();
    check("Cancel goes back to the start", [deletes(), press("Move to Recycle Bin"), press("Delete\u2026")], [0, false, true]);
    await armed();
    deleteReply = {ok: false, error: "it is probably in use"};
    press("Move to Recycle Bin");
    await settle();
    check("a refusal is shown and the card stays",
        [deletes(), popupEl().allText.indexOf("Not deleted: it is probably in use.") !== -1, Boolean(find("c_pony"))], [1, true, true]);
    const sentDelete = requests.filter((r) => r.url.indexOf("/delete") !== -1).pop();
    check("the request names the file and the confirmed list", JSON.parse(sentDelete.options.body),
        {path: "d:\\models\\c_pony.safetensors", files: ["c_pony.safetensors", "c_pony.png"]});

    const loraBefore = order(lora);
    const removed = find("c_pony");
    const twin = makeCard(checkpoints, "c_pony", "xl", "pony");
    await settle();
    await openAt("c_pony", 210, 310);
    press("Delete\u2026");
    await armed();
    deleteReply = {ok: true, left: []};
    const again = popupEl().querySelectorAll("button").find((el) => el.textContent === "Move to Recycle Bin");
    again.click();
    again.click();
    await settle();
    check("confirming sends it once, closes the popup and removes the card from every pane",
        [deletes(), popupEl(), removed.parentNode, twin.parentNode], [2, null, null, null]);
    check("...leaving the other cards in their order", order(lora), loraBefore.replace("c_pony ", ""));

    // The host serves its old card list after a page reload.
    lora.insertBefore(removed, lora.children[0]);
    payload.deleted = ["D:/Models/C_Pony.safetensors"];
    poll();
    await settle();
    check("a deleted model's card does not come back with the host's cached list", removed.parentNode, null);
    payload.deleted = [];
    delete removed.modelFilterOrder;
    lora.appendChild(removed);
    hostSort(lora, lora.children.map((card) => card.name).sort());
    poll();
    await settle();
    check("a restored one does", order(lora), loraBefore);

    // Deleting every LoRA shown.
    const bulkEl = function () { return lora.closest(".extra-network-pane").querySelector(".model-filter-bulk"); };
    const bulkText = function () { return bulkEl() ? bulkEl().allText : null; };
    const pressBulk = function (label) {
        const b = bulkEl().querySelectorAll("button").find((el) => el.textContent.indexOf(label) === 0);
        if (b) b.click();
        return Boolean(b);
    };
    const sentBulk = function (kind) {
        return requests.filter((r) => r.url.indexOf("/delete-" + kind) !== -1).map((r) => JSON.parse(r.options.body));
    };
    const names = function (list) { return list.map((p) => /([^\\]+)\.safetensors$/.exec(p)[1]).join(" "); };
    const extras = [];
    for (let i = 10; i < 23; i++) extras.push(makeCard(lora, "x_flux" + i, "flux", undefined));
    observerCallback(pendingRecords.splice(0));
    const cardsBefore = lora.children.slice();
    bulkReplies.plan = (body) => ({ok: true, size: 1024 * 1024 * 1024 * 3, blocked: null, skipped: [],
        items: body.paths.map((p) => ({path: p, files: [names([p]) + ".safetensors", names([p]) + ".png"]}))});
    bulkReplies.many = (body) => ({ok: true, deleted: body.items.map((i) => i.path), failed: [], left: []});
    bulkReplies.finish = () => ({ok: true, folders: 2});

    chip(lora, "flux").click();
    await next(payload);
    check("deleting many is not offered while the server does not allow it", bulkEl(), null);
    chip(lora, "__all__").click();
    await next(Object.assign({}, payload, {can_delete: true}));
    check("...nor while no type is selected", bulkEl(), null);
    chip(lora, "flux").click();
    await settle();
    check("selecting a type offers it, below the list",
        [bulkText(), lora.closest(".extra-network-pane").children.slice(-1)[0] === bulkEl()], ["Delete all LoRAs shown\u2026", true]);
    chip(checkpoints, "flux1").click();
    await settle();
    check("not for checkpoints", checkpoints.closest(".extra-network-pane").querySelector(".model-filter-bulk"), null);
    chip(checkpoints, "__all__").click();

    extras[0].classList.add("hidden"); // by the host's search box
    pressBulk("Delete all");
    await settle();
    check("it asks about exactly the visible cards", [sentBulk("plan").length, names(sentBulk("plan")[0].paths)],
        [1, "f_flux " + extras.slice(1).map((c) => c.name).join(" ")]);
    check("...naming number, files, size, types and every model",
        ["Move 13 LoRAs (26 files, 3.0 GB) to the Recycle Bin?", "13 \u00d7 flux ?", "x_flux22.safetensors"].map((t) => bulkText().indexOf(t) !== -1),
        [true, true, true]);
    pressBulk("Move 13");
    await settle();
    check("a double click cannot confirm it", sentBulk("many").length, 0);
    chip(lora, "pony").click();
    await armed();
    check("changing the selection withdraws the question", [bulkText(), pressBulk("Move 13")], ["Delete all LoRAs shown\u2026", false]);
    chip(lora, "pony").click();
    await settle();

    bulkReplies.plan = () => ({ok: true, size: 1, blocked: "the bin is too full", skipped: [], items: [{path: "x", files: ["x"]}]});
    pressBulk("Delete all");
    await settle();
    check("a full bin is explained and nothing can be confirmed", [bulkText().indexOf("Cannot be deleted: the bin is too full.") !== -1, pressBulk("Move")], [true, false]);
    pressBulk("OK");

    // As a Linux server answers.
    bulkReplies.plan = (body) => ({ok: true, size: 5, blocked: null, skipped: [{name: "f_flux", reason: "it is loaded"}],
        bin: "trash", folders: ["/data/.Trash-1000"],
        items: body.paths.slice(1).map((p) => ({path: p, files: [names([p])]}))});
    pressBulk("Delete all");
    await armed();
    await settle();
    check("a model that stays is named", bulkText().indexOf("Stays: f_flux (it is loaded)") !== -1, true);
    check("...and on Linux the trash folder", ["to the trash?", "Trash folder: /data/.Trash-1000."].map((t) => bulkText().indexOf(t) !== -1), [true, true]);
    const refreshesBefore = refreshClicks.length;
    bulkReplies.many = function (body) {
        const paths = body.items.map((i) => i.path);
        const last = paths.length < 10 ? paths.pop() : null;
        return {ok: true, deleted: paths, failed: last ? [{name: "last", reason: "in use"}] : [], left: []};
    };
    pressBulk("Move 12");
    await settle();
    check("sent in batches, then finished once", [sentBulk("many").map((b) => b.items.length), sentBulk("finish").length], [[10, 2], 1]);
    check("the result counts what really went and names what did not",
        ["Moved 11 LoRAs to the trash (of 12) and removed 2 empty folders.", "Not deleted: last (in use)"].map((t) => bulkText().indexOf(t) !== -1), [true, true]);
    check("the cards are gone, the hidden and the failed one stay",
        lora.children.filter((c) => c.name.indexOf("x_") === 0).map((c) => c.name), ["x_flux10", "x_flux22"]);
    check("the host's list is rebuilt once per tab, at the end", refreshClicks.length - refreshesBefore, 2);
    chip(lora, "__all__").click();
    await settle();
    check("the result stays until acknowledged", [bulkText().indexOf("Moved 11") !== -1, pressBulk("OK"), bulkEl()], [true, true, null]);

    // Stop, and a server that goes away.
    cardsBefore.forEach((c) => { delete c.modelFilterOrder; lora.appendChild(c); });
    extras[0].classList.remove("hidden");
    observerCallback(pendingRecords.splice(0));
    chip(lora, "flux").click();
    await settle();
    bulkReplies.plan = (body) => ({ok: true, size: 5, blocked: null, skipped: [], items: body.paths.map((p) => ({path: p, files: [names([p])]}))});
    bulkReplies.many = function (body) { pressBulk("Stop"); return {ok: true, deleted: body.items.map((i) => i.path), failed: [], left: []}; };
    pressBulk("Delete all");
    await armed();
    await settle();
    pressBulk("Move 14");
    await settle();
    check("Stop ends it after the current batch, and still tidies up",
        [sentBulk("many").length, sentBulk("finish").length, bulkText().indexOf("Moved 10 LoRAs to the Recycle Bin (of 14)") !== -1], [3, 2, true]);
    pressBulk("OK");
    await settle();
    bulkReplies.many = () => ({ok: false, error: "switched off"});
    pressBulk("Delete all");
    await armed();
    await settle();
    pressBulk("Move 4");
    await settle();
    check("a refusal stops the run and removes no card",
        [sentBulk("many").length, bulkText().indexOf("Stopped: switched off.") !== -1, visible(lora).split(" ").length], [4, true, 4]);
    pressBulk("OK");
    chip(lora, "__all__").click();
    extras.forEach((c) => c.remove());
    cardsBefore.filter((c) => extras.indexOf(c) === -1).forEach((c) => { delete c.modelFilterOrder; lora.appendChild(c); });
    hostSort(lora, lora.children.map((card) => card.name).sort());
    delete payload.can_delete;
    refreshClicks = refreshClicks.slice(0, refreshesBefore);
    await next(payload);
    check("everything is back for the next checks", [order(lora), bulkEl()], [loraBefore, null]);

    // A group that disappears (model deleted, pane refreshed) must not
    // leave an invisible filter behind that hides everything.
    chip(lora, "flux").click();
    await settle();
    check("flux only", visible(lora), "f_flux");
    find("f_flux").remove();
    observerCallback(pendingRecords.splice(0));
    await settle();
    check("a vanished group drops out of the selection", visible(lora), order(lora));
    makeCard(lora, "f_flux", "flux", undefined);
    observerCallback(pendingRecords.splice(0));
    await settle();

    // Switching checkpoint / mode.
    await next(Object.assign({}, base, {matches: ["illustrious", "noobai", "sdxl", "pony"], civitai_revision: 0}));
    check("switch to an illustrious checkpoint: full matches return to host order",
        order(lora), "a_pony b_illu c_pony d_illu e_sdxl g_plain h_unknown f_flux");
    await next(Object.assign({}, base, {matches: null, civitai_revision: 0}));
    check("family mode: nothing lightly dimmed", [look("b_illu"), look("a_pony"), look("f_flux")], ["", "", "dim"]);

    await next(pony);
    hostSort(lora, ["h_unknown", "g_plain", "f_flux", "e_sdxl", "d_illu", "c_pony", "b_illu", "a_pony"]);
    await settle();
    check("host re-sort is adopted as the new order inside each group",
        order(lora), "h_unknown g_plain e_sdxl c_pony a_pony d_illu b_illu f_flux");

    // No selected architecture: no dimming, no switches, host order.
    await next(Object.assign({}, base, {arch: null, matches: null, civitai_revision: 0}));
    check("no current architecture: nothing dimmed, host order restored",
        [look("f_flux"), look("b_illu"), order(lora)], ["", "", "h_unknown g_plain f_flux e_sdxl d_illu c_pony b_illu a_pony"]);
    check("no current architecture: chips only", chips(lora).indexOf("Hide"), -1);
    // The preset dropdown shows a preset's name. Comparing cards with that
    // text would dim every one of them.
    const presetName = new FakeElement("div");
    presetName.id = "forge_ui_preset";
    presetName.appendChild(new FakeElement("input"));
    presetName.children[0].value = "SDXL";
    root.appendChild(presetName);
    await next(Object.assign({}, base, {arch: null, matches: null, civitai_revision: 0, preset_arch: "xl"}));
    check("no current architecture: falls back to the preset's architecture, not its name",
        [look("f_flux"), look("b_illu"), look("a_pony")], ["dim", "", ""]);
    await next(Object.assign({}, base, {arch: null, matches: null, civitai_revision: 0, preset_arch: null}));
    check("...and to nothing when that is unknown too", [look("f_flux"), look("a_pony")], ["", ""]);
    presetName.remove();

    // Progress line.
    await next(Object.assign({}, pony, {scan_complete: false}));
    check("scan running: status says so", status(lora), "Scanning models…");
    await next(Object.assign({}, pony, {civitai_complete: false, civitai_status: "running", civitai_done: 320, civitai_total: 1609}));
    check("lookup running: progress with percent", status(lora), "Civitai lookup: 320 / 1609 (19%)");
    check("...on the checkpoint pane too", status(checkpoints), "Civitai lookup: 320 / 1609 (19%)");
    const globalValue = function () { return quicksettings.querySelector(".model-filter-global-value").textContent; };
    const globalFill = function () { return quicksettings.querySelector(".model-filter-global-fill").style.width; };
    check("...and in the box next to the checkpoint dropdown",
        [quicksettings.querySelector(".model-filter-global-label").textContent, globalValue(), globalFill()],
        ["Model Filter", "Civitai lookup: 320 / 1609 (19%)", "19%"]);
    await next(Object.assign({}, pony, {scan_complete: false}));
    check("the box says when models are being scanned", globalValue(), "Scanning models\u2026");
    check("...without a bar that is full from the last lookup", globalFill(), "0%");
    await next(pony);
    check("no box when the lookup is complete", globalBox(), null);
    for (const change of [{civitai_status: "off"}, {civitai_status: "idle"}, {notice: "Presets written: 3 set"}]) {
        await next(Object.assign({}, pony, change));
        check("...nor with " + JSON.stringify(change), globalBox(), null);
    }
    await next(Object.assign({}, pony, {civitai_status: "stopped", civitai_done: 400, civitai_total: 1609}));
    check("the box is back, and says where, when a lookup stopped early", [globalValue(), globalFill()], ["Civitai lookup stopped at 400 / 1609", "24%"]);
    await next(Object.assign({}, pony, {civitai_complete: false, civitai_status: "stopped", civitai_done: 400, civitai_total: 1609}));
    check("lookup stopped early: says where", status(lora), "Civitai lookup stopped at 400 / 1609");
    await next(pony);
    check("lookup done: status line is empty", status(lora), "");
    await next(Object.assign({}, pony, {civitai_status: "off"}));
    check("lookup off: status line is empty", status(lora), "");
    await next(Object.assign({}, pony, {notice: "Presets written: 3 set, 1 already set"}));
    check("a result notice is shown when nothing is running", status(lora), "Presets written: 3 set, 1 already set");
    await next(Object.assign({}, pony, {notice: "Presets written: 3 set, 1 already set",
        civitai_complete: false, civitai_status: "running", civitai_done: 5, civitai_total: 10}));
    check("...but running work takes precedence", status(lora), "Civitai lookup: 5 / 10 (50%)");
    await next(pony);

    // Refresh on new lookup results.
    refreshClicks = [];
    await next(Object.assign({}, pony, {civitai_revision: 1}));
    // One press per tab: the host's handler rebuilds every pane of the tab.
    check("a new lookup revision rebuilds the cards once on each tab",
        refreshClicks.slice().sort(), ["img2img_lora", "txt2img_lora"]);
    await next(Object.assign({}, pony, {civitai_revision: 1}));
    check("an unchanged revision does not refresh again", refreshClicks.length, 2);

    // The UI preset following the selected checkpoint (opt-in).
    // Same revision as the poll before, so only the preset logic is exercised.
    const current = Object.assign({}, pony, {civitai_revision: 1, preset_arch: "xl"});
    let presetClicks = 0;
    const presetButton = new FakeElement("button");
    presetButton.id = "model_filter_preset_apply";
    presetButton.addEventListener("click", function () { presetClicks++; });
    root.appendChild(presetButton);

    await next(Object.assign({}, current, {arch: "flux"}));
    check("preset switch is off by default", presetClicks, 0);
    opts.model_filter_auto_preset_switch = true;
    await next(Object.assign({}, current, {arch: "flux"}));
    check("a checkpoint of another architecture asks for a preset switch", presetClicks, 1);
    await next(Object.assign({}, current, {arch: "flux"}));
    check("...once, not on every poll", presetClicks, 1);
    await next(Object.assign({}, current, {arch: "flux", preset_arch: "flux"}));
    check("no request once preset and checkpoint agree", presetClicks, 1);
    await next(Object.assign({}, current, {preset_arch: "flux"}));
    check("a later mismatch asks again", presetClicks, 2);
    await next(Object.assign({}, current, {arch: null}));
    check("no request while the architecture is unknown", presetClicks, 2);
    opts.model_filter_auto_preset_switch = false;
    presetButton.remove();

    // Old server.
    await next({arch: "flux", scan_complete: true});
    check("a server without the new keys: architecture-only dimming",
        [look("f_flux"), look("a_pony"), look("h_unknown")], ["", "dim", ""]);
    check("a server without the new keys: no refresh", refreshClicks.length, 2);

    // One card replaced in place by the host (metadata edit).
    await next(pony);
    const at = lora.children.findIndex((card) => card.name === "a_pony");
    find("a_pony").remove();
    const replaced = makeCard(lora, "a_pony", "xl", "illustrious");
    lora.insertBefore(replaced, lora.children[at]);
    observerCallback(pendingRecords.splice(0));
    await settle();
    check("a card the host replaced is badged and dimmed anew", [badge("a_pony"), look("a_pony")], ["illustrious", "related"]);

    // Master switch off: everything this script added goes away.
    chip(lora, "pony").click();
    await settle();
    await next(running);
    const boxBefore = Boolean(globalBox());
    opts.model_filter_enabled = false;
    await next(running);
    check("a box is there to be removed", boxBefore, true);
    check("disabled: no bar, no badges, no popup, no global status, nothing dimmed or hidden",
        [bar(lora), badge("a_pony"), root.querySelector(".model-filter-popup"),
            quicksettings.querySelector("#model-filter-global-status"), look("f_flux"), visible(lora)],
        [null, null, null, null, "", order(lora)]);
    opts.model_filter_enabled = true;
    await next(pony);
    check("enabled again: everything comes back", [Boolean(bar(lora)), badge("c_pony"), look("f_flux")], [true, "pony", "dim"]);

    // Sorting by folder, on a pane of its own.
    const styles = makePane("img2img_lora");
    const inFolder = function (folder, name, arch, sub) {
        const card = makeCard(styles, name, arch, sub);
        card.attrs["data-sort-dir"] = folder ? folder.toUpperCase() : "Lora";
        card.attrs["data-sort-folder"] = "d:\nlora" + (folder ? "\n" + folder.replace("/", "\n") : "") + "\t" + name + "\t.safetensors";
        return card;
    };
    // In the order of the host's "path" sort, which mixes a folder's own
    // models with those of its subfolders.
    inFolder("mix", "a1", "xl", "pony");
    inFolder("mix/old", "a2", "xl", "illustrious");
    inFolder("mix", "z3", "flux");
    inFolder("only", "b4", "flux");
    inFolder("pony", "c5", "flux");
    inFolder("pony", "c6", "xl", "pony");
    const hostOrder = styles.children.map((c) => c.name);
    // The host's folder buttons. The last folder is empty.
    const dirs = new FakeElement("div");
    dirs.className = "extra-network-dirs";
    styles.parentNode.insertBefore(dirs, styles);
    ["all", "Mix\\", "Mix\\Old\\", "Only\\", "Pony\\", "Pon"].forEach(function (text) {
        const b = new FakeElement("button");
        b.className = "lg" + (text === "all" ? " search-all" : "");
        b.textContent = "\n        " + text + "\n        ";
        dirs.appendChild(b);
    });
    const dirButtons = () => dirs.children.filter((b) => !b.classes.has("model-filter-hidden")).map((b) => b.textContent.trim()).join(" ");
    const allDirs = "all Mix\\ Mix\\Old\\ Only\\ Pony\\ Pon";
    const controls = new FakeElement("div");
    controls.id = "img2img_lora_controls";
    root.appendChild(controls);
    ["default", "name"].forEach(function (key) {
        const b = new FakeElement("div");
        b.id = "img2img_lora_extra_sort_" + (key === "name" ? "name" : "path");
        b.className = "extra-network-control--sort" + (key === "default" ? " extra-network-control--enabled" : "");
        b.dataset.sortkey = key;
        b.addEventListener("click", function (event) { sandbox.extraNetworksControlSortOnClick(event, "img2img", "lora"); });
        controls.appendChild(b);
    });
    const direction = new FakeElement("div");
    direction.id = "img2img_lora_extra_sort_dir";
    direction.dataset.sortdir = "Ascending";
    controls.appendChild(direction);
    const sortButtons = function () { return controls.children.filter((c) => c.dataset.sortkey).map((c) => c.dataset.sortkey).join(" "); };
    const activeSort = function () { return controls.children.filter((c) => c.classes.has("extra-network-control--enabled")).map((c) => c.dataset.sortkey).join(" "); };
    const sortBy = async function (key) { controls.children.find((c) => c.dataset.sortkey === key).click(); await settle(); await settle(); };
    const hostSorts = function () {
        const key = activeSort();
        const value = (c) => key === "default" ? hostOrder.indexOf(c.name) : key === "name" ? c.name : c.attrs["data-sort-folder"];
        const names = styles.children.filter((c) => c.name).sort((a, b) => value(a) < value(b) ? -1 : value(a) > value(b) ? 1 : 0).map((c) => c.name);
        if (direction.dataset.sortdir === "Descending") names.reverse();
        hostSort(styles, names);
    };
    const switched = Object.assign({}, pony, {options: {dim: true, last: true, hide: false, mode: "Mixed"}});
    const kept = Object.assign({}, switched, {options: Object.assign({}, switched.options, {last: false})});

    await next(switched);
    check("no folder sort before the host has set up its own", sortButtons(), "default name");
    sandbox.extraNetworksApplySort.img2img_lora = hostSorts;
    hostSorts();
    await settle();
    check("a folder button joins the host's sort buttons, not active", [sortButtons(), activeSort()], ["default folder name", "default"]);
    check("other sorts: what does not fit comes last, whatever its folder", order(styles), "a1 c6 a2 z3 b4 c5");
    chip(styles, "__all__").click();  // still selected from the checks above
    await sortBy("folder");
    check("by folder: folders stay whole, those with something that fits first, the rest last in each",
        order(styles), "a1 z3 c6 c5 a2 b4");
    // Headings, closing and opening.
    const headings = () => styles.children.filter((c) => c.classes.has("model-filter-folder") && !c.classes.has("model-filter-hidden"));
    const layout = () => styles.children.filter((c) => !["hidden", "model-filter-hidden", "model-filter-collapsed"].some((n) => c.classes.has(n)))
        .map((c) => c.name || "[" + c.textContent + "]").join(" ");
    const heading = (text) => headings().find((h) => h.textContent.indexOf(text) !== -1);
    const foldersRow = () => styles.closest(".extra-network-pane").querySelector(".model-filter-folders");
    const rowButton = (text) => foldersRow().querySelectorAll("button").find((b) => b.textContent === text);
    const stylesChip = (group) => chip(styles, group);
    check("each folder has a heading with its number of cards", layout(),
        "[\u25be MIX (2)] a1 z3 [\u25be PONY (2)] c6 c5 [\u25be MIX/OLD (1)] a2 [\u25be ONLY (1)] b4");
    check("the folder buttons are in the row with the other switches, above the chips",
        [foldersRow().children[0].textContent, foldersRow().parentNode === row(styles), bar(styles).children[0] === row(styles)],
        ["Folders (4):", true, true]);
    const written = pendingRecords.length;
    const sameHeading = heading("PONY");
    await next(switched);
    check("a poll that changes nothing leaves the headings alone", [pendingRecords.length, heading("PONY") === sameHeading], [written, true]);
    heading("PONY").click();
    check("a click closes a folder at once", layout(),
        "[\u25be MIX (2)] a1 z3 [\u25b8 PONY (2)] [\u25be MIX/OLD (1)] a2 [\u25be ONLY (1)] b4");
    check("...which is remembered", JSON.parse(store["model-filter-collapsed"]), {lora_cards: {"d:\nlora\npony": true}});
    hostSorts();
    await settle();
    check("...and survives the host rebuilding the list", heading("PONY").textContent, "\u25b8 PONY (2)");
    stylesChip("pony").click();
    await settle();
    check("headings count what the chips leave, and go when nothing is left", layout(), "[\u25be MIX (1)] a1 [\u25b8 PONY (1)]");
    check("folder buttons: only those that still show something, closed or not", dirButtons(), "all Mix\\ Pony\\");
    stylesChip("illustrious").click();
    stylesChip("pony").click();
    await settle();
    check("...in a subfolder counts for the folder above it", dirButtons(), "all Mix\\ Mix\\Old\\");
    let writes = 0;
    const append = styles.appendChild;
    styles.appendChild = function (el) { writes++; return append.call(this, el); };
    stylesChip("__all__").click();
    await settle();
    delete styles.appendChild;
    check("chips do not rewrite a list whose order stays", writes, 0);
    check("nothing filtered: every folder button is back", dirButtons(), allDirs);

    // The host's search box: it hides cards and tells nobody.
    const search = new FakeElement("input");
    search.id = "img2img_lora_extra_search";
    search.value = "";
    root.appendChild(search);
    const searchFor = function (text, names) {
        search.value = text;
        styles.children.filter((c) => c.name).forEach((c) => c.classList.toggle("hidden", names.indexOf(c.name) === -1));
        fire(documentListeners, "input", {target: search});
    };
    searchFor("c", ["c5"]);
    check("a search opens folders, so that no result is missed", layout(), "[\u25be PONY (1)] c5");
    check("...and leaves no folder button without the text in its name", dirButtons(), "all");
    searchFor("PON", ["c5", "c6"]);
    check("...only those that have it and show something", dirButtons(), "all Pony\\");
    searchFor("mix\\", ["a1", "z3", "a2"]);
    check("...a click on one of them, which searches for its name, keeps its subfolders", dirButtons(), "all Mix\\ Mix\\Old\\");
    searchFor("old mix", ["a2"]);
    check("...several words in any order, as the host searches", dirButtons(), "all Mix\\Old\\");
    searchFor("c", ["c5"]);
    heading("PONY").click();
    check("...closing one is possible", layout(), "[\u25b8 PONY (1)]");
    searchFor("c6", ["c6"]);
    check("...for that search", layout(), "[\u25be PONY (1)] c6");
    searchFor("", hostOrder);
    check("...and afterwards all is as before", layout(),
        "[\u25be MIX (2)] a1 z3 [\u25b8 PONY (2)] [\u25be MIX/OLD (1)] a2 [\u25be ONLY (1)] b4");
    check("...the folder buttons too", dirButtons(), allDirs);
    rowButton("Close all").click();
    check("Close all", layout(), "[\u25b8 MIX (2)] [\u25b8 PONY (2)] [\u25b8 MIX/OLD (1)] [\u25b8 ONLY (1)]");
    await sortBy("name");
    check("another sort: no headings, nothing closed", [layout(), foldersRow()], ["a1 c6 a2 b4 c5 z3", null]);
    await sortBy("folder");
    check("...back by folder: as it was", layout(), "[\u25b8 MIX (2)] [\u25b8 PONY (2)] [\u25b8 MIX/OLD (1)] [\u25b8 ONLY (1)]");
    rowButton("Open all").click();
    check("Open all", layout(), "[\u25be MIX (2)] a1 z3 [\u25be PONY (2)] c6 c5 [\u25be MIX/OLD (1)] a2 [\u25be ONLY (1)] b4");
    styles.rect = {left: 0, top: 100, width: 100, height: 500};
    styles.scrollTop = 900;
    heading("PONY").rect = {left: 0, top: -300, width: 100, height: 20};
    heading("PONY").click();
    check("closing a folder scrolled past its start goes back to it", styles.scrollTop, 500);
    heading("PONY").rect = {left: 0, top: 200, width: 100, height: 20};
    heading("PONY").click();
    check("...and otherwise does not scroll", styles.scrollTop, 500);

    await next(Object.assign({}, kept, {arch: null, preset_arch: null}));
    check("without anything to compare with, as for checkpoints, only the folder buttons are there",
        [row(styles).children.length, row(styles).children[0] === foldersRow()], [1, true]);
    await next(kept);
    check("a changed option leaves the switches above the chips, folder buttons last",
        [bar(styles).children[0] === row(styles), row(styles).children.slice(-1)[0] === foldersRow()], [true, true]);
    check("...without Move down simply folder by folder", order(styles), "a1 z3 a2 b4 c5 c6");
    direction.dataset.sortdir = "Descending";
    hostSorts();
    await settle();
    check("...and backwards", order(styles), "c6 c5 b4 a2 z3 a1");
    direction.dataset.sortdir = "Ascending";
    hostSorts();
    await settle();
    // The new sort can be the very order already on the page, there because
    // of Move down. It must be adopted all the same.
    await next(switched);
    await sortBy("name");
    const byLevel = order(styles);
    const pathOrder = hostOrder.splice(0, hostOrder.length, ...byLevel.split(" "));
    await sortBy("default");
    await next(kept);
    check("a sort that changes nothing on the page still counts", [byLevel, order(styles)], ["a1 c6 a2 b4 c5 z3", "a1 c6 a2 b4 c5 z3"]);
    hostOrder.splice(0, hostOrder.length, ...pathOrder);
    await sortBy("name");
    await sortBy("folder");
    const shown = order(styles);
    styles.children.filter((c) => /^[cz]/.test(c.name)).forEach((c) => c.remove());
    observerCallback(pendingRecords.splice(0));
    await settle();
    await sortBy("name");
    check("changing to another sort gives that sort", [shown, order(styles)], ["a1 z3 a2 b4 c5 c6", "a1 a2 b4"]);
    await sortBy("folder");
    check("the choice is remembered", JSON.parse(store["model-filter-sort"]).img2img_lora, true);

    // The host rebuilds its controls (page load): the choice comes back.
    controls.querySelector(".model-filter-sort-folder").remove();
    controls.children[0].classes.add("extra-network-control--enabled");
    hostSort(styles, ["b4", "a2", "a1"]);
    await settle();
    await settle();
    check("...and applied to new buttons", [sortButtons(), activeSort(), order(styles)], ["default folder name", "folder", "a1 a2 b4"]);
    heading("MIX").click();
    searchFor("mix", ["a1"]);
    check("a search again leaves only some folder buttons", dirButtons(), "all Mix\\");
    opts.model_filter_enabled = false;
    await next(kept);
    check("disabled: the folder buttons are the host's again", dirButtons(), allDirs);
    searchFor("only", ["b4"]);
    const whileOff = dirButtons();
    searchFor("", hostOrder);
    check("...and nothing reacts to a search any more", [whileOff, dirButtons(), styles.querySelector(".model-filter-collapsed")], [allDirs, allDirs, null]);
    check("disabled: the button is gone and the host's default sort active", [sortButtons(), activeSort()], ["default name", "default"]);
    check("...and the headings", [styles.querySelector(".model-filter-folder"), styles.querySelector(".model-filter-collapsed")], [null, null]);
    opts.model_filter_enabled = true;
    await next(kept);
    await settle();
    check("...enabled again: back as it was", [sortButtons(), activeSort()], ["default folder name", "folder"]);
    await sortBy("name");
    check("another sort is remembered too", JSON.parse(store["model-filter-sort"]).img2img_lora, false);

    console.log(failed ? "\n" + failed + " check(s) failed" : "\nall checks passed");
    process.exit(failed ? 1 : 0);
})().catch(function (err) {
    console.error(err);
    process.exit(1);
});
