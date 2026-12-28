(function () {
    "use strict";

    // Dims and sorts LoRA cards whose `data-sort-arch` does not
    // match the architecture of the currently selected checkpoint
    // (GET /sd-forge-model-filter/state). Hides nothing unless
    // the user asks for it, with a chip or the Hide switch.
    //
    // Everything in here is best-effort: if the endpoint is missing, the
    // attribute is absent, or any option is undefined, this must render
    // as if the extension were not installed. Every entry point below is
    // wrapped so a thrown error here can never break the host's LoRA pane.

    // Relative, matching the host's own convention for its FastAPI routes
    // (e.g. javascript/ui.js's "./internal/ping",
    // javascript/extraNetworks.js's "./sd_extra_networks/metadata") rather
    // than an absolute "/..." path. Behind a reverse proxy serving the
    // WebUI under a --subpath, an absolute path would silently miss the
    // mount point and this would fall back to stock, unfiltered behaviour
    // with no visible error.
    const ENDPOINT = "./sd-forge-model-filter/state";
    const INFO_ENDPOINT = "./sd-forge-model-filter/info";
    const OVERRIDE_ENDPOINT = "./sd-forge-model-filter/override";
    const OPTIONS_ENDPOINT = "./sd-forge-model-filter/options";
    const DELETE_ENDPOINT = "./sd-forge-model-filter/delete";
    const DELETE_PLAN_ENDPOINT = "./sd-forge-model-filter/delete-plan";
    const DELETE_MANY_ENDPOINT = "./sd-forge-model-filter/delete-many";
    const DELETE_FINISH_ENDPOINT = "./sd-forge-model-filter/delete-finish";
    const BULK_CLASS = "model-filter-bulk";
    // Models per request: small enough to show progress and to stop.
    const BULK_BATCH = 10;
    // The button that really deletes does nothing at first: the second half
    // of a double click on "Delete…" must not be able to confirm it.
    const CONFIRM_DELAY_MS = 600;
    const POLL_MS = 3000;
    const UNKNOWN_ARCH = "unknown";
    const CARD_CONTAINER_SELECTOR = ".extra-network-cards";
    const DIM_CLASS = "model-filter-dim";
    // Same architecture as the selected checkpoint, but a sub-family the
    // compatibility table does not list as a full match for it (e.g. an
    // Illustrious LoRA under a Pony checkpoint): lightly dimmed and sorted
    // between the full matches and the other architectures.
    const RELATED_CLASS = "model-filter-related";
    // Set by the filter chips: the user asked not to see this card right
    // now. Separate from the host's own "hidden" class (its search box),
    // so the two compose instead of overwriting each other.
    const HIDDEN_CLASS = "model-filter-hidden";
    const BADGE_CLASS = "model-filter-badge";
    const BAR_CLASS = "model-filter-bar";
    const CHIP_CLASS = "model-filter-chip";
    const CHIP_ACTIVE_CLASS = "model-filter-chip-active";
    const STATUS_CLASS = "model-filter-status";
    const POPUP_CLASS = "model-filter-popup";
    const GLOBAL_STATUS_ID = "model-filter-global-status";
    const CHIP_ALL = "__all__";
    // Prefix of the chips that stand for a whole architecture.
    const CHIP_ARCH = "arch:";
    // Architectures that have sub-families (subfamily.SPLIT_ARCHS on the
    // server). A card of one of these without
    // a sub-family is labelled "xl ?" rather than "xl", so it does not
    // read as a sub-family of its own next to "sdxl" -- likewise "flux ?"
    // next to "flux1". An architecture with no sub-families at all
    // ("anima") is simply shown by its name.
    const SPLIT_ARCHS = ["xl", "sd", "flux"];
    // Sub-family sources that are guesses, marked "~" on the badge.
    const GUESS_SOURCES = ["metadata", "filename"];
    const SOURCE_TEXT = {
        manual: "set by you",
        civitai: "from Civitai",
        metadata: "guessed from the checkpoint it was trained on",
        filename: "guessed from the file name",
    };
    const OPTIONS_CLASS = "model-filter-options";
    // The switches above the chips: what to do with LoRAs that do not fit
    // the selected checkpoint. Stored by the server with its settings.
    const UNFIT_SWITCHES = [
        ["dim", "Dim", "Show LoRAs that do not fit the selected checkpoint faded"],
        ["last", "Move down", "List LoRAs that do not fit the selected checkpoint after the others"],
        ["hide", "Hide", "Do not show LoRAs that do not fit the selected checkpoint. "
            + "Types you select above are always shown"],
    ];
    const MODES = [
        ["Strict", "Only LoRAs of the checkpoint's own sub-family fit"],
        ["Mixed", "Sub-families listed in the compatibility table fit as well (Settings \u2192 Model Filter)"],
        ["Family", "Ignore sub-families: every LoRA of the same architecture fits"],
    ];
    const STORAGE_KEY = "model-filter-selection";
    // "Sort by folder", added to the host's own sort buttons. The host does
    // the sorting; it only needs a button naming the data-sort-... attribute
    // to go by, which the server adds to the cards (lib_model_filter/patches.py).
    const SORT_CLASS = "model-filter-sort-folder";
    const SORT_KEY = "folder";
    const SORT_STORAGE_KEY = "model-filter-sort";
    // Sorted by folder, every folder gets a heading that opens and closes it.
    const HEADER_CLASS = "model-filter-folder";
    const HEADER_CLOSED_CLASS = "model-filter-folder-closed";
    const COLLAPSED_CLASS = "model-filter-collapsed";
    const FOLDERS_CLASS = "model-filter-folders";
    const COLLAPSED_STORAGE_KEY = "model-filter-collapsed";
    // What "Move down" moves is also labelled: next to a dark or busy
    // preview, dimming alone is hard to make out. The text is in style.css.
    const PARTLY_CLASS = "model-filter-fits-partly";
    const UNFIT_CLASS = "model-filter-fits-not";
    const HOST_SORT_CLASS = "extra-network-control--sort";
    const HOST_ENABLED_CLASS = "extra-network-control--enabled";
    // Panes that hold models. Only these get a bar; only LoRA panes are
    // dimmed and reordered, because "compatible with the selected
    // checkpoint" means nothing for the list you pick the checkpoint from.
    const MODEL_PANE_RE = /_(lora|checkpoints)_cards$/;
    const LORA_PANE_RE = /_lora_cards$/;
    // The host's own hidden per-tab refresh control that its visible
    // "Refresh" button (and our own false -> true scan_complete handling
    // below) both drive -- see extraNetworksRefreshSingleCard-adjacent code
    // in the host's javascript/extraNetworks.js, and modules/ui_extra_
    // networks.py's create_ui, which builds one such button per tabname for
    // every extra-networks page, elem_id
    // "{tabname}_{page.extra_networks_tabname}_extra_refresh_internal". The
    // LoRA page's extra_networks_tabname is "lora" (ExtraNetworksPage sets
    // it from the page title, lower-cased), and only txt2img and img2img
    // build an extra-networks pane at all (modules/ui.py).
    const REFRESH_TABS = ["txt2img", "img2img"];

    let currentArch = null;
    // Sub-families that fully match the selected checkpoint, as computed
    // by the server (lib_model_filter/state.py): an array, or null when
    // there is no split to apply -- lookup disabled, checkpoint's own
    // sub-family unknown, or "Family" mode. null means every card of the
    // right architecture is a full match, i.e. the pre-sub-family
    // behaviour.
    let currentMatches = null;
    // The last state payload, for the progress line.
    let lastPayload = null;
    // Chip selection per kind of pane ("lora_cards", "checkpoints_cards"),
    // shared between txt2img and img2img: {groups: {name: true}}.
    let selections = {};
    // {dim, last, hide, mode} as the server reports them. A server without
    // them behaves as it always did: dimmed and sorted, nothing hidden.
    const DEFAULT_OPTIONS = {dim: true, last: true, hide: false};
    let options = DEFAULT_OPTIONS;
    // Counts the user's changes, so that a poll sent before a change
    // cannot undo it on the page when its answer arrives after it.
    let optionsVersion = 0;
    let optionsPending = 0;
    // Until December 2026 "hide" was a chip kept in this browser.
    let legacyHide = false;
    // Panes ("txt2img_lora") sorted by folder, remembered in the browser.
    let folderSorted = {};
    // Closed folders per kind of pane, like the selections above:
    // {lora_cards: {folder: true}}, remembered in the browser.
    let collapsed = {};
    let observer = null;
    const observedContainers = new WeakSet();
    // Containers whose card order was last written by the host (its sort,
    // or a rebuild), not by us. See rememberHostOrder below.
    const hostTouched = new WeakSet();
    // null = no poll has landed yet; a genuine false -> true transition is
    // only ever detected between two *observed* polls, so the very first
    // poll (however it reads) never fires a refresh on its own -- avoiding
    // a redundant refresh on a warm start where the scan is already done
    // by the time the first poll lands.
    let previousScanComplete = null;
    // Last civitai_revision seen; null until a poll reports one.
    let previousCivitaiRevision = null;
    // "arch|preset" of the last preset switch asked for, so a mismatch the
    // server declines (or is still working on) is not asked about again
    // on every poll.
    let lastPresetRequest = "";

    // --- which architecture to compare with ------------------------------
    //
    // The server (lib_model_filter/state.py) reports the selected
    // checkpoint's architecture as `arch`, or null when there is none to
    // report; the active UI preset's architecture then stands in for it.
    // That one comes from the server too (`preset_arch`). Do not read the
    // preset dropdown (#forge_ui_preset) for it: since host 2.3x it shows
    // the preset's *name* ("SDXL", or whatever the user called it), and
    // comparing cards with a name dims every one of them.
    function presetArch(payload) {
        return (payload && payload.preset_arch) || null;
    }

    function resolveArch(payload) {
        // Treat a reported "unknown" exactly like a missing/null arch: the
        // server (lib_model_filter/state.py) already normalises its own
        // "unknown" sentinel to null before this ever reaches the wire, but
        // guarding for the literal string here too means a future server
        // that forgets that normalisation can't make every known-arch card
        // dim itself against a bogus "current architecture".
        if (payload && payload.arch && payload.arch !== UNKNOWN_ARCH) return payload.arch;
        return presetArch(payload);
    }

    // --- dimming + reordering -------------------------------------------

    function ensureObserved(container) {
        if (!observer || observedContainers.has(container)) return;
        observedContainers.add(container);
        observer.observe(container, {childList: true});
    }

    function filterEnabled() {
        // Undefined `opts` (script loaded before options are available) or
        // an undefined option (setting not registered, e.g. an old host
        // that hasn't loaded scripts/model_filter.py) both mean: behave as
        // if the feature were off, i.e. stock appearance. Require the
        // option to be explicitly `true` (its registered default in
        // scripts/model_filter.py) rather than merely "not false", so an
        // undefined option -- which is `!== false` -- does not enable it.
        return typeof opts !== "undefined" && opts.model_filter_enabled === true;
    }

    // Undo everything this script puts on the page: used when the master
    // switch is off, so the panes look exactly as without the extension.
    function clearAll() {
        const app = gradioApp();
        app.querySelectorAll(
            [DIM_CLASS, RELATED_CLASS, HIDDEN_CLASS, COLLAPSED_CLASS, PARTLY_CLASS, UNFIT_CLASS].map(function (name) {
                return "div.card." + name;
            }).join(", ")
        ).forEach(function (card) {
            [DIM_CLASS, RELATED_CLASS, HIDDEN_CLASS, COLLAPSED_CLASS, PARTLY_CLASS, UNFIT_CLASS].forEach(function (name) {
                card.classList.remove(name);
            });
        });
        app.querySelectorAll(
            "." + BAR_CLASS + ", ." + BADGE_CLASS + ", ." + POPUP_CLASS + ", ." + BULK_CLASS + ", ." + HEADER_CLASS + ", #" + GLOBAL_STATUS_ID
        ).forEach(function (el) {
            el.remove();
        });
        removeSortButtons();
        app.querySelectorAll(CARD_CONTAINER_SELECTOR).forEach(function (container) {
            removeHeadings(container);
            folderButtons(container).forEach(function (el) {
                el.classList.remove(HIDDEN_CLASS);
            });
            container.modelFilterDirs = null;
        });
        closePopup();
        bulkBars = {};
    }

    function setOpacityVar(name, opacity) {
        if (typeof opacity === "number" && !isNaN(opacity)) {
            // Clamped to the same [0.1, 1] range the settings' own sliders
            // enforce in the UI (scripts/model_filter.py), so a value set
            // through the API or edited directly into config.json can never
            // make a dimmed card fully invisible (opacity 0) until the user
            // happens to hover it.
            const clamped = Math.min(1, Math.max(0.1, opacity));
            document.documentElement.style.setProperty(name, String(clamped));
        }
    }

    function applyOpacity() {
        if (typeof opts === "undefined") return;
        setOpacityVar("--model-filter-dim-opacity", opts.model_filter_dim_opacity);
        setOpacityVar("--model-filter-related-opacity", opts.model_filter_related_opacity);
    }

    // --- keeping the host's own order inside each group --------------------
    //
    // Grouping must be stable relative to the order the *host* gave the
    // cards (name, date, ... whatever sort is active), not relative to
    // whatever is in the DOM right now. With only two groups the
    // difference never showed for same-architecture cards, but with three
    // it does: under a Pony checkpoint the Illustrious cards are moved
    // behind the Pony ones, and after switching to an Illustrious
    // checkpoint they would stay there -- all undimmed, but no longer in
    // name order -- because the host only re-sorts when its sort key
    // changes.
    //
    // So each card remembers its position in the host's order. That order
    // is re-read from the DOM whenever the host has rewritten a container
    // since we last did (hostTouched, fed by the MutationObserver; our own
    // writes are discarded from the observer's queue right after we make
    // them), or when a card without a remembered position turns up.
    // Otherwise the remembered order is what gets partitioned.
    function noteHostMutations(records) {
        (records || []).forEach(function (record) {
            hostTouched.add(record.target);
        });
    }

    function restamp(cards) {
        cards.forEach(function (card, index) {
            card.modelFilterOrder = index;
        });
    }

    // True when the cards still stand in the order we last left them in,
    // allowing for some having been removed since.
    function sameAsLastWritten(container, cards) {
        const last = container.modelFilterLastOrder;
        if (!last) return false;
        const present = new Set(cards);
        const survivors = last.filter(function (card) {
            return present.has(card);
        });
        if (survivors.length !== cards.length) return false;
        return survivors.every(function (card, index) {
            return card === cards[index];
        });
    }

    // Returns the cards in the host's order, updating what each card
    // remembers first. Three situations:
    //
    //  - No card has a remembered position (first sight of this pane, or
    //    the host rebuilt it): the DOM order is the host's order.
    //  - Every card has one. If the host has written to the container
    //    since we last did and the order is no longer the one we left,
    //    the host re-sorted: adopt the DOM order. Otherwise (no host
    //    write, or one that only removed cards) keep what is remembered.
    //  - Some do and some do not: the host swapped individual cards in
    //    place -- it does that after a metadata edit -- inside a pane we
    //    have already grouped. The DOM order is then *our* order, so
    //    re-reading it would lose the host's. Keep the remembered
    //    positions and slot each new card in next to its neighbour.
    // A sort button clicked since the last pass also means that the DOM
    // order is the host's, even if it happens to be the one we left.
    function hostOrdered(container, cards, sortChanged) {
        const touched = hostTouched.has(container);
        hostTouched.delete(container);

        const stamped = cards.filter(function (card) {
            return typeof card.modelFilterOrder === "number";
        }).length;

        if (stamped === 0) {
            restamp(cards);
            return cards.slice();
        }
        if (stamped === cards.length) {
            if (sortChanged || (touched && !sameAsLastWritten(container, cards))) {
                restamp(cards);
                return cards.slice();
            }
        } else {
            cards.forEach(function (card, index) {
                if (typeof card.modelFilterOrder === "number") return;
                let neighbour = null;
                for (let i = index - 1; i >= 0 && neighbour === null; i--) {
                    if (typeof cards[i].modelFilterOrder === "number") neighbour = cards[i].modelFilterOrder + 0.5;
                }
                for (let i = index + 1; i < cards.length && neighbour === null; i++) {
                    if (typeof cards[i].modelFilterOrder === "number") neighbour = cards[i].modelFilterOrder - 0.5;
                }
                card.modelFilterOrder = neighbour === null ? index : neighbour;
            });
        }

        const ordered = cards.slice().sort(function (a, b) {
            return a.modelFilterOrder - b.modelFilterOrder;
        });
        // Back to whole numbers, so repeated half-steps never collide.
        restamp(ordered);
        return ordered;
    }

    // --- sorting by folder --------------------------------------------------

    // Adds the button where it is missing, and returns which of the sort
    // buttons is active ("folder Ascending"), or "" while unknown.
    function updateSort(container, cards) {
        const id = String(container.id || "").replace(/_cards$/, "");
        const names = /^(txt2img|img2img)_(.+)$/.exec(id);
        const byName = gradioApp().querySelector("#" + id + "_extra_sort_name");
        // The host sets its controls up some time after the page is loaded.
        if (!names || !byName || typeof extraNetworksApplySort === "undefined" || !extraNetworksApplySort[id]) return "";
        const controls = byName.parentNode;
        let sortButton = controls.querySelector("." + SORT_CLASS);
        if (!sortButton && cards.length && cards[0].hasAttribute("data-sort-folder")) {
            sortButton = document.createElement("div");
            sortButton.className = HOST_SORT_CLASS + " " + SORT_CLASS;
            sortButton.dataset.sortkey = SORT_KEY;
            sortButton.title = "Sort by folder, then by name";
            const icon = document.createElement("i");
            icon.className = "extra-network-control--icon extra-network-control--sort-icon";
            sortButton.appendChild(icon);
            sortButton.addEventListener("click", function (event) {
                extraNetworksControlSortOnClick(event, names[1], names[2]);
            });
            controls.insertBefore(sortButton, byName);
            if (folderSorted[id]) {
                sortButton.click();
                return "";  // the host sorts in a moment
            }
        }
        const active = controls.querySelector("." + HOST_SORT_CLASS + "." + HOST_ENABLED_CLASS);
        const key = active ? active.dataset.sortkey : "";
        if (sortButton && Boolean(folderSorted[id]) !== (key === SORT_KEY)) {
            folderSorted[id] = key === SORT_KEY;
            store(SORT_STORAGE_KEY, folderSorted);
        }
        const direction = gradioApp().querySelector("#" + id + "_extra_sort_dir");
        return key + " " + (direction ? direction.dataset.sortdir : "");
    }

    function removeSortButtons() {
        gradioApp().querySelectorAll("." + SORT_CLASS).forEach(function (sortButton) {
            const controls = sortButton.parentNode;
            const wasActive = sortButton.classList.contains(HOST_ENABLED_CLASS);
            sortButton.remove();
            // Back to the host's default, or nothing would be selected.
            const byPath = wasActive && controls.querySelector("." + HOST_SORT_CLASS);
            if (byPath) byPath.click();
        });
    }

    // The cards in the order to show them, from the host's order.
    // ``levels`` gives each card's cardLevel, or 0 for all when nothing is
    // to be moved down. Sorted by folder, a folder stays in one piece:
    // folders with something that fits come first, and what does not fit
    // comes last within its folder.
    function arrange(cards, levels, byFolder) {
        const folders = new Map();
        cards.forEach(function (card, index) {
            const key = byFolder ? folderOf(card) : "";
            if (!folders.has(key)) folders.set(key, [[], [], []]);
            folders.get(key)[levels[index]].push(card);
        });
        if (!byFolder) return [].concat(...(folders.get("") || []));
        const ranked = [[], [], []];
        folders.forEach(function (parts) {
            const best = parts.findIndex(function (part) {
                return part.length > 0;
            });
            ranked[best].push(...parts[0], ...parts[1], ...parts[2]);
        });
        return [].concat(...ranked);
    }

    // --- folder headings ----------------------------------------------------

    function folderOf(card) {
        return String(card.getAttribute("data-sort-folder")).split("\t")[0];
    }

    // The cards with a heading before each folder. container.modelFilterFolders
    // maps a folder to its heading and its cards.
    function withHeadings(container, cards) {
        const before = container.modelFilterFolders || new Map();
        const folders = container.modelFilterFolders = new Map();
        const nodes = [];
        cards.forEach(function (card) {
            const key = folderOf(card);
            if (!folders.has(key)) {
                const el = before.has(key) ? before.get(key).el : createHeading(container, key);
                const label = card.getAttribute("data-sort-dir") || key.split("\n").pop();
                folders.set(key, {el: el, label: label, cards: []});
                nodes.push(el);
            }
            folders.get(key).cards.push(card);
            nodes.push(card);
        });
        return nodes;
    }

    function createHeading(container, key) {
        const el = document.createElement("div");
        el.className = HEADER_CLASS;
        el.title = "Click to close or open this folder";
        el.addEventListener("click", function () {
            const closed = closedFolders(container);
            if (closed[key]) delete closed[key];
            else closed[key] = true;
            foldersChanged();
            keepInView(container, el);
        });
        return el;
    }

    // The heading of the folder being looked at sticks to the top of the
    // list. When that folder is closed, its place may be far above: go
    // there, instead of showing whatever moved up.
    function keepInView(container, el) {
        el.style.position = "static";
        const top = el.getBoundingClientRect().top - container.getBoundingClientRect().top;
        el.style.position = "";
        if (top < 0) container.scrollTop += top;
    }

    function searchText(container) {
        const search = gradioApp().querySelector("#" + String(container.id).replace(/_cards$/, "_extra_search"));
        return search && search.value ? search.value : "";
    }

    // While something is searched for, folders are open, so that no result
    // is overlooked. Closing one then only counts for that search.
    function closedFolders(container) {
        const text = searchText(container);
        if (!text) {
            const key = selectionKey(container);
            return collapsed[key] = collapsed[key] || {};
        }
        if (!container.modelFilterSearch || container.modelFilterSearch.text !== text) {
            container.modelFilterSearch = {text: text, closed: {}};
        }
        return container.modelFilterSearch.closed;
    }

    function foldersChanged() {
        store(COLLAPSED_STORAGE_KEY, collapsed);
        updateAllFolders();
    }

    function updateAllFolders() {
        gradioApp().querySelectorAll(CARD_CONTAINER_SELECTOR).forEach(updateFolders);
    }

    // Brings everything about folders up to date with what is shown. Also on
    // every poll: the host's search hides cards without anything else changing.
    function updateFolders(container) {
        updateHeadings(container);
        updateFolderButtons(container);
    }

    // Hidden by a chip, the "Hide" switch or the host's search; a card in a
    // closed folder is not.
    function isFilteredOut(card) {
        return card.classList.contains(HIDDEN_CLASS) || card.classList.contains("hidden");
    }

    // The host's folder buttons above the cards ("all", "Chars\\", ...).
    function folderButtons(container) {
        const pane = container.closest(".extra-network-pane");
        return pane ? Array.from(pane.querySelectorAll(".extra-network-dirs button")) : [];
    }

    function folderPath(text) {
        return String(text).trim().replace(/\\/g, "/").replace(/^\/+|\/+$/g, "").toLowerCase();
    }

    // The cards of each folder. Read once: this is needed on every poll.
    function rememberFolders(container, cards) {
        const dirs = container.modelFilterDirs = new Map();
        cards.forEach(function (card) {
            const dir = card.getAttribute("data-sort-dir");
            if (!dir) return;
            const path = folderPath(dir);
            if (!dirs.has(path)) dirs.set(path, []);
            dirs.get(path).push(card);
        });
    }

    // While something is filtered or searched for, only the folders that
    // still show a model, in them or in a subfolder, and whose name contains
    // what is searched for (each word of it, as the host searches).
    function updateFolderButtons(container) {
        const dirs = container.modelFilterDirs;
        if (!dirs || !dirs.size) return;
        const buttons = folderButtons(container);
        if (!buttons.length) return;
        const words = searchText(container).toLowerCase().split(" ");
        let filtering = words.join("") !== "";
        const shown = [];
        dirs.forEach(function (cards, path) {
            const left = cards.filter(function (card) {
                return !isFilteredOut(card);
            }).length;
            if (left) shown.push(path);
            if (left < cards.length) filtering = true;
        });
        buttons.forEach(function (el) {
            const name = el.textContent.toLowerCase();
            const path = folderPath(name);
            const keep = !filtering || el.classList.contains("search-all") || (words.every(function (word) {
                return name.indexOf(word) !== -1;
            }) && shown.some(function (dir) {
                return dir === path || dir.indexOf(path + "/") === 0;
            }));
            el.classList.toggle(HIDDEN_CLASS, !keep);
        });
    }

    function updateHeadings(container) {
        const folders = container.modelFilterFolders;
        if (!folders) return;
        const closed = closedFolders(container);
        folders.forEach(function (folder, key) {
            const shown = folder.cards.filter(function (card) {
                return !isFilteredOut(card);
            }).length;
            const isClosed = closed[key] === true;
            const text = (isClosed ? "\u25b8 " : "\u25be ") + folder.label + " (" + shown + ")";
            if (folder.el.textContent !== text) folder.el.textContent = text;
            folder.el.classList.toggle(HEADER_CLOSED_CLASS, isClosed);
            folder.el.classList.toggle(HIDDEN_CLASS, shown === 0);
            folder.cards.forEach(function (card) {
                card.classList.toggle(COLLAPSED_CLASS, isClosed);
            });
        });
    }

    function removeHeadings(container) {
        if (!container.modelFilterFolders) return;
        container.modelFilterFolders.forEach(function (folder) {
            folder.el.remove();
            folder.cards.forEach(function (card) {
                card.classList.remove(COLLAPSED_CLASS);
            });
        });
        container.modelFilterFolders = null;
    }

    // "Folders (56): Close all, Open all", in the options row.
    function addFolderButtons(row, container, count) {
        const group = document.createElement("div");
        group.className = FOLDERS_CLASS;
        const label = document.createElement("span");
        label.textContent = "Folders (" + count + "):";
        group.appendChild(label);
        [["Close all", true], ["Open all", false]].forEach(function (entry) {
            button(group, entry[0], function () {
                const closed = closedFolders(container);
                container.modelFilterFolders.forEach(function (folder, key) {
                    if (entry[1]) closed[key] = true;
                    else delete closed[key];
                });
                foldersChanged();
            }).className = CHIP_CLASS;
        });
        row.appendChild(group);
    }

    // 0 = full match, 1 = same architecture but not a listed sub-family
    // match, 2 = different architecture. Anything unknown is level 0: with
    // no evidence against a card there is no basis to dim it.
    function cardLevel(card) {
        const arch = card.getAttribute("data-sort-arch");
        if (Boolean(arch) && arch !== UNKNOWN_ARCH && arch !== currentArch) return 2;
        if (!Array.isArray(currentMatches)) return 0;
        const subarch = card.getAttribute("data-sort-subarch");
        if (!subarch) return 0;
        return currentMatches.indexOf(subarch) === -1 ? 1 : 0;
    }

    // --- what a card is: its group, and its badge ---------------------------

    // The name a card is listed and filtered under: its sub-family when
    // one is known, else its architecture ("unknown" included). null for
    // a card this extension did not tag at all.
    function cardGroup(card) {
        const arch = card.getAttribute("data-sort-arch");
        if (!arch) return null;
        return card.getAttribute("data-sort-subarch") || arch;
    }

    function groupText(group) {
        if (group === UNKNOWN_ARCH) return "?";
        return SPLIT_ARCHS.indexOf(group) !== -1 ? group + " ?" : group;
    }

    // A small label in the card's corner saying what the detection found.
    // Created once per card and only touched again when its text changes:
    // this runs on every poll. Clicking it opens the popup below.
    function ensureBadge(card, group) {
        let badge = card.modelFilterBadge;
        if (!group) {
            if (badge) badge.remove();
            card.modelFilterBadge = null;
            return;
        }
        if (!badge || badge.parentNode !== card) {
            badge = document.createElement("span");
            badge.className = BADGE_CLASS;
            badge.addEventListener("click", function (event) {
                // The card itself is one big button (it inserts the LoRA
                // or switches the checkpoint); a click on the badge must
                // not reach it.
                event.preventDefault();
                event.stopPropagation();
                openPopup(card, event);
            });
            card.appendChild(badge);
            card.modelFilterBadge = badge;
        }
        const source = card.getAttribute("data-sort-subsrc") || "";
        const guessed = GUESS_SOURCES.indexOf(source) !== -1;
        const text = (guessed ? "~" : "") + groupText(group);
        if (badge.textContent !== text) {
            const arch = card.getAttribute("data-sort-arch");
            const subarch = card.getAttribute("data-sort-subarch");
            badge.textContent = text;
            badge.dataset.family = arch;
            badge.title = (arch === UNKNOWN_ARCH
                ? "Architecture could not be detected"
                : "Architecture: " + arch + (subarch
                    ? " — sub-family: " + subarch + (SOURCE_TEXT[source] ? " (" + SOURCE_TEXT[source] + ")" : "")
                    : (SPLIT_ARCHS.indexOf(arch) !== -1 ? " — sub-family not known" : "")))
                + ". Click for details.";
        }
    }

    // --- the card popup: what is known, and setting it by hand -------------

    let popup = null;
    // The card the popup belongs to, how far from the card's corner it
    // sits, and the observer that notices the card going out of sight.
    let popupCard = null;
    let popupOffset = null;
    let popupWatch = null;
    // Set when the popup's own Civitai link is used: the browser tab that
    // opens must not close the popup the user will come back to.
    let popupLinkUsed = false;

    function closePopup() {
        if (popup) popup.remove();
        if (popupWatch) popupWatch.disconnect();
        popup = null;
        popupCard = null;
        popupOffset = null;
        popupWatch = null;
        popupLinkUsed = false;
    }

    // The popup is fixed to the window (inside the card list it would be
    // cut off at the list's edge), so it has to be moved along by hand
    // whenever its card moves.
    function followPopup() {
        if (!popup) return;
        const rect = popupCard.getBoundingClientRect();
        popup.style.left = rect.left + popupOffset.left + "px";
        popup.style.top = rect.top + popupOffset.top + "px";
    }

    // Shift the popup back into the window. Only when its content changes,
    // not while scrolling: there it must be able to leave with its card.
    function fitPopup() {
        if (!popup) return;
        followPopup();
        const rect = popup.getBoundingClientRect();
        const left = Math.max(8, Math.min(rect.left, window.innerWidth - rect.width - 8));
        const top = Math.max(8, Math.min(rect.top, window.innerHeight - rect.height - 8));
        popupOffset.left += left - rect.left;
        popupOffset.top += top - rect.top;
        followPopup();
    }

    function onDocumentClick(event) {
        if (popup && !(event.target && popup.contains(event.target))) closePopup();
    }

    function onVisibilityChange() {
        if (!document.hidden) return;
        if (popupLinkUsed) popupLinkUsed = false;
        else closePopup();
    }

    function line(parent, className, text) {
        const el = document.createElement("div");
        if (className) el.className = className;
        el.textContent = text;
        parent.appendChild(el);
        return el;
    }

    function button(parent, text, onClick) {
        const el = document.createElement("button");
        el.type = "button";
        el.textContent = text;
        el.addEventListener("click", function (event) {
            event.preventDefault();
            event.stopPropagation();
            onClick(el);
        });
        parent.appendChild(el);
        return el;
    }

    // Everything shown comes from the server as data and is written with
    // textContent only: model names and trigger words are text from
    // Civitai and must never be parsed as markup.
    function renderPopup(card, info) {
        if (!popup) return;
        popup.querySelectorAll("div, button, a").forEach(function (el) {
            el.remove();
        });

        if (!info || !info.found) {
            line(popup, "model-filter-popup-row", "No information about this model yet.");
            return;
        }

        const evidence = info.evidence || {};
        const arch = info.arch === UNKNOWN_ARCH ? "not detected" : info.arch;
        line(popup, "model-filter-popup-title",
            info.subarch ? info.arch + " / " + info.subarch : arch);
        if (info.subarch && SOURCE_TEXT[info.source]) {
            line(popup, "model-filter-popup-row", "Sub-family " + SOURCE_TEXT[info.source] + ".");
        } else if (info.source === "manual") {
            line(popup, "model-filter-popup-row", "Model type set by you.");
        } else if (!info.subarch && SPLIT_ARCHS.indexOf(info.arch) !== -1) {
            line(popup, "model-filter-popup-row", evidence.no_subfamily || "Sub-family not known.");
        }
        const container = card.closest(CARD_CONTAINER_SELECTOR);
        if (container && LORA_PANE_RE.test(container.id) && card.classList.contains(DIM_CLASS)) {
            line(popup, "model-filter-popup-row model-filter-popup-note",
                "Made for another architecture than the selected checkpoint (" + currentArch + ").");
        }
        (evidence.notes || []).forEach(function (text) {
            line(popup, "model-filter-popup-row model-filter-popup-note", text);
        });
        if ((evidence.facts || []).length) {
            line(popup, "model-filter-popup-row model-filter-popup-heading", "What the file shows:");
            evidence.facts.forEach(function (text) {
                line(popup, "model-filter-popup-row model-filter-popup-fact", text);
            });
        }
        if (evidence.trained_on) {
            line(popup, "model-filter-popup-row", "Trained on: " + evidence.trained_on);
        }
        if (info.base_model) {
            line(popup, "model-filter-popup-row", "Civitai base model: " + info.base_model);
        }

        const details = info.details || {};
        if (details.model_name) {
            line(popup, "model-filter-popup-row",
                "Civitai: " + details.model_name + (details.version_name ? " — " + details.version_name : ""));
        }
        if (typeof details.model_id === "number") {
            const link = document.createElement("a");
            link.className = "model-filter-popup-link";
            link.textContent = "Open on Civitai";
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            link.href = "https://civitai.com/models/" + details.model_id
                + (typeof details.version_id === "number" ? "?modelVersionId=" + details.version_id : "");
            link.addEventListener("click", function () {
                popupLinkUsed = true;
            });
            popup.appendChild(link);
        }
        if (Array.isArray(details.trained_words) && details.trained_words.length) {
            const words = details.trained_words.join(", ");
            line(popup, "model-filter-popup-row model-filter-popup-words", "Trigger words: " + words);
            button(popup, "Copy trigger words", function (el) {
                try {
                    navigator.clipboard.writeText(words);
                    el.textContent = "Copied";
                } catch (err) {
                    el.textContent = "Copy failed";
                }
            }).className = "model-filter-popup-copy";
        }

        line(popup, "model-filter-popup-row model-filter-popup-heading", "Set by hand:");
        const choices = document.createElement("div");
        choices.className = "model-filter-popup-choices";
        popup.appendChild(choices);
        const current = info.override ? info.override.join("/") : "";
        (info.choices || []).forEach(function (choice) {
            const el = button(choices, choice[1] || choice[0], function () {
                sendOverride(card, choice[0], choice[1]);
            });
            el.dataset.choice = choice[0] + "/" + choice[1];
            el.title = (choice[2] || choice[0]) + (choice[1] ? " / " + choice[1] : "");
            if (current === choice[0] + "/" + choice[1]) el.className = CHIP_ACTIVE_CLASS;
        });
        const auto = button(choices, "Automatic", function () {
            sendOverride(card, "", "");
        });
        auto.dataset.choice = "auto";
        auto.title = "Use what was detected";
        if (!current) auto.className = CHIP_ACTIVE_CLASS;

        // Only sent while deleting is switched on in the settings.
        if (info.delete) {
            const area = document.createElement("div");
            area.className = "model-filter-popup-delete-area";
            popup.appendChild(area);
            offerDelete(card, area, info.delete);
        }
    }

    // --- deleting a model ---------------------------------------------------

    function emptyElement(el) {
        el.querySelectorAll("div, button").forEach(function (child) {
            child.remove();
        });
    }

    function offerDelete(card, area, plan) {
        emptyElement(area);
        if (plan.blocked) {
            line(area, "model-filter-popup-row model-filter-popup-heading", "Cannot be deleted: " + plan.blocked + ".");
            return;
        }
        button(area, "Delete…", function () {
            confirmDelete(card, area, plan);
            fitPopup();
        }).className = "model-filter-popup-delete";
    }

    function sizeText(bytes) {
        const mb = bytes / (1024 * 1024);
        if (mb >= 1024) return (mb / 1024).toFixed(1) + " GB";
        return (mb >= 10 ? Math.round(mb) : mb.toFixed(1)) + " MB";
    }

    // Where the files go, as the server names it: the Recycle Bin, or the
    // trash. Only the latter is a folder to look into, and to empty.
    function binName(plan) {
        return plan.bin || "Recycle Bin";
    }

    function binNote(plan) {
        return plan.folders && plan.folders.length
            ? "Trash folder: " + plan.folders.join(", ") + ". The space is only freed when you empty it." : "";
    }

    function confirmDelete(card, area, plan) {
        emptyElement(area);
        line(area, "model-filter-popup-row model-filter-popup-note",
            "Move " + (plan.files.length === 1 ? "this file" : "these " + plan.files.length + " files")
            + " to the " + binName(plan) + "? (" + sizeText(plan.size) + ")");
        plan.files.forEach(function (name) {
            line(area, "model-filter-popup-row model-filter-popup-fact", name);
        });
        if (binNote(plan)) line(area, "model-filter-popup-row model-filter-popup-fact", binNote(plan));
        const choices = document.createElement("div");
        choices.className = "model-filter-popup-choices";
        area.appendChild(choices);
        button(choices, "Cancel", function () {
            offerDelete(card, area, plan);
        });
        const confirm = button(choices, "Move to " + binName(plan), function () {
            if (confirm.disabled) return;
            confirm.disabled = true;
            confirm.textContent = "Moving…";
            sendDelete(card, area, plan);
        });
        confirm.className = "model-filter-popup-delete";
        confirm.disabled = true;
        setTimeout(function () {
            confirm.disabled = false;
        }, CONFIRM_DELAY_MS);
    }

    function sendDelete(card, area, plan) {
        const path = card.getAttribute("data-sort-path") || "";
        const container = card.closest(CARD_CONTAINER_SELECTOR);
        const isLora = Boolean(container && LORA_PANE_RE.test(container.id));
        const failed = function (reason) {
            if (!popup || !popup.contains(area)) return;
            emptyElement(area);
            line(area, "model-filter-popup-row model-filter-popup-note", "Not deleted: " + reason + ".");
            fitPopup();
        };
        fetch(DELETE_ENDPOINT, {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({path: path, files: plan.files}),
        })
            .then(function (r) {
                return r.ok ? r.json() : null;
            })
            .then(function (result) {
                if (!result || !result.ok) {
                    failed(result && result.error ? result.error : "the server refused");
                    return;
                }
                if (popupCard === card) closePopup();
                removeCards([path]);
                safeApply();
                if (!isLora) {
                    // The checkpoint dropdown has a list of its own.
                    const button = gradioApp().querySelector("#forge_refresh_checkpoint");
                    if (button) button.click();
                }
            })
            .catch(function () {
                failed("the server did not answer; check whether the file is still there");
            });
    }

    function pathKey(path) {
        return String(path || "").replace(/\\/g, "/").toLowerCase();
    }

    // Take deleted models out of every pane. Rebuilding the panes instead
    // would lose the scroll position, and would not help after a page
    // reload: the host then serves the card list it built earlier.
    function removeCards(paths) {
        const gone = new Set(paths.map(pathKey));
        const seen = Array.from(gone).join("|");
        gradioApp().querySelectorAll(CARD_CONTAINER_SELECTOR).forEach(function (container) {
            if (!MODEL_PANE_RE.test(container.id)) return;
            // Runs on every poll: only look when something can have changed.
            if (container.modelFilterGone === seen + container.children.length) return;
            Array.from(container.children).forEach(function (card) {
                if (!gone.has(pathKey(card.getAttribute("data-sort-path")))) return;
                card.remove();
                container.modelFilterKey = null;
            });
            container.modelFilterGone = seen + container.children.length;
        });
    }

    // --- deleting every LoRA shown ------------------------------------------
    //
    // A bar below the LoRA list, offered only while a type is selected in
    // the chips. It acts on the cards that are visible at that moment, so
    // the host's search box narrows it further. One bar per pane, kept
    // here and not on the pane: the host replaces the pane's HTML when it
    // rebuilds the cards, and the bar has to survive that.

    let bulkBars = {};

    function postJson(url, data) {
        return fetch(url, {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify(data),
        }).then(function (r) {
            return r.ok ? r.json() : null;
        }).catch(function () {
            return null;
        });
    }

    function ensureBulkBar(container) {
        const id = String(container.id || "");
        const pane = container.closest(".extra-network-pane");
        if (!pane || !LORA_PANE_RE.test(id)) return;
        const selection = selectionFor(container);
        const offered = Boolean(lastPayload && lastPayload.can_delete) && Object.keys(selection.groups).length > 0;
        const key = JSON.stringify(selection);

        let bulk = bulkBars[id];
        if (!bulk) {
            if (!offered) return;
            bulk = bulkBars[id] = {el: document.createElement("div"), state: "", key: null};
            bulk.el.className = BULK_CLASS;
        }
        // A run in progress and its result stay, whatever is selected now:
        // the chip of a type disappears along with its last model.
        if (bulk.state !== "running" && bulk.state !== "done") {
            if (!offered) {
                bulk.el.remove();
                delete bulkBars[id];
                return;
            }
            // A question about another selection must not be answered.
            if (bulk.key !== key) offerBulk(bulk, id);
            bulk.key = key;
        }
        if (bulk.el.parentNode !== pane) pane.appendChild(bulk.el);
    }

    function offerBulk(bulk, id) {
        bulk.state = "offer";
        emptyElement(bulk.el);
        button(bulk.el, "Delete all LoRAs shown…", function () {
            askBulk(bulk, id);
        }).className = "model-filter-popup-delete";
    }

    function countText(n, noun) {
        return n + " " + noun + (n === 1 ? "" : "s");
    }

    function askBulk(bulk, id) {
        const container = gradioApp().querySelector("#" + id);
        // Hidden by a chip, the search box or anything else: not shown,
        // so not deleted.
        const cards = container ? Array.from(container.children).filter(function (card) {
            return card.classList.contains("card") && card.getClientRects().length > 0;
        }) : [];
        const question = bulk.question = {};
        bulk.state = "ask";
        emptyElement(bulk.el);
        if (!cards.length) {
            bulkMessage(bulk, id, ["No LoRAs are shown."], "offer");
            return;
        }
        const groups = {};
        cards.forEach(function (card) {
            const text = groupText(cardGroup(card) || UNKNOWN_ARCH);
            groups[text] = (groups[text] || 0) + 1;
        });
        line(bulk.el, "", "Checking " + countText(cards.length, "file") + "…");
        const paths = cards.map(function (card) {
            return card.getAttribute("data-sort-path") || "";
        });
        postJson(DELETE_PLAN_ENDPOINT, {paths: paths}).then(function (plan) {
            // Cancelled, or the selection changed, in the meantime.
            if (bulk.state !== "ask" || bulk.question !== question) return;
            if (!plan || !plan.ok || plan.blocked || !plan.items.length) {
                const reason = !plan ? "the server did not answer" : plan.error || plan.blocked
                    || (plan.skipped.length ? plan.skipped[0].reason : "the files are not known yet; rescan the models");
                bulkMessage(bulk, id, ["Cannot be deleted: " + reason + "."], "offer");
                return;
            }
            confirmBulk(bulk, id, plan, groups);
        });
    }

    function confirmBulk(bulk, id, plan, groups) {
        const el = bulk.el;
        const files = plan.items.reduce(function (n, item) {
            return n + item.files.length;
        }, 0);
        emptyElement(el);
        line(el, "model-filter-popup-note", "Move " + countText(plan.items.length, "LoRA") + " (" + countText(files, "file")
            + ", " + sizeText(plan.size) + ") to the " + binName(plan) + "? Empty folders are removed as well.");
        if (binNote(plan)) line(el, "", binNote(plan));
        line(el, "", Object.keys(groups).sort().map(function (group) {
            return groups[group] + " \u00d7 " + group;
        }).join(" · "));
        const list = line(el, "model-filter-bulk-list", "");
        plan.items.forEach(function (item) {
            line(list, "", item.files[0]);
        });
        plan.skipped.forEach(function (item) {
            line(el, "model-filter-popup-note", "Stays: " + item.name + " (" + item.reason + ")");
        });
        const choices = line(el, "model-filter-popup-choices", "");
        button(choices, "Cancel", function () {
            offerBulk(bulk, id);
        });
        const confirm = button(choices, "Move " + countText(plan.items.length, "LoRA") + " to " + binName(plan), function () {
            if (confirm.disabled) return;
            confirm.disabled = true;
            runBulk(bulk, id, plan);
        });
        confirm.className = "model-filter-popup-delete";
        confirm.disabled = true;
        setTimeout(function () {
            confirm.disabled = false;
        }, CONFIRM_DELAY_MS);
    }

    function runBulk(bulk, id, plan) {
        const items = plan.items;
        let moved = 0;
        let stopped = false;
        const problems = [];
        bulk.state = "running";
        emptyElement(bulk.el);
        const progress = line(bulk.el, "", "");
        button(bulk.el, "Stop", function (el) {
            stopped = true;
            el.disabled = true;
        });

        function next(at) {
            progress.textContent = "Moving to the " + binName(plan) + ": " + moved + " of " + items.length + "…";
            if (stopped || at >= items.length) {
                finish();
                return;
            }
            postJson(DELETE_MANY_ENDPOINT, {items: items.slice(at, at + BULK_BATCH)}).then(function (result) {
                if (!result || !result.ok) {
                    problems.push("Stopped: " + (result && result.error ? result.error : "the server did not answer") + ".");
                    stopped = true;
                } else {
                    moved += result.deleted.length;
                    result.failed.forEach(function (item) {
                        problems.push("Not deleted: " + item.name + " (" + item.reason + ")");
                    });
                    result.left.forEach(function (name) {
                        problems.push("Left behind: " + name);
                    });
                    removeCards(result.deleted);
                    safeApply();
                }
                next(at + BULK_BATCH);
            });
        }

        function finish() {
            postJson(DELETE_FINISH_ENDPOINT, {}).then(function (result) {
                const folders = result && result.ok ? result.folders : 0;
                bulkMessage(bulk, id, [
                    "Moved " + countText(moved, "LoRA") + " to the " + binName(plan)
                    + (moved < items.length ? " (of " + items.length + ")" : "")
                    + (folders ? " and removed " + countText(folders, "empty folder") : "") + ".",
                ].concat(problems), "done");
                // Rebuilt once, at the end: the host's folder list still
                // has the folders that are gone.
                if (moved) triggerHostCardRefresh();
            });
        }

        next(0);
    }

    // Shows a result until it is acknowledged.
    function bulkMessage(bulk, id, texts, state) {
        bulk.state = state;
        emptyElement(bulk.el);
        texts.forEach(function (text, index) {
            line(bulk.el, index || state !== "done" ? "model-filter-popup-note" : "", text);
        });
        button(bulk.el, "OK", function () {
            bulk.el.remove();
            delete bulkBars[id];
            safeApply();
        });
    }

    function openPopup(card, event) {
        closePopup();
        popup = document.createElement("div");
        popup.className = POPUP_CLASS;
        const x = event && typeof event.clientX === "number" ? event.clientX : 0;
        const y = event && typeof event.clientY === "number" ? event.clientY : 0;
        const rect = card.getBoundingClientRect();
        popupCard = card;
        popupOffset = {left: x - rect.left, top: y + 12 - rect.top};
        popup.addEventListener("click", function (ev) {
            ev.stopPropagation();
        });
        line(popup, "model-filter-popup-row", "Loading…");
        gradioApp().appendChild(popup);
        fitPopup();

        const mine = popup;
        // Out of sight covers every way that can happen: scrolled out of
        // the list, a tab switched by click, keyboard or script, or the
        // card list being rebuilt.
        popupWatch = new IntersectionObserver(function (entries) {
            if (popup === mine && !entries[entries.length - 1].isIntersecting) closePopup();
        });
        popupWatch.observe(card);
        fetch(INFO_ENDPOINT + "?path=" + encodeURIComponent(card.getAttribute("data-sort-path") || ""))
            .then(function (r) {
                return r.ok ? r.json() : null;
            })
            .then(function (info) {
                if (popup !== mine) return;
                renderPopup(card, info);
                fitPopup();
            })
            .catch(function () {
                if (popup === mine) renderPopup(card, null);
            });
    }

    // Choices made by hand since the server started. Neither the cards on
    // screen nor those the host hands out on a page load have them: it
    // builds its cards once and keeps them until the next refresh.
    function applyManual(cards) {
        const manual = (lastPayload && lastPayload.manual) || {};
        const byPath = new Map(Object.keys(manual).map(function (path) {
            return [pathKey(path), manual[path]];
        }));
        if (!byPath.size) return;
        cards.forEach(function (card) {
            const value = byPath.get(pathKey(card.getAttribute("data-sort-path")));
            if (!value) return;
            ["arch", "subarch", "subsrc"].forEach(function (key, index) {
                if (value[index]) card.setAttribute("data-sort-" + key, value[index]);
                else card.removeAttribute("data-sort-" + key);
            });
        });
    }

    // The server remembers the choice; the card is updated in place, in
    // both tabs, so there is no need to rebuild a whole pane for one model.
    function sendOverride(card, arch, sub) {
        fetch(OVERRIDE_ENDPOINT, {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({path: card.getAttribute("data-sort-path") || "", arch: arch, sub: sub}),
        })
            .then(function (r) {
                return r.ok ? r.json() : null;
            })
            .then(function (result) {
                if (!result || !result.ok) return;
                // As the next poll will report it. One that was asked before
                // this does not know it yet and is ignored.
                optionsVersion++;
                const manual = Object.assign({}, lastPayload && lastPayload.manual);
                Object.keys(manual).forEach(function (path) {
                    if (pathKey(path) === pathKey(card.getAttribute("data-sort-path"))) delete manual[path];
                });
                manual[card.getAttribute("data-sort-path")] = [result.arch, result.subarch, result.source];
                lastPayload = Object.assign({}, lastPayload, {manual: manual});
                closePopup();
                safeApply();
            })
            .catch(function () {
                // Leave the popup open: nothing was changed.
            });
    }

    // --- filter chips and the progress line --------------------------------

    function selectionKey(container) {
        return String(container.id || "").replace(/^(txt2img|img2img)_/, "");
    }

    function selectionFor(container) {
        const key = selectionKey(container);
        if (!selections[key]) selections[key] = {groups: {}};
        return selections[key];
    }

    function store(key, value) {
        try {
            localStorage.setItem(key, JSON.stringify(value));
        } catch (err) {
            // Private window, storage disabled: it simply does not survive
            // a reload.
        }
    }

    function loadSelections() {
        try {
            folderSorted = Object.assign({}, JSON.parse(localStorage.getItem(SORT_STORAGE_KEY) || "{}"));
        } catch (err) {
            folderSorted = {};
        }
        try {
            collapsed = Object.assign({}, JSON.parse(localStorage.getItem(COLLAPSED_STORAGE_KEY) || "{}"));
        } catch (err) {
            collapsed = {};
        }
        try {
            const stored = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
            if (stored && typeof stored === "object") {
                Object.keys(stored).forEach(function (key) {
                    const entry = stored[key] || {};
                    selections[key] = {
                        groups: entry.groups && typeof entry.groups === "object" ? entry.groups : {},
                    };
                    if (entry.matching === true) legacyHide = true;
                });
            }
        } catch (err) {
            selections = {};
        }
    }

    function saveSelections() {
        store(STORAGE_KEY, selections);
    }

    // The groups a chip stands for: one, or every one of an architecture.
    function chipMembers(container, group) {
        if (group.indexOf(CHIP_ARCH) !== 0) return [group];
        const pane = container.closest(".extra-network-pane");
        const bar = pane ? pane.modelFilterBar : null;
        return (bar && bar.modelFilterMembers && bar.modelFilterMembers[group.slice(CHIP_ARCH.length)]) || [];
    }

    // Right click: this one and no other.
    function onChipOnly(container, group) {
        const selection = selectionFor(container);
        selection.groups = {};
        if (group !== CHIP_ALL) {
            chipMembers(container, group).forEach(function (member) {
                selection.groups[member] = true;
            });
        }
        saveSelections();
        safeApply();
    }

    function onChipClick(container, group) {
        const selection = selectionFor(container);
        if (group === CHIP_ALL) {
            selection.groups = {};
        } else if (group.indexOf(CHIP_ARCH) === 0) {
            // Whole architecture: select every one of its groups, or, if
            // they all already are, take them out again.
            const list = chipMembers(container, group);
            const all = list.length > 0 && list.every(function (member) {
                return Boolean(selection.groups[member]);
            });
            list.forEach(function (member) {
                if (all) delete selection.groups[member];
                else selection.groups[member] = true;
            });
        } else if (selection.groups[group]) {
            delete selection.groups[group];
        } else {
            selection.groups[group] = true;
        }
        saveSelections();
        safeApply();
    }

    function readOptions(payload) {
        const sent = payload ? payload.options : null;
        options = sent && typeof sent === "object" ? sent : DEFAULT_OPTIONS;
        if (legacyHide && sent) {
            legacyHide = false;
            saveSelections();
            if (!options.hide) setOption("hide", true);
        }
    }

    // Shown at once; the server's answer (which, for the mode, brings the
    // new list of matching sub-families) follows.
    function setOption(name, value) {
        optionsVersion++;
        options = Object.assign({}, options);
        options[name] = value;
        safeApply();
        optionsPending++;
        postJson(OPTIONS_ENDPOINT, {name: name, value: value}).then(function () {
            optionsPending--;
            refresh();
        });
    }

    // The row of switches, above the chips. Only where cards are compared
    // with a checkpoint, and only if the server can store them.
    function updateOptionsRow(bar, container, dimming, unfit) {
        const wanted = dimming && Boolean(lastPayload && lastPayload.options);
        const folders = container.modelFilterFolders ? container.modelFilterFolders.size : 0;
        const signature = wanted || folders ? JSON.stringify([wanted && options, unfit, folders]) : "";
        if (bar.modelFilterOptionsSignature === signature) return;
        bar.modelFilterOptionsSignature = signature;
        bar.querySelectorAll("." + OPTIONS_CLASS).forEach(function (el) {
            el.remove();
        });
        if (!signature) return;

        const row = document.createElement("div");
        row.className = OPTIONS_CLASS;
        function label(text) {
            const el = document.createElement("span");
            el.textContent = text;
            row.appendChild(el);
        }
        function option(text, title, active, onClick) {
            const el = button(row, text, onClick);
            el.className = CHIP_CLASS + (active ? " " + CHIP_ACTIVE_CLASS : "");
            el.title = title;
        }
        if (wanted) {
            label("LoRAs that don't fit (" + unfit + "):");
            UNFIT_SWITCHES.forEach(function (entry) {
                option(entry[1], entry[2], options[entry[0]] === true, function () {
                    setOption(entry[0], options[entry[0]] !== true);
                });
            });
            label("Sub-families:");
            MODES.forEach(function (entry) {
                option(entry[0], entry[1], options.mode === entry[0], function () {
                    if (options.mode !== entry[0]) setOption("mode", entry[0]);
                });
            });
        }
        if (folders) addFolderButtons(row, container, folders);
        bar.insertBefore(row, bar.firstChild);
    }

    // What is happening in the background, in words, or "" when nothing is.
    function statusText() {
        const payload = lastPayload;
        if (!payload) return "";
        if (payload.scan_complete === false) return "Scanning models…";
        const done = Number(payload.civitai_done) || 0;
        const total = Number(payload.civitai_total) || 0;
        if (payload.civitai_status === "running" && total > 0) {
            return "Civitai lookup: " + done + " / " + total + " (" + Math.floor(done * 100 / total) + "%)";
        }
        if (payload.civitai_status === "stopped" && total > 0 && done < total) {
            return "Civitai lookup stopped at " + done + " / " + total;
        }
        // Nothing running: show the last result message, if any (e.g.
        // "Presets written: ...").
        if (typeof payload.notice === "string") return payload.notice;
        return "";
    }

    // A small box at the end of the row with the checkpoint dropdown, in
    // the same label-above-value shape as its neighbours, and always
    // there: it says what is running, and when nothing is, that the
    // lookup is complete (or off). A progress line that only exists while
    // something runs cannot be found by someone looking for it afterwards.
    function globalStatusText() {
        const running = statusText();
        if (running) return running;
        const payload = lastPayload;
        if (!payload) return "";
        if (payload.civitai_status === "done") return "Civitai lookup complete";
        if (payload.civitai_status === "off") return "Civitai lookup off";
        return "Ready";
    }

    // How far the lookup is, 0-100, for the thin bar under the text.
    function lookupPercent() {
        const payload = lastPayload;
        if (!payload) return 0;
        if (payload.civitai_status === "done") return 100;
        const done = Number(payload.civitai_done) || 0;
        const total = Number(payload.civitai_total) || 0;
        if ((payload.civitai_status === "running" || payload.civitai_status === "stopped") && total > 0) {
            return Math.max(0, Math.min(100, Math.floor(done * 100 / total)));
        }
        return 0;
    }

    function updateGlobalStatus() {
        // Since host 2.34 #quicksettings is a column of rows and the
        // dropdowns are in the first; before, it was that row itself.
        const host = gradioApp().querySelector("#quicksettings .quicksettings_row")
            || gradioApp().querySelector("#quicksettings");
        if (!host) return;
        let el = host.modelFilterStatus;
        if (!el || el.parentNode !== host) {
            el = document.createElement("div");
            el.id = GLOBAL_STATUS_ID;
            el.title = "Model Filter: background scan and Civitai lookup";
            const label = document.createElement("span");
            label.className = "model-filter-global-label";
            label.textContent = "Model Filter";
            const value = document.createElement("span");
            value.className = "model-filter-global-value";
            const track = document.createElement("div");
            track.className = "model-filter-global-track";
            const fill = document.createElement("div");
            fill.className = "model-filter-global-fill";
            track.appendChild(fill);
            el.appendChild(label);
            el.appendChild(value);
            el.appendChild(track);
            host.appendChild(el);
            host.modelFilterStatus = el;
            el.modelFilterValue = value;
            el.modelFilterFill = fill;
        }
        const text = globalStatusText();
        if (el.modelFilterValue.textContent !== text) el.modelFilterValue.textContent = text;
        const width = lookupPercent() + "%";
        if (el.modelFilterFill.style.width !== width) el.modelFilterFill.style.width = width;
    }

    function removeBar(container) {
        const pane = container.closest(".extra-network-pane");
        const bar = pane ? pane.modelFilterBar : null;
        if (bar) bar.remove();
        if (pane) pane.modelFilterBar = null;
    }

    // The bar sits at the top of the pane, above the cards: one chip per
    // group present (with its count), "All", and -- where there is a
    // selected checkpoint to compare against -- "Matching". The host
    // replaces the whole pane on a refresh, so the bar is recreated
    // whenever it is found missing; otherwise it is only rebuilt when
    // what it shows has changed.
    function updateBar(container, counts, matchingCount, total, dimming, groupArch) {
        const pane = container.closest(".extra-network-pane");
        if (!pane) return;
        const selection = selectionFor(container);
        const status = statusText();

        const groups = Object.keys(counts).sort(function (a, b) {
            if ((a === UNKNOWN_ARCH) !== (b === UNKNOWN_ARCH)) return a === UNKNOWN_ARCH ? 1 : -1;
            return counts[b] - counts[a] || (a < b ? -1 : a > b ? 1 : 0);
        });
        if (!groups.length && !status) {
            removeBar(container);
            return;
        }

        let bar = pane.modelFilterBar;
        if (!bar || bar.parentNode !== pane) {
            bar = document.createElement("div");
            bar.className = BAR_CLASS;
            pane.insertBefore(bar, pane.firstChild);
            pane.modelFilterBar = bar;
            bar.modelFilterSignature = null;
        }

        const anyGroup = Object.keys(selection.groups).length > 0;
        // Architectures present with more than one group get a chip that
        // stands for all of them ("all xl"), so the SDXL family does not
        // take five clicks.
        const members = {};
        groups.forEach(function (group) {
            const arch = groupArch[group];
            if (!arch || arch === UNKNOWN_ARCH) return;
            (members[arch] = members[arch] || []).push(group);
        });
        const families = Object.keys(members).filter(function (arch) {
            return members[arch].length > 1;
        }).sort();

        updateOptionsRow(bar, container, dimming, total - matchingCount);
        const signature = JSON.stringify([groups, counts, total, dimming, selection, status, families]);
        if (bar.modelFilterSignature === signature) return;
        bar.modelFilterSignature = signature;

        Array.from(bar.children).forEach(function (el) {
            if (!el.classList.contains(OPTIONS_CLASS)) el.remove();
        });

        function addChip(group, text, count, active, title) {
            const chip = document.createElement("button");
            chip.type = "button";
            chip.className = CHIP_CLASS + (active ? " " + CHIP_ACTIVE_CLASS : "");
            chip.dataset.group = group;
            chip.textContent = text + " " + count;
            chip.title = title;
            chip.addEventListener("click", function (event) {
                event.preventDefault();
                event.stopPropagation();
                onChipClick(container, group);
            });
            chip.addEventListener("contextmenu", function (event) {
                event.preventDefault();
                event.stopPropagation();
                onChipOnly(container, group);
            });
            bar.appendChild(chip);
        }

        if (groups.length) {
            addChip(CHIP_ALL, "All", total, !anyGroup, "Clear the selection");
            families.forEach(function (arch) {
                const sum = members[arch].reduce(function (n, group) {
                    return n + counts[group];
                }, 0);
                const all = members[arch].every(function (group) {
                    return Boolean(selection.groups[group]);
                });
                addChip(CHIP_ARCH + arch, "all " + arch, sum, all,
                    "Every " + arch + " model, whatever its sub-family (right-click for only these)");
                bar.modelFilterMembers = bar.modelFilterMembers || {};
                bar.modelFilterMembers[arch] = members[arch];
            });
            groups.forEach(function (group) {
                addChip(group, groupText(group), counts[group], Boolean(selection.groups[group]),
                    group === UNKNOWN_ARCH ? "Models whose architecture could not be detected (right-click for only these)"
                        : "Show only " + group + " models (click several to combine, right-click for only this one)");
            });
        }

        const statusEl = document.createElement("span");
        statusEl.className = STATUS_CLASS;
        statusEl.textContent = status;
        bar.appendChild(statusEl);
    }

    // Per card container: tag every card with a badge, apply the chip
    // filter, and -- in LoRA panes, when there is a selected checkpoint to
    // compare against -- dim mismatched cards and move them after the
    // compatible ones: full matches, then same-architecture cards of a
    // non-matching sub-family, then other architectures. Order inside each
    // group is the host's own. Reordering is done with
    // appendChild (via a DocumentFragment), the same technique the host's
    // own `applySort` uses in javascript/extraNetworks.js -- CSS `order`
    // is not an option because `.extra-network-cards`'s display mode is
    // not guaranteed to support it.
    //
    // A container is left completely untouched (zero DOM writes) when its
    // cards are already in the desired order. This matters because this
    // function is also what the MutationObserver below re-invokes: without
    // the no-op guard, appending already-correctly-placed cards would
    // itself generate childList mutations and the observer would keep
    // re-triggering itself indefinitely. Badges and the bar are written
    // outside the observed nodes (inside a card, and on the pane), and
    // only when their content changes.
    function passKey(selection) {
        return JSON.stringify([currentArch, currentMatches, selection, options, lastPayload && lastPayload.manual]);
    }

    function apply() {
        // Anything still queued is a host write that has not been
        // delivered to the observer callback yet.
        if (observer) noteHostMutations(observer.takeRecords());

        gradioApp().querySelectorAll(CARD_CONTAINER_SELECTOR).forEach(function (container) {
            ensureObserved(container);

            if (!MODEL_PANE_RE.test(String(container.id || ""))) return;

            const selection = selectionFor(container);

            // This runs on every poll, over every card on both tabs. When
            // neither the cards nor anything they are compared with has
            // changed since the last pass, only the progress line can
            // have, and that needs no look at the cards.
            const pane = container.closest(".extra-network-pane");
            const bar = pane ? pane.modelFilterBar : null;
            if (bar && bar.parentNode === pane && !hostTouched.has(container)
                && container.modelFilterCount === container.children.length
                && container.modelFilterKey === passKey(selection)) {
                updateBar(container, ...container.modelFilterBarArgs);
                ensureBulkBar(container);
                updateFolders(container);
                return;
            }

            const cards = Array.prototype.slice.call(container.querySelectorAll("div.card"));
            applyManual(cards);
            const dimming = Boolean(currentArch) && LORA_PANE_RE.test(String(container.id || ""));

            // First pass: what is in this pane.
            const counts = {};
            const groupArch = {};
            cards.forEach(function (card) {
                const group = cardGroup(card);
                if (group) {
                    counts[group] = (counts[group] || 0) + 1;
                    groupArch[group] = card.getAttribute("data-sort-arch");
                }
            });

            // A selected group that no longer exists here (model deleted,
            // library rescanned) would otherwise hide every card with no
            // active chip left to show why.
            let pruned = false;
            Object.keys(selection.groups).forEach(function (group) {
                if (cards.length && !counts[group]) {
                    delete selection.groups[group];
                    pruned = true;
                }
            });
            if (pruned) saveSelections();
            const anyGroup = Object.keys(selection.groups).length > 0;

            const sort = updateSort(container, cards);
            const ordered = hostOrdered(container, cards, container.modelFilterSort !== undefined
                && sort !== "" && container.modelFilterSort !== sort);
            container.modelFilterSort = sort;
            const levels = [];
            let matchingCount = 0;
            ordered.forEach(function (card) {
                const group = cardGroup(card);
                const level = dimming ? cardLevel(card) : 0;
                card.classList.toggle(DIM_CLASS, options.dim === true && level === 2);
                card.classList.toggle(RELATED_CLASS, options.dim === true && level === 1);
                card.classList.toggle(UNFIT_CLASS, options.last === true && level === 2);
                card.classList.toggle(PARTLY_CLASS, options.last === true && level === 1);
                ensureBadge(card, group);
                if (level === 0) matchingCount++;
                // A type the user selected is shown even if it does not fit:
                // hiding it as well would leave an empty list.
                const hide = anyGroup ? !selection.groups[group] : options.hide === true && level !== 0;
                card.classList.toggle(HIDDEN_CLASS, hide);
                levels.push(options.last === true ? level : 0);
            });

            container.modelFilterBarArgs = [counts, matchingCount, cards.length, dimming, groupArch];
            container.modelFilterKey = passKey(selection);

            const byFolder = sort.split(" ")[0] === SORT_KEY;
            const desired = arrange(ordered, levels, byFolder);
            container.modelFilterLastOrder = desired;
            let nodes = desired;
            if (byFolder) nodes = withHeadings(container, desired);
            else removeHeadings(container);
            rememberFolders(container, cards);
            updateFolders(container);
            updateBar(container, ...container.modelFilterBarArgs);
            ensureBulkBar(container);

            // Only what is out of place is a reason to write: this also runs
            // when nothing but the chips changed.
            const wanted = new Set(nodes);
            container.querySelectorAll("." + HEADER_CLASS).forEach(function (el) {
                if (!wanted.has(el)) el.remove();
            });
            const present = Array.from(container.children).filter(function (el) {
                return wanted.has(el);
            });
            const alreadyOrdered = present.length === nodes.length && nodes.every(function (el, index) {
                return el === present[index];
            });
            if (!alreadyOrdered) {
                const frag = document.createDocumentFragment();
                nodes.forEach(function (el) {
                    frag.appendChild(el);
                });
                container.appendChild(frag);
            }
            container.modelFilterCount = container.children.length;
        });

        updateGlobalStatus();

        // Drop the records of our own reordering, so the observer only
        // ever reports the host's writes.
        if (observer) observer.takeRecords();
    }

    function safeApply() {
        try {
            if (!filterEnabled()) {
                clearAll();
                return;
            }
            const deleted = lastPayload && lastPayload.deleted;
            if (deleted && deleted.length) removeCards(deleted);
            apply();
            followPopup();  // its card may just have been sorted elsewhere
        } catch (err) {
            console.error("model-filter: apply failed, leaving cards as-is", err);
        }
    }

    function debounce(fn, ms) {
        let timer = null;
        return function () {
            clearTimeout(timer);
            timer = setTimeout(fn, ms);
        };
    }

    // --- reacting to the scan finishing -----------------------------------
    //
    // The host builds every extra-networks card's HTML once and caches it
    // (ui_extra_networks.py's create_ui / pages_html), so a card already on
    // screen never picks up a data-sort-arch it didn't have at render time
    // just because the background scan finished later -- the only way to
    // get fresh HTML is the host's own Refresh flow. Firing that
    // automatically, exactly once per false -> true transition of
    // scan_complete, means a cold cache (first install, or right after a
    // Settings rescan drops it) still ends up correctly dimmed without the
    // user having to click Refresh themselves.
    function triggerHostCardRefresh() {
        // One press per tab is enough: every page has such a button, but
        // the host's handler behind each of them rebuilds all the pages of
        // its tab -- over a second of work, and megabytes of HTML, for a
        // large library. Pressing more than one repeats all of it.
        REFRESH_TABS.forEach(function (tab) {
            const btn = gradioApp().querySelector("#" + tab + "_lora_extra_refresh_internal")
                || gradioApp().querySelector("#" + tab + "_checkpoints_extra_refresh_internal");
            if (btn) btn.dispatchEvent(new Event("click"));
        });
    }

    function handleScanComplete(payload) {
        const scanComplete = Boolean(payload && payload.scan_complete);
        // Guarded so this can only ever fire once per genuine transition:
        // previousScanComplete starts at null (no poll observed yet, so the
        // very first poll -- whatever it reads -- never fires), and once a
        // transition fires, previousScanComplete is immediately updated to
        // match, so the *next* poll (still true) sees true -> true and does
        // nothing. It can only fire again after a later poll observes false
        // again (e.g. rescan()'s state.STATE.mark_scan_started() on the
        // server), which is a new, separate, equally real transition.
        if (previousScanComplete === false && scanComplete === true) {
            triggerHostCardRefresh();
        }
        previousScanComplete = scanComplete;
    }

    // Same idea for the Civitai lookup: sub-family tags are baked into the
    // card HTML too. The server bumps civitai_revision each time it
    // publishes lookup results -- once when the LoRAs are resolved, and
    // again when the job ends, finished or not -- so rebuild the cards
    // whenever the number changes between two observed polls. A server
    // that predates this field reports nothing and therefore never fires.
    function handleCivitaiRevision(payload) {
        const revision = payload ? payload.civitai_revision : undefined;
        if (typeof revision !== "number") return;
        if (previousCivitaiRevision !== null && revision !== previousCivitaiRevision) {
            triggerHostCardRefresh();
        }
        previousCivitaiRevision = revision;
    }

    // Opt-in: when the selected checkpoint is of another architecture
    // than the UI preset, ask the server to switch the preset. The server
    // decides and does it (scripts/model_filter.py, _apply_preset); all
    // this does is press its hidden button, the same way the host's own
    // scripts drive hidden controls.
    function maybeSwitchPreset(payload) {
        if (typeof opts === "undefined" || opts.model_filter_auto_preset_switch !== true) return;
        const arch = payload ? payload.arch : null;
        const preset = presetArch(payload);
        if (!arch || arch === UNKNOWN_ARCH || !preset || arch === preset) {
            lastPresetRequest = "";
            return;
        }
        const key = arch + "|" + preset;
        if (key === lastPresetRequest) return;
        lastPresetRequest = key;
        const btn = gradioApp().querySelector("#model_filter_preset_apply");
        if (btn) btn.dispatchEvent(new Event("click"));
    }

    function refresh() {
        const asked = optionsVersion;
        fetch(ENDPOINT)
            .then(function (r) {
                // A non-ok response (404 when the route was never
                // registered, 500 on a server error) must be treated the
                // same as a network-level failure, not as a successful
                // "nothing loaded" response -- otherwise resolveArch(null)
                // would fall back to the preset dropdown below, which is
                // exactly what the .catch comment says must not happen
                // for a broken endpoint.
                if (!r.ok) {
                    return Promise.reject(new Error("model-filter: state endpoint returned " + r.status));
                }
                return r.json();
            })
            .then(function (payload) {
                // Changed since this was asked, or still being changed: the
                // last change asks again when it is stored.
                if (asked !== optionsVersion || optionsPending) return;
                lastPayload = payload;
                readOptions(payload);
                currentArch = resolveArch(payload);
                currentMatches = payload && Array.isArray(payload.matches) ? payload.matches : null;
                applyOpacity();
                safeApply();
                try {
                    handleScanComplete(payload);
                    handleCivitaiRevision(payload);
                    maybeSwitchPreset(payload);
                } catch (err) {
                    console.error("model-filter: scan-complete handling failed", err);
                }
            })
            .catch(function () {
                // Endpoint missing or unreachable: leave the UI stock.
                // Do NOT fall back to the preset dropdown here -- that
                // fallback is only for a *successful* response reporting
                // `arch: null`, not for a broken endpoint.
            });
    }

    onUiLoaded(function () {
        try {
            loadSelections();
            // A click anywhere else, Escape, or leaving the browser tab
            // closes the popup; scrolling moves it. Click and scroll are
            // taken in the capture phase: scroll events do not bubble, and
            // another script may stop a click before it gets here.
            if (document.addEventListener) {
                document.addEventListener("click", onDocumentClick, true);
                document.addEventListener("scroll", followPopup, {capture: true, passive: true});
                document.addEventListener("visibilitychange", onVisibilityChange);
                window.addEventListener("resize", followPopup);
                // After the host's own handler on the search box itself.
                document.addEventListener("input", function (event) {
                    if (event.target && /_extra_search$/.test(String(event.target.id || ""))) updateAllFolders();
                });
                document.addEventListener("keydown", function (event) {
                    if (event.key === "Escape") closePopup();
                });
            }
            const reapply = debounce(safeApply, 120);
            observer = new MutationObserver(function (records) {
                noteHostMutations(records);
                reapply();
            });

            refresh();
            setInterval(refresh, POLL_MS);

            const preset = gradioApp().querySelector("#forge_ui_preset input");
            if (preset) {
                preset.addEventListener("change", refresh);
                preset.addEventListener("input", refresh);
            }
        } catch (err) {
            console.error("model-filter: setup failed, extension inactive", err);
        }
    });
})();
