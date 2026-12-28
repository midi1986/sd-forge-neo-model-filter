# sd-forge-model-filter

Surfaces compatible checkpoints and LoRAs first, for hosts that juggle
multiple Stable Diffusion architectures (SD1, SDXL, Flux, and friends).
Every model's architecture is detected automatically from its file
header — there is no metadata to fill in by hand, and no list to maintain.

## Installing

Needs [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo);
tested with 2.34. No additional packages are installed.

1. In the WebUI, open **Extensions → Install from URL**.
2. Paste `https://github.com/midi1986/sd-forge-neo-model-filter` and click
   **Install**.
3. Close the WebUI completely, start it again, and reload the page with
   **Ctrl+F5**.

The first start scans your models once in the background. The options are
under **Settings → Model Filter**. The Civitai lookup and deleting models
are off until you switch them on; nothing is sent anywhere before that.

To update: **Extensions → Check for updates → Apply and restart**.

## What it does

A single Forge Neo install can hold checkpoints and LoRAs for a dozen
different architectures at once. Without this extension, every picker
shows all of them regardless of what is currently loaded — picking a
Qwen LoRA while an SDXL checkpoint is loaded is a silent no-op.

This extension detects each checkpoint's and LoRA's architecture and
uses it to reorder both pickers around whatever checkpoint is currently
selected:

- **LoRA cards** — compatible cards render normally; incompatible ones
  are dimmed and sorted to the end of the pane, or hidden if you prefer.
- **Checkpoint dropdown** — compatible checkpoints are listed first;
  incompatible ones keep their entry, gain an architecture label
  (e.g. `my_checkpoint   [flux]`), and sort last.

The checkpoint reordering and labelling is applied at the source
(`modules_forge.main_entry.model_choices`), so it also shows up in the
**Hires-fix** and **Refiner** checkpoint dropdowns, not only the main one.
Picking an entry in either still works exactly as before: the
label is display-only, and the value the dropdown actually submits is
always the checkpoint's untouched, original title.

### In the LoRA and Checkpoints tabs

Both tabs show what was detected and let you filter by it:

- **Badge on every card** — the sub-family when one is known (`pony`,
  `illustrious`, ...), otherwise the architecture (`flux`, `anima`, ...),
  or `?` when nothing could be detected. A model of an architecture that
  has sub-families, but whose own is not known, shows `xl ?` or `flux ?`. A sub-family that was guessed
  rather than looked up is marked with `~` (`~pony`).
- **Click a badge** — a popup shows what is known about that model and
  where it came from, the Civitai model name with a link, and its trigger
  words with a copy button. **What the file shows** lists what in the file
  gave its architecture away, and anything that disagrees with it is
  marked: Civitai's base model, the preset saved in Forge, the file's own
  training info, or your manual choice. The popup moves with its card
  when you scroll, and closes when the card goes out of view or you
  switch tabs. Under **Set by hand** you can assign the
  model type yourself (a sub-family, or an architecture such as `krea` or
  `anima` that has none), or go back to **Automatic**. A manual choice wins
  over everything else and is remembered.
- **Filter chips above the cards** — one chip per group present in the
  tab, with its count. Click a chip to show only that group; click more
  to combine them; **right-click** one to show only that one; click
  **All** to clear. **all xl** selects every
  SDXL-family group at once. The
  chips work together with the tab's own search box, and the selection is
  remembered in the browser, shared between txt2img and img2img.
- **Sort by folder** — an additional sort button (folder with lines) next
  to the WebUI's own. It keeps the models of a folder together: sorted by
  folder, then by name, a folder's own models before those in its
  subfolders. The WebUI's *Sort by path* mixes those two, and *Sort by name*
  ignores folders. With **Move down** on, folders still stay whole: the
  ones that contain something that fits come first, and what does not fit
  comes last within its folder. The browser remembers the choice, for each
  tab.
- **Folder headings** — when sorted by folder, every folder has a heading
  with the number of models shown. Click it to close or open the folder, or
  use **Close all** / **Open all** in the top line above the list. Closed folders are
  remembered. While you search, folders are open, so that no result is
  overlooked.
- **Folder buttons** — the WebUI's own folder buttons above the cards follow
  the filters and the search: only folders that still show a model are
  offered and, while you search, only those with the search text in their
  name. **all** is always there and brings the others back.
- **LoRAs that don't fit** — the switches above the chips in the LoRA tab
  say what happens to LoRAs that do not fit the selected checkpoint, and
  how many there are: **Dim**, **Move down** (after the others) and
  **Hide**, in any combination. A type you select with a chip is always
  shown, even if it does not fit. **Strict / Mixed / Family** next to them
  sets [how closely sub-families must match](#matching-modes-and-the-compatibility-table).
  What **Move down** moves is also labelled on its card: **partly fits**
  (same architecture, other sub-family) or **doesn't fit** (other
  architecture).
  The switches take effect at once and are saved with the WebUI's settings.
- **Status box** — a small **Model Filter** box at the end of the row
  with the checkpoint dropdown, at the top of the page. It is always
  there: `Scanning models…` during the architecture scan,
  `Civitai lookup: 320 / 1609 (19%)` with a progress bar during the
  lookup, `Civitai lookup complete` when it has finished,
  `Civitai lookup stopped at 400 / 1609` if it ended early, and
  `Civitai lookup off` when the setting is off. While something is
  running, the same text also appears at the right of the filter chips.

Checkpoint cards are badged and filterable but never dimmed or
reordered: "compatible with the selected checkpoint" has no meaning for
the list you choose the checkpoint from.

### Nothing is hidden unless you ask for it

By default a mismatched model is dimmed and moved to the bottom, never
removed from the list. Architecture detection is a heuristic, not a
certainty, and a detection mistake should cost you a moment of scrolling,
not access to the model.

Only two things hide cards, and both are yours to click: the filter chips,
until you click **All**, and the **Hide** switch, which shows the number of
LoRAs it affects next to it. A model whose architecture is not known counts
as fitting, and a chip whose group has disappeared from the tab is dropped
rather than left hiding everything.

## Settings

Under **Settings → Model Filter**:

| Setting | Default | Effect |
|---|---|---|
| `model_filter_enabled` | on | Master switch. Turn off to restore stock, unfiltered ordering in both pickers with the patches still installed (but idle). |
| `model_filter_dim_opacity` | `0.35` | Opacity applied to dimmed (incompatible) LoRA cards while **Dim** is on. Clamped to the `[0.1, 1.0]` range in the browser regardless of what is stored, so a `0` set through the API or `config.json` can never make a dimmed card fully invisible — `1.0` effectively disables the visual dimming while keeping the reordering. |
| **Rescan models** (button) | — | Deletes the on-disk architecture cache and starts a fresh background scan of every `.safetensors` file under `models/Lora` and `models/Stable-diffusion`. It keeps the Civitai cache, so no file is hashed again. |
| `model_filter_civitai_enabled` | off | Look up each model's sub-family on Civitai. While off, nothing is sent, but answers fetched earlier stay in use. Sends file hashes to civitai.com; see [Sub-families](#sub-families-optional-uses-civitai). |
| `model_filter_guess` | on | Guess sub-families from training metadata and file names where Civitai has no answer. Nothing is sent. |
| `model_filter_auto_preset_switch` | off | Switch the *UI Preset* dropdown to a preset of the selected checkpoint's architecture. |
| `model_filter_allow_delete` | off | Add a **Delete…** button to the card popup and **Delete all LoRAs shown…** below the LoRA list; see [Deleting models](#deleting-models-optional). |
| `model_filter_compat` | see below | The compatibility table used in `Mixed` mode. |
| `model_filter_related_opacity` | `0.7` | Opacity of same-architecture cards whose sub-family is not a listed match. Clamped to `[0.1, 1.0]` like the setting above. |
| **Ask Civitai again** (button) | — | Forgets every Civitai answer, keeps the hashes, and looks everything up again. Use it after a model you own has been published or re-categorised on Civitai. Does nothing while the lookup is off, and says so. |

What happens to LoRAs that do not fit, and how strictly sub-families must
match, is set with the switches above the LoRA list instead.

All of this is meant to work without any configuration. If a single model
is judged wrongly, click its badge and set it by hand; the compatibility
table only needs editing if its defaults disagree with your experience.

Turning `model_filter_enabled` off clears LoRA dimming immediately (within
one poll interval, about 3 seconds), but the LoRA pane's card *order* is
baked into HTML the host already cached and only re-sorts on the next
event that rebuilds it — reopening the pane after a page reload, or a
rescan. The same is true in reverse when disabling the extension
entirely: existing card order resets to stock on the next page reload.

## How detection works

Detection reads only the safetensors header (the leading length-prefixed
JSON blob that lists every tensor's name, shape and dtype) — it never
reads model weights. This makes scanning fast enough to run over a
library of 1,500+ files in well under a minute.

Detection is a ladder, tried in order:

1. **Declared metadata.** Training tools record their own guess at the
   architecture in the header's `__metadata__` — `ss_base_model_version`
   (kohya-style trainers) or `modelspec.architecture`. This covers the
   vast majority of LoRAs but very few checkpoints, since checkpoints
   are rarely LoRA-trainer output.
2. **Tensor names and shapes.** When nothing is declared (or the
   declared value isn't recognised), structural rules look at the
   tensor key names themselves — container names like `double_blocks`
   (Flux) or `conditioner.embedders.1` (SDXL), text-encoder key
   prefixes, and, as a last resort, the shape of the cross-attention
   projection, which reveals the context width of the text encoder the
   model was built against. This is the only path available to
   checkpoints, and it is the fallback for LoRAs that declare nothing.
3. **`unknown`.** If neither tier resolves anything, the model is
   `unknown`. An `unknown` model is never dimmed and never sorted last —
   it is treated as compatible everywhere, because there's no basis to
   treat it otherwise.

### The definitional override

Both tiers are advisory, and normally the declared metadata (tier 1)
wins over structure (tier 2) when both are present. There is one
exception, added after measuring this against a real library: some
tensor structures are *definitional* — structurally impossible in any
other architecture (Flux's `double_blocks`/`single_blocks`, or SDXL's
`conditioner.embedders.1`, or the compound of a `input_blocks` UNet
container with a second, `lora_te2_`-named text encoder). If the
declared metadata contradicts one of these definitional markers, the
tensors win instead — the declaration is treated as simply wrong,
rather than authoritative.

This exists because some LoRA trainers ship a broken default: they
write `ss_base_model_version = sd_1.5` regardless of what was actually
trained, if the field is never explicitly set. Trusting that literally
would dim genuinely-compatible LoRAs under every checkpoint that isn't
SD1.5.

The override is deliberately narrow — it does not, for instance, let a
Flux *variant* label like `klein` get overridden back to plain `flux`
just because tier 2 can only ever answer the parent architecture for a
variant with identical tensor naming.

### Measured accuracy

Run in December 2026 against the library this extension was developed
with — 1,601 `.safetensors` files, mostly SDXL, with some Flux and Anima:

- **All 1,601 were classified**, including slider/LECO-style LoRAs that
  have no cross-attention layers. Architectures that library does not
  contain are covered by rules but have seen far less testing; anything
  not recognised is treated as compatible everywhere.
- **25 files** whose declared metadata contradicted their own tensors —
  24 Flux LoRAs and 1 SDXL LoRA, all declaring `sd_1.5`. This is the
  known trainer defect the definitional override exists to catch; all
  25 are reclassified by tensor structure instead.

## Filling in Forge's own presets

Forge keeps a preset for every model in a `<name>.json` file next to it:
**Preset** in a LoRA's metadata editor and **Model Arch** in a
checkpoint's (the pencil icon on a card). Forge's own option *Filter Lora
based on selected Preset* hides LoRAs by that field, but only where it
has been filled in.

Under Settings → Model Filter:

- **Write presets** — a button. It fills that field for every LoRA and checkpoint from what this
  extension detected, using Forge's preset names (`sd`, `xl`, `flux`, ...).
- **Write detected presets automatically after every scan** — off by
  default. The same thing, on its own, at startup and after a rescan, so
  newly added models get their preset without any action.

What it will and will not touch:

- A preset that is already set to a valid name is never changed, even
  when detection disagrees.
- A missing preset, `Unknown`, and names from older Forge versions such
  as `SDXL` or `Flux` (which Forge now reads as "Unknown") are filled in.
- Every other field in the file (description, activation text, notes,
  ...) is kept. A file that cannot be read is left exactly as it is.
- A model whose architecture was not detected is skipped, and gets no
  file created for it.

The result is shown in the progress line above the cards, for example
`Presets written: 1552 set, 56 already set, 1 kept (differs from
detection)`, and the cards are rebuilt so Forge's filter sees the new
values. Presets are per architecture; sub-families are not written,
because Forge has no preset for them.

### Letting the UI preset follow the checkpoint

**Switch the UI preset to match the selected checkpoint** (off by
default): when you select a checkpoint of another architecture than the
*UI Preset* dropdown shows, the preset is switched for you, and with it
the sampler, step, CFG and size defaults. Each preset keeps its own
checkpoint: the one you just picked becomes the new preset's, and the
old preset gets back the checkpoint it had before.

### Deleting models (optional)

**Allow deleting models** (off by default) adds a
**Delete…** button to the popup that opens when you click a card's badge.
It lists the files and asks before anything happens. Confirming moves the
model and the files that belong to it (preview image, `.json`, `.txt`,
`.civitai.info`) to the Recycle Bin, or to the trash on Linux, from where
they can be restored.

**To delete many LoRAs at once**, select a type above the LoRA list, for
example *flux*. **Delete all LoRAs shown…** then appears below the list. It
takes exactly the cards you can see, so the search box narrows it further,
and the models in closed folders are left alone.
It lists every file with the total size and asks first; while it runs you
can stop it.

- Folders that are empty are removed too: after deleting one model, the
  folder it was in; after deleting many, every empty folder below the LoRA
  folder. A folder with any other file in it stays.

- Nothing is ever deleted for good. If the Recycle Bin cannot take the
  files (switched off, too full, too large, network or removable drive),
  it says so and deletes nothing.
- The selected and the loaded checkpoint cannot be deleted.
- **When other computers can reach the WebUI** (`--listen`, `--share` and
  similar), deleting needs a login: start the WebUI with
  `--gradio-auth name:password`. Everyone who can log in can then delete
  models. With a login, all other functions of this extension require it
  too. The password is only encrypted on its way if the WebUI is reached
  through `https`.
- **On Linux** the files go to the standard trash (freedesktop.org), so
  file managers show them and can restore them: `~/.local/share/Trash` for
  the drive your home folder is on, `.Trash-<user id>` at the top of any
  other drive. In a Docker container that is the top of the mounted
  volume. The question before deleting names the folder. Nothing empties
  it by itself: **the disk space is only freed once you do**.
- macOS is not supported.
- After restoring a file, press the tab's refresh
  button to see it again.

## Sub-families (optional, uses Civitai)

Architecture alone does not separate Pony, Illustrious, NoobAI and plain
SDXL: they are the same network, so their files look identical. In a
mostly-SDXL library that leaves almost nothing dimmed.

With **Look up sub-families on Civitai** switched on, the extension
learns each model's *sub-family* from Civitai's `baseModel` field and
sorts LoRA cards into three levels against the selected checkpoint:

| Level | Meaning | Appearance |
|---|---|---|
| Full match | Same sub-family, or one the compatibility table lists for this checkpoint | Normal, first |
| Related | Same architecture, sub-family not listed as a match | Lightly dimmed, middle |
| Different architecture | As before | Strongly dimmed, last |

A model with no known sub-family is never placed in the "related" level:
with no evidence against it, it is shown as a full match within its
architecture. The checkpoint dropdown keeps its two groups and adds the
sub-family as a label (`my_checkpoint   [pony]`) wherever one is known.

### What is sent, and when

The setting is **off by default**, and nothing leaves the machine while
it is off. Answers fetched while it was on are kept on disk and stay in
use; choose the **Family** matching mode to ignore sub-families. When on, the extension sends one request per model file to
`https://civitai.com/api/v1/model-versions/by-hash/<SHA-256>` — the
file's hash and nothing else. No API key is used. Requests are spaced
about one second apart. After five failed requests in a row the job
stops; it tries again at the next WebUI start, rescan or re-check.
Switching the setting off stops the job before its next request.

A model with a `<name>.civitai.info` file next to it is read from that
file instead: no hash, no request.

### The one-time cost

The lookup needs a full-file SHA-256, which means reading every model
file once. On a large library this takes a long time (it is bounded by
disk read speed), runs in the background, and never blocks the UI. Hashes
the host has already computed for checkpoints are reused. Progress is
saved as it goes (at least every 30 seconds), so closing the WebUI
part-way costs at most the file being worked on; the next start resumes.

The selected checkpoint and the LoRAs are looked up first. LoRA cards
update automatically as soon as those are done, and again when the whole
job ends; the remaining checkpoints, which take the longest, only feed
the dropdown labels. The checkpoint dropdown picks up new labels the
next time its list is rebuilt: its own refresh button, or a page reload.

### Matching modes and the compatibility table

**Strict / Mixed / Family** above the LoRA list chooses how strict a "full
match" is:

- **Strict** — only the checkpoint's own sub-family.
- **Mixed** (default) — the checkpoint's own sub-family plus whatever the
  compatibility table lists for it.
- **Family** — no split; architecture only.

The **compatibility table** is plain text, one row per checkpoint
sub-family, listing the LoRA sub-families that fully match it:

```
sdxl: sdxl
pony: pony, sdxl
illustrious: illustrious, noobai, sdxl, pony
noobai: noobai, illustrious, sdxl
```

The sub-family names the extension currently produces are `sdxl`, `pony`,
`illustrious`, `noobai`, `sd15` and `flux1`.

Read the second row as "under a Pony checkpoint, Pony and SDXL LoRAs are
full matches". A sub-family always matches itself, names are not
case-sensitive, and lines that cannot be read are ignored. Mode and table
changes take effect within a few seconds, with no rescan.

### When Civitai does not know a file

Two more things are tried, in this order:

1. **A second hash.** Tools that edit a model's embedded metadata change
   its whole-file hash. The lookup then asks again with the hash of the
   tensor data alone, which such edits do not change and Civitai also
   indexes.
2. **A guess from names** (*Guess sub-families from training metadata and
   file names*, on by default, nothing is sent): the checkpoint a LoRA was
   trained on, which most trainers record in the file, and the file's own
   name. Guesses are marked `~` on the badge. Measured against the models
   Civitai does know in the development library, the guess agreed with
   Civitai for 686 of 705 (97%); most disagreements were NoobAI versus
   Illustrious, which the default table treats as compatible anyway.

Guessing also works with the Civitai lookup switched off.

### Where sub-families come from, and when they are ignored

In order of precedence: a choice you made by hand, Civitai's answer, a
guess from names.


Civitai's answer is only ever a refinement. The architecture read from
the file itself always wins: if Civitai reports a base model of a
different architecture, that answer is discarded. Civitai supplies the
architecture only for a file whose own could not be determined at all.
Base-model names the extension does not recognise give no sub-family.

## Cache and rescanning

Classifying a large library takes real time (tens of seconds, cold), so
results are cached at:

```
cache/arch_cache.json
```

inside this extension's own folder — never in the host's `cache/`
directory. Each entry is keyed by the model's absolute path and
invalidated automatically when the file's size or modification time
changes, so replacing a file (even with the same name) is picked up
without any manual action.

The scan itself runs on a background thread, starting when the WebUI
launches; nothing in the UI blocks on it. On a **warm start** (a cache
file already exists from a previous run), the cache is also loaded
synchronously — a single JSON read — before the first render, so cards
and the checkpoint dropdown are already correctly tagged immediately,
with no need to wait for the background scan (which still runs
afterwards, to catch any file that changed since the cache was written).
On a **cold cache** — a first install, or right after using the rescan
control below — there is nothing to preload, so cards render un-dimmed
and unordered until the scan completes; the extension then automatically
refreshes the LoRA pane once, the same way clicking its own Refresh
button would, so no manual action is needed to see the result.

Civitai data lives in a second file, `cache/civitai_cache.json`, keyed
and invalidated the same way. It holds each file's hash and Civitai's
answer, including "not known to Civitai", which is remembered so the
same file is not asked about on every start. A failed request is never
remembered. Deleting this file is safe but means hashing the whole
library again.

**To force a full rescan**, either:

- Click **Rescan models** under Settings → Model Filter (see above),
  which deletes the cache file and starts a fresh background scan
  immediately, with no restart needed; or
- Manually delete `cache/arch_cache.json` and restart the WebUI.

## Checking detection accuracy offline: `tools/scan_report.py`

`tools/scan_report.py` runs the same detection logic used by the
extension over an arbitrary set of directories, without needing the
WebUI running at all — useful for auditing a library, or for verifying
a detection change before it ships.

From this extension's folder inside `extensions`, with the WebUI's own
Python:

```
../../venv/Scripts/python.exe tools/scan_report.py ../../models/Lora ../../models/Stable-diffusion
```

It prints the total scan time, a per-architecture histogram, every case
where declared metadata disagreed with tensor structure (and whether
the disagreement was resolved by the definitional override or left as
an unresolved trainer-vs-detector mismatch), and the full list of
`unknown` files by name.

## Development

Only the standard library is used, also for the tests. From this
extension's folder, with the WebUI's own Python:

```
../../venv/Scripts/python.exe -m unittest discover -s tests -t .
../../venv/Scripts/python.exe tools/smoke_script.py
node tools/check_frontend.js
```

Don't keep changes of your own in the copy under `extensions`: "Apply and
restart" resets an installed extension to its remote and discards them.

## License

[AGPL-3.0](LICENSE), the same license as the WebUI. This is an independent
extension; it is not affiliated with Forge Neo or Civitai.
