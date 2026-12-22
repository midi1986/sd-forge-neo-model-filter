"""Smoke test for scripts/model_filter.py.

The unit tests never import the script, because it imports the host. This
loads it against stand-in host modules and calls its entry points, which
catches NameError / TypeError / ordering mistakes before a WebUI restart
does:

    <webui>/venv/Scripts/python.exe tools/smoke_script.py

Prints one line per step and ends with "SMOKE OK". It proves the script
runs, not that the host behaves as the stand-ins do: it is no substitute
for a check in the real WebUI.
"""

import importlib.util
import os
import sys
import tempfile
import types
from unittest import mock

import fastapi
from fastapi.testclient import TestClient

repo = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo)

tmp = tempfile.mkdtemp()
models = os.path.join(tmp, "models")
os.makedirs(os.path.join(models, "Lora"))
os.makedirs(os.path.join(models, "Stable-diffusion"))


class Opts(types.SimpleNamespace):
    def __init__(self):
        super().__init__(sd_model_checkpoint="X/thing.safetensors", forge_preset="SDXL", forge_preset_models={})
        self.labels = {}
        self.changed = {}

    def add_option(self, key, info):
        self.labels[key] = info
        if not getattr(info, "do_not_save", False):
            setattr(self, key, info.default)

    def onchange(self, key, fn, call=True):
        self.changed[key] = fn

    def set(self, key, value):
        setattr(self, key, value)
        return True

    def save(self, filename):
        self.saved = getattr(self, "saved", []) + [filename]


class OptionInfo:
    def __init__(self, default=None, label="", component=None, component_args=None, refresh=None, section=None, **kw):
        self.default, self.label, self.refresh, self.section = default, label, refresh, section
        self.do_not_save = False
        self.comment_after = ""

    def info(self, text):
        self.comment_after += text
        return self


class OptionHTML(OptionInfo):
    def __init__(self, text):
        super().__init__(str(text).strip())
        self.do_not_save = True


opts = Opts()
shared = types.SimpleNamespace(opts=opts, OptionInfo=OptionInfo, cmd_opts=types.SimpleNamespace(disable_preset=[]))
callbacks = {}
script_callbacks = types.SimpleNamespace(
    on_ui_settings=lambda fn: callbacks.setdefault("ui_settings", fn),
    on_app_started=lambda fn: callbacks.setdefault("app_started", fn),
    on_before_ui=lambda fn: callbacks.setdefault("before_ui", fn),
    on_after_component=lambda fn: callbacks.setdefault("after_component", fn),
)
checkpoint = types.SimpleNamespace(filename=os.path.join(models, "Stable-diffusion", "thing.safetensors"), name="thing", sha256=None)
sd_models = types.SimpleNamespace(get_closet_checkpoint_match=lambda title: checkpoint, checkpoints_list={"t": checkpoint})
ui_extra_networks = types.SimpleNamespace(extra_pages=[], register_page=lambda page: None)
main_entry = types.SimpleNamespace(
    model_choices=lambda: (["X/thing.safetensors"], []),
    ALL_PRESETS={"SDXL": types.SimpleNamespace(arch="xl"), "My Flux": types.SimpleNamespace(arch="flux")},
)
main_entry.refresh_models = lambda: main_entry.model_choices()
presets = types.SimpleNamespace(PresetArch=types.SimpleNamespace(choices=lambda: ["sd", "xl", "flux"]))

modules = types.ModuleType("modules")
modules.shared, modules.script_callbacks, modules.sd_models = shared, script_callbacks, sd_models
modules.ui_extra_networks = ui_extra_networks
modules.paths = types.SimpleNamespace(models_path=models)
modules.options = types.SimpleNamespace(OptionHTML=OptionHTML)
modules_forge = types.ModuleType("modules_forge")
modules_forge.main_entry, modules_forge.presets = main_entry, presets
gradio = mock.MagicMock()
gradio.skip = lambda: "SKIP"
gradio.update = lambda **kw: ("UPDATE", kw)

sys.modules.update({
    "modules": modules, "modules.shared": shared, "modules.script_callbacks": script_callbacks,
    "modules.sd_models": sd_models, "modules.ui_extra_networks": ui_extra_networks, "modules.paths": modules.paths,
    "modules.options": modules.options, "modules_forge": modules_forge, "modules_forge.main_entry": main_entry,
    "modules_forge.presets": presets, "gradio": gradio,
})

spec = importlib.util.spec_from_file_location("model_filter_script", os.path.join(repo, "scripts", "model_filter.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)
script.CACHE_PATH = os.path.join(tmp, "cache", "arch_cache.json")
script.CIVITAI_CACHE_PATH = os.path.join(tmp, "cache", "civitai_cache.json")
script.OVERRIDES_PATH = os.path.join(tmp, "cache", "overrides.json")

from lib_model_filter import state  # noqa: E402

print("callbacks registered:", sorted(callbacks))
callbacks["ui_settings"]()
print("settings:", len(opts.labels), "entries; html blocks:", sum(1 for v in opts.labels.values() if v.do_not_save))
print("every real setting has help:", all(v.comment_after for v in opts.labels.values() if not v.do_not_save and v.section[0]))
# the switches above the LoRA list: settings of their own, not on the page
switches = {k for k, v in opts.labels.items() if v.section[0] is None}
assert switches == set(script._OPTIONS.values()), switches
shared.config_filename = "config.json"
assert state.STATE.options() == {"dim": True, "last": True, "hide": False, "mode": "Mixed"}, state.STATE.options()
assert state.STATE.set_option("hide", True) and opts.model_filter_unfit_hide is True and opts.saved == ["config.json"]
assert state.STATE.set_option("hide", True) and opts.saved == ["config.json"], "saves only real changes"
assert state.STATE.set_option("mode", "Family") and script._filter_config()[1] == "Family"
assert not state.STATE.set_option("mode", "x") and state.STATE.set_option("hide", False) and state.STATE.set_option("mode", "Mixed")
assert not any(v.refresh for v in opts.labels.values()), "no setting hides its action behind a refresh icon"
actions = {k: v for k, v in opts.labels.items() if k.startswith("model_filter_action_")}
assert all(v.do_not_save for v in actions.values()) and len(actions) == 3
wired = {}
for key, info in actions.items():
    gradio.reset_mock()
    shown = info.component(label="", value=info.default, elem_id="setting_" + key)
    assert shown is gradio.HTML.return_value, "the host updates the component it gets back"
    assert gradio.HTML.call_args.kwargs["value"] == info.default
    wired[gradio.Button.call_args.args[0]] = gradio.Button.return_value.click.call_args.kwargs["fn"]
gradio.reset_mock()
print("buttons:", sorted(wired))
with mock.patch.object(script, "rescan") as rescan:
    wired["Rescan models"]()
assert rescan.called and gradio.Info.called
gradio.reset_mock()
for result, told in (("2 set", gradio.Info), (None, gradio.Warning)):
    with mock.patch.object(script, "_write_presets_now", return_value=result):
        wired["Write presets"]()
    assert told.called, result
gradio.reset_mock()
with mock.patch.object(script.threading if hasattr(script, "threading") else __import__("threading"), "Thread") as thread:
    opts.model_filter_civitai_enabled = False
    wired["Ask Civitai again"]()
    assert gradio.Warning.called and not gradio.Info.called and not thread.called
    opts.model_filter_civitai_enabled = True
    wired["Ask Civitai again"]()
    assert gradio.Info.called and thread.called
opts.model_filter_civitai_enabled = False
gradio.reset_mock()
callbacks["before_ui"]()
print("refresh_models wrapped:", main_entry.refresh_models is not None and main_entry.refresh_models()[0])
print("filter config:", script._filter_config()[:2], "+", type(script._filter_config()[2]).__name__, script._filter_config()[3])
print("current arch:", script._current_arch(), "| current path ok:", script._current_path() == checkpoint.filename)
print("sub of title:", repr(script._sub_of_title("X/thing.safetensors")))

# the endpoints follow the host's login; /login_check as Gradio has it
app = fastapi.FastAPI()
app.auth, app.auth_dependency = None, None


def current_user(request: fastapi.Request):
    return "me" if request.cookies.get("token") == "t" else None


@app.get("/login_check")
def login_check(user=fastapi.Depends(current_user)):
    if app.auth is not None and user is None:
        raise fastapi.HTTPException(401)


with mock.patch.object(script.scan, "start_background_scan") as scan_start:
    callbacks["app_started"](None, app)
paths = sorted(r.path for r in app.routes if r.path.startswith("/sd-forge-model-filter/"))
print("routes:", [p.rsplit("/", 1)[1] for p in paths])
anyone, member = TestClient(app), TestClient(app, cookies={"token": "t"})


def codes(client):
    found = set()
    for path in paths:
        method = "GET" if path.endswith(("/state", "/info")) else "POST"
        found.add(client.request(method, path, json={} if method == "POST" else None).status_code)
    return found


assert len(paths) == 8 and script._LOGIN is False
assert codes(anyone) == {200}, "without a login nothing changes"
app.auth = {"me": "secret"}
assert codes(anyone) == {401} and codes(member) == {200}, (codes(anyone), codes(member))
for kind in ("text/plain", None):
    sent = member.post(paths[1], content=b"{}", headers={"content-type": kind} if kind else {})
    assert sent.status_code == 415, "another web page must not be able to use the login"
print("login check ok")
print("scan started with on_done:", callable(scan_start.call_args.kwargs["on_done"]))
scan_start.call_args.kwargs["on_done"]({checkpoint.filename: "flux"})
print("scan done -> arch_for:", state.STATE.arch_for(checkpoint.filename), "| snapshot keys:", len(state.STATE.snapshot()))

# preset switch: checkpoint is flux, preset SDXL
print("preset arch:", state.STATE.snapshot()["preset_arch"])
assert state.STATE.snapshot()["preset_arch"] == "xl"
opts.model_filter_auto_preset_switch = False
print("preset switch (off):", script._apply_preset())
opts.model_filter_auto_preset_switch = True
switched = script._apply_preset()
print("preset switch (on):", switched, "| forge_preset_models:", opts.forge_preset_models)
assert switched == ("UPDATE", {"value": "My Flux"})
assert opts.forge_preset_models == {"My Flux": {"checkpoint": "X/thing.safetensors"}}
component = mock.MagicMock()
callbacks["after_component"](component, elem_id="something_else")
print("button for other component:", gradio.Button.called)
callbacks["after_component"](component, elem_id="forge_ui_preset")
print("button for preset dropdown:", gradio.Button.called, "| wired to it:", gradio.Button.return_value.click.call_args.kwargs["outputs"] == [component])

# presets writer and details/override plumbing
script._write_presets_now()
print("notice:", state.STATE.notice)
print("details for unknown file:", script._civitai_details(checkpoint.filename))
script._save_overrides({checkpoint.filename: ("xl", "pony")})
print("overrides saved:", os.path.exists(script.OVERRIDES_PATH))
# deleting: off by default, on a WebUI others can reach only with a login,
# never the checkpoint in use, and the host's own list is refreshed
assert opts.model_filter_allow_delete is False and not script._delete_allowed()
opts.model_filter_allow_delete = True
assert script._delete_allowed()
assert "login" in script._delete_denied(), "must stay off when the host does not say it is local"
shared.cmd_opts.disable_extension_access = True
assert "login" in script._delete_denied() and not state.STATE.can_delete()
shared.cmd_opts.disable_extension_access = False
assert script._delete_denied() is None and state.STATE.can_delete()
shared.cmd_opts.disable_extension_access = True
with_login, no_check = fastapi.FastAPI(), fastapi.FastAPI()
with_login.get("/login_check")(login_check)
with_login.auth = no_check.auth = {"me": "secret"}
script._add_routes(with_login)
assert script._delete_denied() is None and state.STATE.can_delete()
script._add_routes(no_check)
assert "login" in script._delete_denied(), "a login that cannot be checked is none"
script._add_routes(app)
app.auth = None
script._add_routes(app)
assert "login" in script._delete_denied()
shared.cmd_opts.disable_extension_access = False
sd_models.model_data = types.SimpleNamespace(forge_loading_parameters={})
assert "selected" in script._in_use(checkpoint.filename)
other = os.path.join(script.model_roots()[1], "other.safetensors")
assert script._in_use(other) is None
sd_models.model_data.forge_loading_parameters["checkpoint_info"] = types.SimpleNamespace(filename=other)
assert "loaded" in script._in_use(other)
refreshed = []
pages = [types.SimpleNamespace(name=n, refresh=lambda n=n: refreshed.append(n)) for n in ("lora", "checkpoints", "x")]
with mock.patch.object(sys.modules["modules"].ui_extra_networks, "extra_pages", pages):
    script._after_delete(os.path.join(script.model_roots()[0], "a.safetensors"))
    script._after_delete(other)
assert refreshed == ["lora", "checkpoints"], refreshed
print("delete guards ok")
print("compat table cached:", script._filter_config()[2] is script._filter_config()[2])
with mock.patch.object(script.civitai.RUNNER, "start", return_value=True) as start:
    opts.model_filter_civitai_enabled = True
    script._start_civitai_lookup()
    print("lookup start called:", start.called, "| kwargs:", sorted(start.call_args.kwargs))
print("SMOKE OK")
