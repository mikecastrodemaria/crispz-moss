"""Lot 5: the local alternatives to the cloud functions. Remove BG (rembg) saves a
transparent PNG with its metadata; nothing leaves the machine."""
import json
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cz_ui  # noqa: E402


def test_remove_bg_saves_a_transparent_png_with_metadata(tmp_path, monkeypatch):
    import cz_imageio
    monkeypatch.setitem(cz_imageio.CONFIG, "date_subfolders", False)
    monkeypatch.setattr(cz_ui, "_remove_bg",
                        lambda im: Image.new("RGBA", im.size, (0, 0, 0, 0)))
    imgs, msg, hist, _ = cz_ui._ui_remove_bg(Image.new("RGB", (40, 30)), [], "custom",
                                             str(tmp_path))
    assert imgs[0].mode == "RGBA" and "locally" in msg and hist[0] is imgs[0]
    pngs = [p for p in os.listdir(tmp_path) if p.endswith(".png")]
    assert len(pngs) == 1
    meta = json.load(open(tmp_path / (pngs[0] + ".json")))
    assert meta["local"] is True and meta["tool"].startswith("rembg")


def test_remove_bg_failure_is_said(monkeypatch):
    def boom(im):
        raise RuntimeError("rembg not installed. pip install rembg")
    monkeypatch.setattr(cz_ui, "_remove_bg", boom)
    imgs, msg, _, _ = cz_ui._ui_remove_bg(Image.new("RGB", (8, 8)), [], "display", "")
    assert imgs == [] and "rembg not installed" in msg


def test_the_edit_tab_and_input_mode_are_offered():
    """Lot 4b: the 'Edit (references)' tab and input mode are offered (the Moss-Image-Edit
    LoRA path), next to the Edit in crispz-flux3 hand-over; the tab says what the LoRA
    is and that its weights carry no stated licence."""
    import gradio as gr
    demo = cz_ui.build_ui()
    tabs = {b.label: b.visible for b in demo.blocks.values() if isinstance(b, gr.Tab)}
    assert tabs.get(cz_ui.EDIT_MODE) is True
    assert tabs.get("Edit in crispz-flux3") is True and tabs.get("Vectorize (SVG)") is True
    # 23/12/2026: the mode radio is hidden, the mode follows the open tab (the radio
    # stays for _ui_generate, the queue and the XYZ grids); the tab and the img2img mode
    # share their name.
    radios = [b for b in demo.blocks.values()
              if isinstance(b, gr.Radio) and b.label == "Input mode"]
    assert radios and radios[0].visible is False and cz_ui.EDIT_MODE in radios[0].choices[1]
    assert tabs.get(cz_ui.IMG2IMG_MODE) is True and "Upscale or img2img" not in tabs
    wired = [d for d in demo.fns.values() if getattr(d, "fn", None) is cz_ui._ui_input_tab_mode]
    assert len(wired) == 1 and all(isinstance(demo.blocks[t[0]], gr.Tabs) and t[1] == "select"
                                   for t in wired[0].targets)
    assert cz_ui._ui_input_tab_mode(gr.SelectData(None, {"value": cz_ui.EDIT_MODE, "index": 7})) \
        == cz_ui.EDIT_MODE
    assert cz_ui._ui_input_tab_mode(gr.SelectData(None, {"value": "Describe", "index": 1})) \
        == cz_ui.IMG2IMG_MODE
    texts = " ".join(str(getattr(b, "value", "")) for b in demo.blocks.values()
                     if isinstance(b, gr.Markdown))
    assert "Moss-Image-Edit LoRA" in texts and "no licence" in texts
    # the output size switch (Ref 1's size, or the Settings width / height), off by default
    boxes = [b for b in demo.blocks.values()
             if isinstance(b, gr.Checkbox) and b.label == "Output size from Settings"]
    assert len(boxes) == 1 and boxes[0].value is False and "Ref 1" in boxes[0].info


def test_no_visible_flux3_or_ideogram_wording_in_the_ui():
    """The inherited FLUX.3 and Ideogram wording stays only in hidden components and
    comments (a visible mention of Ideogram is allowed only to name crispz-ideogram as
    the studio that runs a refused file, or Ideogram LoRAs as refused; the Compare in
    crispz-ideogram tab, which named Ideogram 4, is gone since 23/12/2026)."""
    import gradio as gr
    demo = cz_ui.build_ui()
    parents = {}
    for b in demo.blocks.values():
        for c in getattr(b, "children", []) or []:
            parents[c._id] = b

    def shown(b):
        while b is not None:
            if getattr(b, "visible", True) is False:
                return False
            b = parents.get(b._id)
        return True
    bad = []
    for b in demo.blocks.values():
        if not shown(b):
            continue
        for attr in ("label", "info", "placeholder", "value"):
            v = getattr(b, attr, None)
            if not isinstance(v, str):
                continue
            plain = v.replace("crispz-ideogram", "").replace("Ideogram LoRAs", "")
            if "FLUX.3" in v or "FLUX 3" in v or "ideogram" in plain.lower():
                bad.append(f"{type(b).__name__}.{attr}: {v[:80]}")
    assert not bad, bad


def test_the_edit_ready_message_names_the_effective_checkpoint(monkeypatch):
    """22/12/2026: 'Check edit model availability' quoted BASE_REPO whatever checkpoint
    was selected (a Jib Mix user read 'OpenMOSS-Team/MOSS-Image-SFT'), and the Edit
    model dropdown answered 'Edit model set ... (applied on the next edit)' for a value
    it ignored on the spot. Both now name the model the next edit really runs."""
    import cz_edit_loras
    import cz_pipeline
    monkeypatch.setattr(cz_edit_loras, "available_path",
                        lambda name, index=None: "/m/loras/moss-image-edit.safetensors")
    monkeypatch.setattr(cz_pipeline, "ZIMAGE_TRANSFORMER", "D:/ckpt/Jib_Mix_Moss_V4.safetensors")
    msg = cz_pipeline.check_omni_available()
    assert "today `Jib_Mix_Moss_V4.safetensors`" in msg
    assert cz_pipeline.BASE_REPO in msg and "single-file" in msg   # the base lends VAE + encoder
    assert cz_pipeline.effective_model_label() == "Jib_Mix_Moss_V4.safetensors"
    monkeypatch.setattr(cz_pipeline, "ZIMAGE_TRANSFORMER", None)
    msg = cz_pipeline.check_omni_available()
    assert f"today `{cz_pipeline.BASE_REPO}`" in msg and "single-file" not in msg
    # The dropdown: a foreign value is refused in so many words, the current one is
    # acknowledged; OMNI_MODEL never leaves BASE_REPO.
    monkeypatch.setattr(cz_ui, "_save_prefs_keys", lambda d: None)
    note = cz_ui._ui_set_omni_model("someone/other-edit-model")
    assert note.startswith("Ignored") and "Models tab" in note
    assert cz_pipeline.OMNI_MODEL == cz_pipeline.BASE_REPO
    note = cz_ui._ui_set_omni_model(cz_pipeline.BASE_REPO)
    assert note.startswith("Edit model = the current checkpoint")
    # The settings accordion: no FLUX.3 left, the button has the same name as in the
    # Edit tab, the field shows the effective model.
    import gradio as gr
    demo = cz_ui.build_ui()
    labels = [getattr(b, "value", None) for b in demo.blocks.values() if isinstance(b, gr.Button)]
    assert labels.count("Check edit model availability") == 2
    assert "Check Omni availability" not in labels
