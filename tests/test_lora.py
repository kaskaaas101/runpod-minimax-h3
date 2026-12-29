"""The style LoRA slot and the save_lora action (handler.py). Runs without ComfyUI:

    python -m unittest discover -s tests

R2VA_JSON=<MiniMaxH3-Singularity-R2VA.json> also runs the real workflow.
"""
import base64
import copy
import hashlib
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.modules.setdefault("runpod", types.ModuleType("runpod"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import handler  # noqa: E402

FILES = ["MMH3-Realism-V2-base50.safetensors", "h3-realism-people-t2v-i2v-r2v.safetensors",
         "h3_character_swap_v1.5.safetensors", "mmh3-cinematic-lora-v2.safetensors"]


def graph(lora):
    return {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "PRISM_DMAD.safetensors"}},
            "2": {"class_type": "LoraLoaderModelOnly",
                  "inputs": {"lora_name": lora, "strength_model": 1, "model": ["1", 0]}},
            "3": {"class_type": "Use", "inputs": {"model": ["2", 0]}}}


class StyleLora(unittest.TestCase):
    def patch(self, g, **job):
        g = copy.deepcopy(g)
        find = lambda pat, recursive=False: ["/v/loras/" + f for f in FILES] if "/loras/" in pat else []
        with mock.patch.object(handler.glob, "glob", find):
            return handler._patch(g, job) or g

    def test_selected_lora_stays(self):
        for start in (FILES[1], FILES[3]):
            for sel, name in (("realism", FILES[1]), ("char_swap", FILES[2]), ("cinematic", FILES[3]),
                              ("MMH3-Realism-V2", FILES[0])):
                g = self.patch(graph(start), lora=sel, lora_strength=0.75, config="prism_r2va_turbo")
                self.assertEqual(g["2"]["inputs"], {"lora_name": name, "strength_model": 0.75, "model": ["1", 0]})
                self.assertEqual(g["3"]["inputs"]["model"], ["2", 0])

    def test_no_lora_is_dropped(self):
        for start in (FILES[1], FILES[3]):
            g = self.patch(graph(start), config="prism_r2va_turbo")
            self.assertNotIn("2", g)
            self.assertEqual(g["3"]["inputs"]["model"], ["1", 0])

    def test_unknown_lora_is_an_error(self):
        with self.assertRaises(RuntimeError):
            self.patch(graph(FILES[3]), lora="nope", config="prism_r2va_turbo")

    @unittest.skipUnless(os.environ.get("R2VA_JSON"), "R2VA_JSON not set")
    def test_real_workflow(self):
        g = json.loads(Path(os.environ["R2VA_JSON"]).read_text(encoding="utf-8"))
        g = self.patch(g, lora="MMH3-Realism-V2", lora_strength=0.75, config="prism_r2va_turbo")
        n = [v["inputs"] for v in g.values() if "lora_name" in v["inputs"]]
        self.assertEqual([(i["lora_name"], i["strength_model"]) for i in n], [(FILES[0], 0.75)])


class SaveLora(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        p = mock.patch.object(handler, "VOLUME_ROOT", Path(self.t.name))
        p.start()
        self.addCleanup(p.stop)
        self.raw = os.urandom(2500)
        self.sha = hashlib.sha256(self.raw).hexdigest()

    def send(self, part, sha=None, name="x.safetensors"):
        return handler._save_lora({"name": name, "part": part, "parts": 3, "offset": part * 1000,
                                   "sha256": sha or self.sha,
                                   "data": base64.b64encode(self.raw[part * 1000:(part + 1) * 1000]).decode()})

    def test_whole_file(self):
        for p in (0, 1, 1, 2):  # part 1 sent twice
            r = self.send(p)
        self.assertEqual(r["status"], "saved")
        folder = Path(self.t.name) / "models" / "loras"
        self.assertEqual([f.name for f in folder.iterdir()], ["x.safetensors"])
        self.assertEqual((folder / "x.safetensors").read_bytes(), self.raw)
        self.assertEqual(self.send(0)["status"], "saved")  # already there
        with self.assertRaises(RuntimeError):
            self.send(0, sha="0" * 64)  # never replaces another file

    def test_refusals(self):
        with self.assertRaises(RuntimeError):
            self.send(1)  # a gap
        for bad in ("../x.safetensors", "a/x.safetensors", "x.py", ".x.safetensors"):
            with self.assertRaises(ValueError):
                self.send(0, name=bad)
        for p in (0, 1):
            self.send(p, sha="0" * 64)
        with self.assertRaises(RuntimeError):
            self.send(2, sha="0" * 64)
        self.assertEqual(list((Path(self.t.name) / "models" / "loras").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
