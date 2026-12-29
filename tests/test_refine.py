"""The second pass (job["refine"], handler.py). Runs without ComfyUI:

    python -m unittest discover -s tests

R2VA_JSON=<MiniMaxH3-Singularity-R2VA.json> runs the real workflow;
COMFY_SRC=<ComfyUI checkout> also checks every added node against its schema.
"""
import base64
import copy
import json
import os
import re
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.modules.setdefault("runpod", types.ModuleType("runpod"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import handler  # noqa: E402

UP = "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"
FILES = {"loras": ["MMH3-Realism-V2-base50.safetensors"], "latent_upscale_models": [UP],
         "unet": [], "diffusion_models": ["PRISM_DMAD_PDMD_int8.safetensors"]}
JOB = {"config": "prism_r2va_turbo", "video_size": "768x1344", "seed": 7, "upscale": False, "rife": False,
       "lora": "MMH3-Realism-V2", "lora_strength": 0.75, "prompt": "a", "images": ["anBn"],
       "audio": base64.b64encode(b"x").decode(), "audio_mode": "lipsync", "keep_audio": True}


@unittest.skipUnless(os.environ.get("R2VA_JSON"), "R2VA_JSON not set")
class SecondPass(unittest.TestCase):
    def patch(self, files=FILES, **job):
        g = json.loads(Path(os.environ["R2VA_JSON"]).read_text(encoding="utf-8"))
        find = lambda pat, recursive=False: [f"/v/{k}/{f}" for k, v in files.items() if f"/{k}/" in pat for f in v]
        with mock.patch.object(handler.glob, "glob", find), \
                mock.patch.object(handler, "_upload", lambda name, data: name), \
                mock.patch.object(handler, "_prepare_audio", lambda job: (b"x", "mp3", 4.458) if job.get("audio") else None):
            return handler._patch(g, {**JOB, "job_name": "t", **job})

    def one(self, g, cls, second=False):
        hit = [n for k, n in g.items() if n["class_type"] == cls and k.startswith("refine_") == second]
        self.assertEqual(len(hit), 1, cls)
        return hit[0]["inputs"]

    def test_off_leaves_the_graph_alone(self):
        g = self.patch()
        self.assertEqual(g, self.patch(refine=False))
        self.assertFalse([k for k in g if k.startswith("refine_")])

    def test_wiring(self):
        before, g = self.patch(), self.patch(refine=True)
        first = next(k for k, n in g.items() if n["class_type"] == "SamplerCustomAdvanced" and not k.startswith("refine_"))
        # the first pass is untouched
        for k, n in before.items():
            if n["class_type"] not in ("VAEDecode", "VHS_VideoCombine"):
                self.assertEqual(n, g[k], k)
        up = self.one(g, "MiniMaxH3LatentUpscaleWithModel", True)
        self.assertEqual((up["samples"], up["width"], up["height"]), ([first, 0], 1152, 2016))
        gen, guide = self.one(g, "MiniMaxH3ReferenceToVideo", True), self.one(g, "MiniMaxH3AddGuide", True)
        self.assertEqual((gen["width"], gen["height"]), (1152, 2016))
        one = self.one(g, "MiniMaxH3ReferenceToVideo")
        self.assertEqual({k: v for k, v in gen.items() if k not in ("width", "height")},
                         {k: v for k, v in one.items() if k not in ("width", "height")})
        self.assertEqual(guide["audio"], self.one(g, "MiniMaxH3AddGuide")["audio"])
        self.assertEqual(g[guide["positive"][0]]["inputs"], gen)
        # the same model as pass one: the skin LoRA is in it
        self.assertEqual(self.one(g, "BasicGuider", True)["model"], self.one(g, "BasicGuider")["model"])
        s = self.one(g, "BasicScheduler", True)
        self.assertEqual((s["scheduler"], s["steps"], s["denoise"]), ("simple", 4, 0.3))
        self.assertEqual(self.one(g, "BasicScheduler")["steps"], 8)
        self.assertEqual(self.one(g, "VAEDecode")["samples"], ["refine_sampler", 0])
        self.assertEqual(self.one(g, "VAEDecodeAudio")["samples"], [first, 0])
        v = self.one(g, "VHS_VideoCombine")
        self.assertEqual((v["format"], v["audio"][0]), ("video/h265-mp4", "job_audio"))
        # every link lands on a node, and nothing loops
        def walk(k, path=()):
            self.assertNotIn(k, path)
            for x in g[k]["inputs"].values():
                if isinstance(x, list) and len(x) == 2 and isinstance(x[1], int):
                    self.assertIn(x[0], g)
                    walk(x[0], path + (k,))
        walk(next(k for k, n in g.items() if n["class_type"] == "VHS_VideoCombine"))

    def test_sizes(self):
        for size, scale, want in (("1344x768", True, (2016, 1152)), ("768x1344", 2, (1536, 2688)), ("768x1344 (9:16)", 1.25, (960, 1664))):
            up = self.one(self.patch(refine=scale, video_size=size), "MiniMaxH3LatentUpscaleWithModel", True)
            self.assertEqual((up["width"], up["height"]), want)

    def test_errors(self):
        for job in ({"refine": 3}, {"refine": 1}, {"refine": True, "video_size": "auto"}, {"refine": True, "refine_steps": 99}):
            with self.assertRaises(ValueError):
                self.patch(**job)
        with self.assertRaises(RuntimeError):
            self.patch(files={**FILES, "latent_upscale_models": []}, refine=True)

    @unittest.skipUnless(os.environ.get("COMFY_SRC"), "COMFY_SRC not set")
    def test_node_inputs_exist(self):
        src = "\n".join(p.read_text(encoding="utf-8") for p in Path(os.environ["COMFY_SRC"]).glob("nodes_*.py"))
        for k, n in self.patch(refine=True).items():
            if not k.startswith("refine_"):
                continue
            m = re.search(r'node_id="%s".*?outputs=' % n["class_type"], src, re.S)
            self.assertIsNotNone(m, n["class_type"])
            known = set(re.findall(r'\.Input\(\s*"(\w+)"', m.group(0)))
            self.assertEqual({i.split(".")[0] for i in n["inputs"]} - known, set(), n["class_type"])


if __name__ == "__main__":
    unittest.main()
