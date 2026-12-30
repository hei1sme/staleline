"""Score the images of VisA and RobustAD with two frozen detectors. Runs once, on a GPU, as one file.

Detector: how far is the most unusual patch of an image from a memory of normal patches? This is the idea of
PatchCore (Roth et al., 2022) and AnomalyDINO (Damm et al., 2025), written here in short form: random instead of
coreset sampling, no score re-weighting. Output: scores.csv.gz with one line per image, change and detector.
"""

import csv
import gzip
import hashlib
import io
import json
import os
import platform
import random
import re
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

OUT = Path(os.environ["HEI_OUT"])
DEVICE = os.environ["HEI_DEVICE"]
SMOKE = os.environ["HEI_DATASET"].endswith("smoke")
SIZE, MEMORY_IMAGES, MEMORY_PATCHES = 448, 100, 20_000
if SMOKE:
    SIZE, MEMORY_IMAGES, MEMORY_PATCHES = 224, 6, 1_000
VISA = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
VISA_OBJECTS = {"candle": "dev", "pcb1": "dev", "cashew": "test", "macaroni1": "test", "pcb3": "test", "pipe_fryum": "test"}
ROBUST, ROBUST_REVISION = "AmazonScience/RobustAD", "82c642b2d18be60f2dab104f8dd4dea1f4ccfacb"
CHANGES = {"dev": ["darker", "brighter"], "test": ["warm", "side", "defocus", "noise"]}
DINO, DINO_REVISION = "hf_hub:timm/vit_small_patch14_dinov2.lvd142m", "4610ca143709d58a633b6397a74412c2c3842454"


def change(x, kind, generator):
    """Change a batch of images with values in 0..1."""
    if kind == "darker":
        return x * 0.6
    if kind == "brighter":
        return (1.15 * x.clamp(min=1e-6) ** 0.6).clamp(0, 1)
    if kind == "warm":
        return (x * torch.tensor([1.15, 1.0, 0.75], device=x.device).view(1, 3, 1, 1)).clamp(0, 1)
    if kind == "side":
        return (x * torch.linspace(1.25, 0.55, x.shape[-1], device=x.device)).clamp(0, 1)
    if kind == "defocus":
        return torchvision.transforms.functional.gaussian_blur(x, 9, 1.5)
    if kind == "noise":
        return (x + 0.06 * torch.randn(x.shape, generator=generator).to(x.device)).clamp(0, 1)
    return x


class Dino:
    def __init__(self):
        name = f"{DINO}@{DINO_REVISION}"
        self.model = timm.create_model(name, pretrained=True, num_classes=0, img_size=SIZE).eval().to(DEVICE)

    def __call__(self, x):
        out = self.model.forward_features(x)[:, self.model.num_prefix_tokens :]
        return F.normalize(out, dim=-1)


class Wide:
    def __init__(self):
        weights = torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1
        m = torchvision.models.wide_resnet50_2(weights=weights).eval().to(DEVICE)
        self.stem = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1)
        self.two, self.three = m.layer2, m.layer3

    def __call__(self, x):
        x = F.interpolate(x, size=256, mode="bilinear", antialias=True, align_corners=False)
        a = self.two(self.stem(x))
        b = F.interpolate(self.three(a), size=a.shape[-2:], mode="bilinear", align_corners=False)
        a, b = F.avg_pool2d(a, 3, 1, 1), F.avg_pool2d(b, 3, 1, 1)
        return torch.cat([a, b], 1).flatten(2).transpose(1, 2)


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@torch.inference_mode()
def features(model, images, kind="none", batch=16):
    generator = torch.Generator().manual_seed(0)
    for i in range(0, len(images), batch):
        x = torch.from_numpy(np.stack(images[i : i + batch])).to(DEVICE).permute(0, 3, 1, 2).float() / 255
        x = change(x, kind, generator)
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            yield model((x - MEAN.to(DEVICE)) / STD.to(DEVICE)).float()


@torch.inference_mode()
def build_memory(model, images):
    patches = torch.cat([f.flatten(0, 1).cpu() for f in features(model, images)])
    keep = torch.randperm(len(patches), generator=torch.Generator().manual_seed(0))[:MEMORY_PATCHES]
    return patches[keep].to(DEVICE)


@torch.inference_mode()
def score(model, memory, images, kind="none"):
    out = []
    for f in features(model, images, kind):
        for one in f:
            out.append(torch.cdist(one, memory).min(1).values.max().item())
    return out


def small(data):
    image = Image.open(io.BytesIO(data))
    image.draft("RGB", (SIZE * 2, SIZE * 2))
    return np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC))


def read(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(2 + 3 * k)


def load_visa():
    """Read the archive as a stream and keep small copies of the objects we use."""
    found = {o: {"normal": {}, "defect": {}} for o in VISA_OBJECTS}
    with urllib.request.urlopen(VISA, timeout=120) as r, tarfile.open(fileobj=r, mode="r|") as tar, \
            ThreadPoolExecutor(4) as pool:
        for member in tar:
            m = re.fullmatch(r"(?:VisA/)?(\w+)/Data/Images/(Normal|Anomaly)/([\w-]+)\.JPG", member.name)
            if not m or m[1] not in found:
                continue
            kind = "normal" if m[2] == "Normal" else "defect"
            data = tar.extractfile(member).read()
            found[m[1]][kind][m[3]] = pool.submit(small, data)
            if SMOKE and len(found["candle"]["defect"]) >= 24:  # the smoke test only checks that the code runs
                found["candle"]["normal"] = dict(list(found["candle"]["defect"].items())[5:])
                break
        return {o: {k: {n: f.result() for n, f in v.items()} for k, v in d.items()} for o, d in found.items()}


def load_robust():
    url = f"https://huggingface.co/api/datasets/{ROBUST}/tree/{ROBUST_REVISION}?recursive=true&limit=1000"
    paths = []
    while url:
        with urllib.request.urlopen(url, timeout=60) as r:
            paths += [f["path"] for f in json.load(r) if f["type"] == "file"]
            nxt = re.search(r'<([^>]+)>; rel="next"', r.headers.get("Link") or "")
        url = nxt and nxt[1]
    pattern = re.compile(r"(MetalParts|PCB)/\w+_dir_(train|test\d)/(normal|anomaly)/(.+)\.jpg")
    todo = [m for m in map(pattern.fullmatch, sorted(paths)) if m]
    if SMOKE:
        todo = [m for m in todo if m[1] == "MetalParts" and m[2] in ("train", "test1")][::24]

    def get(m):
        path = urllib.parse.quote(m[0])
        return m, small(read(f"https://huggingface.co/datasets/{ROBUST}/resolve/{ROBUST_REVISION}/{path}"))

    found = {}
    with ThreadPoolExecutor(8) as pool:
        for m, image in pool.map(get, todo):
            kind = "normal" if m[3] == "normal" else "defect"
            found.setdefault(m[1], {}).setdefault(m[2], {"normal": {}, "defect": {}})[kind][m[4]] = image
    return found


def main():
    start = time.time()
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.submit(load_visa), pool.submit(load_robust)
        visa, robust = a.result(), b.result()
    print(f"loaded in {time.time() - start:.0f} s", flush=True)
    rows, counts = [], {}
    for detector, make in (("dinov2-s", Dino), ("wide-resnet50", Wide)):
        model = make()
        for name, images in visa.items():
            if not images["normal"]:
                continue
            normal = sorted(images["normal"])
            random.Random(0).shuffle(normal)
            normal = normal[: 20 if SMOKE else 500]
            memory = build_memory(model, [images["normal"][n] for n in normal[:MEMORY_IMAGES]])
            for kind in ["none", *CHANGES[VISA_OBJECTS[name]]]:
                for label, names in (("normal", normal[MEMORY_IMAGES:]), ("defect", sorted(images["defect"])[: 5 if SMOKE else None])):
                    values = score(model, memory, [images[label][n] for n in names], kind)
                    rows += [("visa", name, kind, label, n, detector, f"{v:.6g}") for n, v in zip(names, values)]
                    counts[f"visa/{name}/{kind}/{label}"] = len(names)
            print(detector, name, f"{time.time() - start:.0f} s", flush=True)
        for name, sets in robust.items():
            normal = sorted(sets["train"]["normal"])
            random.Random(0).shuffle(normal)
            half = len(normal) // 2
            memory = build_memory(model, [sets["train"]["normal"][n] for n in normal[:half]])
            for part, images in sets.items():
                for label, group in images.items():
                    names = normal[half:] if (part, label) == ("train", "normal") else sorted(group)
                    values = score(model, memory, [group[n] for n in names]) if names else []
                    rows += [("robustad", name, part, label, n, detector, f"{v:.6g}") for n, v in zip(names, values)]
                    counts[f"robustad/{name}/{part}/{label}"] = len(names)
            print(detector, name, f"{time.time() - start:.0f} s", flush=True)
        del model
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["data", "object", "change", "label", "image", "detector", "score"])
    writer.writerows(rows)
    with gzip.GzipFile(OUT / "scores.csv.gz", "wb", mtime=0) as f:
        f.write(buffer.getvalue().encode())
    with zipfile.ZipFile(OUT / "small.zip", "w") as z:  # small copies for the example page
        for name in ("candle", "pcb1"):
            for label, group in visa[name].items():
                for n in sorted(group)[: 5 if SMOKE else 260 if label == "normal" else 60]:
                    b = io.BytesIO()
                    Image.fromarray(group[n]).resize((224, 224), Image.Resampling.LANCZOS).save(b, "JPEG", quality=82)
                    z.writestr(f"{name}/{label}/{n}.jpg", b.getvalue())
    hashes = {n: hashlib.sha256((OUT / n).read_bytes()).hexdigest() for n in ("scores.csv.gz", "small.zip")}
    hardware = torch.cuda.get_device_name() if DEVICE == "cuda" else platform.machine()
    result = {
        "schema": 1, "run_id": os.environ["HEI_RUN_ID"], "dataset": os.environ["HEI_DATASET"],
        "compatibility": os.environ["HEI_COMPATIBILITY"], "seed": int(os.environ["HEI_SEED"]),
        "epoch": int(os.environ["HEI_EPOCHS"]),
        "runtime": {"python": platform.python_version(), "torch": str(torch.__version__), "timm": timm.__version__,
                    "cuda": torch.version.cuda, "device": DEVICE, "hardware": hardware},
        "metrics": {"scores": len(rows), "seconds": round(time.time() - start, 1)},
        "counts": counts, "artifacts": hashes,
    }
    (OUT / "result.tmp").write_text(json.dumps(result, allow_nan=False) + "\n")
    (OUT / "result.tmp").replace(OUT / "result.json")


main()
