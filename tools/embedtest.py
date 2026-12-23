"""Would a pretrained audio embedding agree with the user's ears better than match_audio's score? Replays the same blind
rounds as tools/eartest.py (same notes, same placement in each example), embeds every note with pretrained models and
writes eartest-style JSON whose terms are embedding distances, one per model and layer.

Needs torch + transformers + panns_inference, kept out of the project venv:
    python3 -m venv ~/.cache/mcpsynth-embed
    ~/.cache/mcpsynth-embed/bin/pip install torch torchaudio transformers panns_inference scipy
    ~/.cache/mcpsynth-embed/bin/python tools/embedtest.py OUT.json [--models panns,clap,ast,mert]
    .venv/bin/python tools/embedtest.py --summary OUT.json   (agreement per term, like eartest)

Terms: `<model>.<layer>` = cosine distance of the time-averaged layer, averaged over the notes; `.frames` variants
compare the aligned frames one by one (only where the model keeps time); `whole.` = the whole clip at once."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import eartest as E  # noqa: E402


def resample(x, sr_from, sr_to):
    from scipy.signal import resample_poly
    g = np.gcd(sr_from, sr_to)
    return resample_poly(x, sr_to // g, sr_from // g).astype(np.float32)


class Model:
    sr = 16000
    frames = False

    def layers(self, mono):
        """{name: array (time, dim)} for one mono clip at self.sr."""
        raise NotImplementedError


class Panns(Model):
    sr = 32000
    frames = True

    def __init__(self, dev):
        import torch
        from panns_inference import AudioTagging
        self.t = torch
        self.at = AudioTagging(checkpoint_path=None, device=dev)
        self.m = getattr(self.at.model, "module", self.at.model).eval()  # else SpecAugment and dropout run
        self.dev = dev
        self.out = {}
        for i in range(1, 7):
            getattr(self.m, f"conv_block{i}").register_forward_hook(self._hook(f"b{i}"))

    def _hook(self, name):
        def f(_m, _i, o):
            self.out[name] = o
        return f

    def layers(self, mono):
        self.out = {}
        x = self.t.tensor(mono[None], device=self.dev)
        with self.t.no_grad():
            r = self.m(x)
        res = {}
        for k, o in self.out.items():  # (1, C, T, F): keep time, average frequency
            res[k] = o[0].mean(-1).T.cpu().numpy()
        res["emb"] = r["embedding"].cpu().numpy()
        return res


class HF(Model):
    """A transformers model whose hidden states are (1, time, dim)."""

    def __init__(self, dev, name, sr, remote=False, pick=None):
        import torch
        from transformers import AutoFeatureExtractor, AutoModel
        self.t, self.dev, self.sr, self.pick = torch, dev, sr, pick
        self.fe = AutoFeatureExtractor.from_pretrained(name, trust_remote_code=remote)
        self.m = AutoModel.from_pretrained(name, trust_remote_code=remote).to(dev).eval()

    def layers(self, mono):
        inp = self.fe(mono, sampling_rate=self.sr, return_tensors="pt")
        inp = {k: v.to(self.dev) for k, v in inp.items()}
        with self.t.no_grad():
            o = self.m(**inp, output_hidden_states=True)
        hs = o.hidden_states
        idx = self.pick or range(len(hs))
        return {f"l{i}": hs[i][0].float().cpu().numpy() for i in idx}


class Mert(HF):
    frames = True

    def __init__(self, dev):
        super().__init__(dev, "m-a-p/MERT-v1-95M", 24000, remote=True)
        self.out = {}  # its remote code drops hidden_states under transformers 5: hook the layers instead
        for i, layer in enumerate(self.m.encoder.layers, 1):
            layer.register_forward_hook(self._hook(f"l{i}"))

    def _hook(self, name):
        def f(_m, _i, o):
            self.out[name] = o[0] if isinstance(o, tuple) else o
        return f

    def layers(self, mono):
        self.out = {}
        inp = self.fe(mono, sampling_rate=self.sr, return_tensors="pt")
        with self.t.no_grad():
            self.m(**{k: v.to(self.dev) for k, v in inp.items()})
        return {k: v[0].float().cpu().numpy() for k, v in self.out.items()}


class Ast(HF):
    """Pads every clip to 10 s, so frames aren't kept; only time-averaged tokens."""

    def __init__(self, dev):
        super().__init__(dev, "MIT/ast-finetuned-audioset-10-10-0.4593", 16000, pick=range(0, 13, 2))


class Clap(Model):
    sr = 48000

    def __init__(self, dev, name="laion/larger_clap_music"):
        import torch
        from transformers import ClapModel, ClapProcessor
        self.t, self.dev = torch, dev
        self.p = ClapProcessor.from_pretrained(name)
        self.m = ClapModel.from_pretrained(name).to(dev).eval()

    def layers(self, mono):
        """Fixed 10 s chunks, averaged: longer clips would get random crops from the processor."""
        n = 10 * self.sr
        parts = [mono[i:i + n] for i in range(0, len(mono), n)]
        parts = [q for q in parts if len(q) >= self.sr] or parts[:1]
        got = [self._chunk(q) for q in parts]
        return {k: np.mean([g[k] for g in got], axis=0) for k in got[0]}

    def _chunk(self, mono):
        inp = self.p(audio=mono, sampling_rate=48000, return_tensors="pt", truncation="rand_trunc")  # never crops <= 10 s
        inp = {k: v.to(self.dev) for k, v in inp.items() if k in ("input_features", "is_longer")}
        with self.t.no_grad():
            a = self.m.audio_model(**inp, output_hidden_states=True)
            proj = self.m.audio_projection(a.pooler_output)
        res = {"proj": proj.cpu().numpy(), "pool": a.pooler_output.cpu().numpy()}
        for i, h in enumerate(a.hidden_states or []):
            res[f"h{i}"] = h[0].reshape(h.shape[1], -1).mean(-1, keepdims=True).T.cpu().numpy() if h.dim() == 4 else h[0].float().cpu().numpy()
        return res


MODELS = {"panns": Panns, "mert": Mert, "ast": Ast, "clap": Clap}


def cos(a, b):
    return float(1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def compare(ra, xa, frames):
    """Distances between the reference's and an example's layers."""
    out = {}
    for k in ra:
        if k not in xa:
            continue
        a, b = ra[k], xa[k]
        out[k] = cos(a.mean(0), b.mean(0))
        if frames or a.shape[0] > 1:  # a model that keeps time always gets the term, however short the note
            out[k + ".std"] = cos(np.concatenate([a.mean(0), a.std(0)]), np.concatenate([b.mean(0), b.std(0)]))
        if frames:
            n = min(len(a), len(b))
            out[k + ".frames"] = float(np.mean([cos(a[i], b[i]) for i in range(n)]))
    return out


def one(rd, models):
    rd = Path(rd)
    m, r = json.loads((rd / "round.json").read_text()), json.loads((rd / "result.json").read_text())
    ref = E.load(rd / m["references"][0]["file"])
    er, sp = E.env(ref), E.spans(ref)
    tier = {s: i for i, t in enumerate(m["tiers"]) for s in r["tiers"].get(t, [])}
    pre = int(0.02 * E.SR)

    def feats(model, x):
        return model.layers(resample(x.mean(0), E.SR, model.sr))

    refn = {name: [feats(md, ref[:, max(0, a - pre):b]) for a, b in sp] for name, md in models.items()}
    refw = {name: feats(md, ref) for name, md in models.items()}
    ex = []
    for e in m["examples"]:
        if e["id"] not in tier:
            continue
        x = E.load(rd / e["file"])
        x = np.pad(x, ((0, 0), (0, max(0, ref.shape[1] - x.shape[1]))))
        ee = E.env(x)
        segs = [x[:, max(0, p - pre):p + (b - a)] for (a, b), p in ((ab, E.place(er, ee, *ab)) for ab in sp)]
        terms = {}
        for name, md in models.items():
            per = [compare(rf, feats(md, s), md.frames) for rf, s in zip(refn[name], segs)]
            for k in per[0]:
                terms[f"{name}.{k}"] = float(np.mean([p[k] for p in per]))
            for k, v in compare(refw[name], feats(md, x), md.frames).items():
                terms[f"whole.{name}.{k}"] = v
        ex.append({"id": e["id"], "label": e["label"], "tier": tier[e["id"]],
                   "real": e["label"].lower().startswith(E.REAL), **terms})
    return {"round": rd.name, "kind": next((k for k in E.KINDS if k in m["question"].lower()), "piano"),
            "question": m["question"], "notes": len(sp), "examples": ex}


def summary(path, top=25):
    res = json.loads(Path(path).read_text())
    keys = [k for k in res[0]["examples"][0] if k not in ("id", "label", "tier", "real")]
    rows = []
    for k in keys:
        row = {}
        for kind in ("all", "piano", "violin", "trumpet", "clarinet"):
            s = E.share([r for r in res if kind in ("all", r["kind"])], k, False)
            row[kind] = s
        rows.append((k, row))
    rows.sort(key=lambda kr: -kr[1]["violin"][0])
    print(f"{'term':34s} {'all':>5s} {'piano':>5s} {'violin':>6s} (90%)      {'trump':>5s} {'clar':>5s}")
    for k, row in rows[:top]:
        v = row["violin"]
        print(f"{k:34s} {row['all'][0]:5.0%} {row['piano'][0]:5.0%} {v[0]:6.0%} ({v[1]:.0%}-{v[2]:.0%}) "
              f"{row['trumpet'][0]:5.0%} {row['clarinet'][0]:5.0%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--models", default="panns,clap,ast,mert")
    ap.add_argument("--summary", action="store_true", help="only print agreement for an existing OUT")
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    if a.summary:
        return summary(a.out, a.top)
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = {n: MODELS[n](dev) for n in a.models.split(",")}
    rds = [d for d in sorted((ROOT / "renders" / "ab").iterdir()) if d.is_dir() and E.usable(d)]
    res = []
    for i, d in enumerate(rds):
        res.append(one(d, models))
        print(f"{i + 1}/{len(rds)} {d.name}", file=sys.stderr, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    summary(a.out, a.top)


if __name__ == "__main__":
    main()
