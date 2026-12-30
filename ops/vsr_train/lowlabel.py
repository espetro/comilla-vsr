"""Small controlled lip-reading runs on GRID, to see which training choices matter.

usage: python lowlabel.py --data DIR --auto-avsr DIR --run DIR --size full|small
                          --recipe current|fixed --units chars|phones [--teacher DIR]

Data comes from grid_prepare.py, teacher targets from grid_teacher.py. The frontend,
encoder and decoder are the auto_avsr modules that the language fine-tunes use. Nothing
starts from a pretrained weight. Error rates printed here only show whether a run is
learning; reported WER comes from eval/run.py through lowlabel_decode.py.

current: what the language runs do now (attention decoder carries 0.9 of the loss,
         batch normalisation, batches of 2, no flip, full sentences from the start).
fixed:   CTC only, per-frame normalisation, batches of 8, horizontal flip, and one to
         three word segments for the first epochs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

LEXICON = {word: pron.split() for word, pron in (line.split(None, 1) for line in """\
bin B IH N
lay L EY
place P L EY S
set S EH T
blue B L UW
green G R IY N
red R EH D
white W AY T
at AE T
by B AY
in IH N
with W IH DH
a EY
b B IY
c S IY
d D IY
e IY
f EH F
g JH IY
h EY CH
i AY
j JH EY
k K EY
l EH L
m EH M
n EH N
o OW
p P IY
q K Y UW
r AA R
s EH S
t T IY
u Y UW
v V IY
x EH K S
y W AY
z Z EH D
zero Z IH R OW
one W AH N
two T UW
three TH R IY
four F AO R
five F AY V
six S IH K S
seven S EH V AH N
eight EY T
nine N AY N
again AH G EH N
now N AW
please P L IY Z
soon S UW N""".splitlines())}

SIZES = {  # attention dim, heads, feed-forward, encoder blocks, decoder blocks
    "full": (768, 12, 3072, 12, 6),
    "small": (384, 4, 1536, 6, 3),
}
RECIPES = {
    "current": {"decoder": True, "ctc_weight": 0.1, "norm": "batch", "batch": 2, "flip": False, "segment_epochs": 0},
    "fixed": {"decoder": False, "ctc_weight": 1.0, "norm": "frame", "batch": 8, "flip": True, "segment_epochs": 5},
}
FRAMES, SEGMENT_FRAMES, LABELS = 75, 40, 40
MEAN, STD = 0.421, 0.165  # auto_avsr VideoTransform
TEACHER_DIM = 768


def vocabulary(units: str, decoder: bool) -> list[str]:
    symbols: list[str]
    if units == "chars":
        symbols = list("abcdefghijklmnopqrstuvwxyz")
    else:
        symbols = sorted({phone for pron in LEXICON.values() for phone in pron})
    tokens: list[str] = ["<blank>", *symbols, "|", *(["<eos>"] if decoder else [])]
    return tokens


def spell(word: str, units: str) -> list[str]:
    return list(word) if units == "chars" else [str(phone) for phone in LEXICON[word]]


def encode(words: list[str], units: str, vocab: list[str]) -> list[int]:
    index = {symbol: i for i, symbol in enumerate(vocab)}
    out: list[int] = []
    for word in words:
        if out:
            out.append(index["|"])
        out += [index[symbol] for symbol in spell(word, units)]
    return out


def words_from_tokens(tokens: list[int], units: str, vocab: list[str]) -> list[str]:
    """Unconstrained reading of a token string; spellings outside the lexicon stay wrong words."""
    known = {tuple(spell(word, units)): word for word in LEXICON}
    groups: list[list[str]] = [[]]
    for token in tokens:
        if vocab[token] == "|":
            groups.append([])
        elif not vocab[token].startswith("<"):
            groups[-1].append(vocab[token])
    return [known.get(tuple(group), "<" + "".join(group) + ">") for group in groups if group]


def word_errors(reference: list[str], hypothesis: list[str]) -> int:
    row = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, 1):
        previous, row[0] = row[0], i
        for j, got in enumerate(hypothesis, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (expected != got))
    return row[-1]


def segment(words: list, frames: int, rng: random.Random, limit: int = SEGMENT_FRAMES, margin: int = 2):
    """One to three consecutive words and the frame range that holds them."""
    count = rng.randint(1, 3)
    first = rng.randrange(len(words) - count + 1)
    while True:
        chosen = words[first:first + count]
        start = max(0, chosen[0][1] - margin)
        end = min(frames, chosen[-1][2] + margin)
        if end - start <= limit or count == 1:
            return [word for word, _, _ in chosen], start, min(end, start + limit)
        count -= 1


class FrameGroupNorm(nn.Module):
    """GroupNorm whose statistics never cross frames, for (N,C,H,W) or (B,C,T,H,W)."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)

    def forward(self, x):
        if x.dim() == 4:
            return self.norm(x)
        b, c, t, h, w = x.shape
        y = self.norm(x.transpose(1, 2).reshape(b * t, c, h, w))
        return y.reshape(b, t, c, h, w).transpose(1, 2)


class SpatialMaxPool3d(nn.Module):
    """MaxPool3d for a temporal kernel of one, evaluated as spatial 2D pooling.

    PyTorch MPS does not implement max_pool3d_with_indices. auto_avsr's frontend only
    pools space, never time, so reshaping each frame into a MaxPool2d problem is exact
    and keeps the whole operation on the training device.
    """

    def __init__(self, kernel_size, stride, padding):
        super().__init__()
        if kernel_size[0] != 1 or stride[0] != 1 or padding[0] != 0:
            raise ValueError("SpatialMaxPool3d only handles pooling that does not cross frames")
        self.kernel_size = kernel_size[1:]
        self.stride = stride[1:]
        self.padding = padding[1:]

    def forward(self, x):
        b, c, t, h, w = x.shape
        y = x.transpose(1, 2).reshape(b * t, c, h, w)
        y = F.max_pool2d(y, self.kernel_size, self.stride, self.padding)
        return y.reshape(b, t, c, y.shape[-2], y.shape[-1]).transpose(1, 2)


class ChannelNorm(nn.Module):
    """LayerNorm over the channels of (B,C,T)."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


def replace_batch_norm(model: nn.Module) -> None:
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, (nn.BatchNorm2d, nn.BatchNorm3d)):
                replacement: nn.Module = FrameGroupNorm(child.num_features)
            elif isinstance(child, nn.BatchNorm1d):
                replacement = ChannelNorm(child.num_features)
            else:
                continue
            # A pretrained scale and offset carry over; a fresh BatchNorm has 1 and 0, the new layer's defaults.
            replacement.norm.load_state_dict({"weight": child.weight.detach(), "bias": child.bias.detach()})
            setattr(module, name, replacement)


def read_safetensors(path: Path, prefix: str) -> dict[str, torch.Tensor]:
    """The tensors under `prefix`, with the prefix removed. The format is a JSON header and raw buffers."""
    kinds = {"F32": torch.float32, "I64": torch.int64}
    with path.open("rb") as handle:
        header_bytes = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(header_bytes))
        out: dict[str, torch.Tensor] = {}
        for name, spec in header.items():
            if name == "__metadata__" or not name.startswith(prefix):
                continue
            start, end = spec["data_offsets"]
            handle.seek(8 + header_bytes + start)
            data = bytearray(handle.read(end - start))
            out[name[len(prefix):]] = torch.frombuffer(data, dtype=kinds[spec["dtype"]]).reshape(spec["shape"]).clone()
    return out


FRONTEND_PREFIX = "feature_extractor_video.resnet."  # AV-HuBERT's video frontend, the same ResNet as auto_avsr's


class ActivationCheckpoint:
    """Per-submodule activation checkpointing for the visual frontend and Conformer encoder."""

    def __init__(self, encoder: nn.Module, enabled: bool = False, frontend: nn.Module | None = None):
        self.encoder = encoder
        self.frontend = frontend
        self.enabled = False
        self.regions = 0
        self.wrapped_calls = 0
        self._originals: list[tuple[nn.Module, Any]] = []
        if enabled:
            self.enable()

    def _layers(self) -> list[nn.Module]:
        return list(getattr(self.encoder, "encoders", []))

    @staticmethod
    def _checkpointable(module: nn.Module, args: tuple[Any, ...], trainable: bool) -> bool:
        return module.training and torch.is_grad_enabled() and (
            trainable or any(torch.is_tensor(arg) and arg.requires_grad for arg in args)
        )

    @staticmethod
    def _check_no_batch_norm(module: nn.Module) -> None:
        kinds = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
        if any(isinstance(child, kinds) for child in module.modules()):
            raise ValueError("activation checkpointing requires frame-wise normalisation, not BatchNorm")

    @staticmethod
    def _check_no_dropout(module: nn.Module) -> None:
        kinds = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.FeatureAlphaDropout)
        if any(isinstance(child, kinds) and child.p > 0 for child in module.modules()):
            raise ValueError("activation checkpointing does not cover dropout inside a checkpointed region")

    def _validate_region(self, module: nn.Module) -> None:
        self._check_no_batch_norm(module)
        self._check_no_dropout(module)

    def _wrap_direct(self, module: nn.Module) -> None:
        forward = module.forward
        trainable = any(param.requires_grad for param in module.parameters())

        def wrapped(*args: Any, _module: nn.Module = module, _forward: Any = forward,
                    _trainable: bool = trainable, **kwargs: Any):
            if not self._checkpointable(_module, args, _trainable):
                return _forward(*args, **kwargs)
            self.wrapped_calls += 1
            return checkpoint(_forward, *args, use_reentrant=False, preserve_rng_state=False, **kwargs)

        self._originals.append((module, forward))
        self.regions += 1
        module.forward = wrapped

    def _wrap_feed_forward(self, module: nn.Module) -> None:
        forward = module.forward
        trainable = any(param.requires_grad for param in module.parameters())

        def hidden(x, _module: nn.Module = module):
            return torch.relu(_module.w_1(x))

        def wrapped(x, _module: nn.Module = module, _forward: Any = forward,
                    _trainable: bool = trainable):
            if not self._checkpointable(_module, (x,), _trainable):
                return _forward(x)
            self.wrapped_calls += 1
            hidden_out = checkpoint(hidden, x, use_reentrant=False, preserve_rng_state=False)
            return _module.w_2(_module.dropout(hidden_out))

        self._originals.append((module, forward))
        self.regions += 1
        module.forward = wrapped

    def enable(self) -> None:
        if self._originals:
            return
        direct_regions: list[nn.Module] = []
        feed_forward_regions: list[nn.Module] = []
        for layer in self._layers():
            macaron = getattr(layer, "feed_forward_macaron", None)
            if macaron is not None:
                feed_forward_regions.append(macaron)
            direct_regions.append(layer.self_attn)
            conv = getattr(layer, "conv_module", None)
            if conv is not None:
                direct_regions.append(conv)
            feed_forward_regions.append(layer.feed_forward)
        if self.frontend is not None:
            direct_regions.append(self.frontend.frontend3D)
            trunk = self.frontend.trunk
            for layer in (trunk.layer1, trunk.layer2, trunk.layer3, trunk.layer4):
                for block in layer:
                    direct_regions.append(block)
        for module in direct_regions:
            self._validate_region(module)
        for module in feed_forward_regions:
            self._check_no_batch_norm(module)
        for module in feed_forward_regions:
            self._wrap_feed_forward(module)
        for module in direct_regions:
            self._wrap_direct(module)
        self.enabled = True

    def disable(self) -> None:
        for module, forward in self._originals:
            module.forward = forward
        self._originals.clear()
        self.enabled = False


class Model(nn.Module):
    def __init__(self, auto_avsr: str, config: dict, frontend_init: Path | None = None):
        super().__init__()
        if auto_avsr not in sys.path:
            sys.path.insert(0, auto_avsr)
        from espnet.nets.pytorch_backend.encoder.conformer_encoder import ConformerEncoder
        from espnet.nets.pytorch_backend.frontend.resnet import Conv3dResNet

        dim, heads, units, blocks, decoder_blocks = SIZES[config["size"]]
        vocab = len(config["vocab"])
        self.frontend = Conv3dResNet(relu_type=config.get("frontend_activation", "swish"))
        if frontend_init is not None:
            self.frontend.load_state_dict(read_safetensors(frontend_init, FRONTEND_PREFIX), strict=True)
        pool = self.frontend.frontend3D[-1]
        self.frontend.frontend3D[-1] = SpatialMaxPool3d(pool.kernel_size, pool.stride, pool.padding)
        self.proj = nn.Linear(512, dim)
        self.encoder = ConformerEncoder(attention_dim=dim, attention_heads=heads, linear_units=units,
                                        num_blocks=blocks, cnn_module_kernel=31)
        self.ctc = nn.Linear(dim, vocab)
        self.decoder = None
        if config["decoder"]:
            from espnet.nets.pytorch_backend.decoder.transformer_decoder import TransformerDecoder

            self.decoder = TransformerDecoder(odim=vocab, attention_dim=dim, attention_heads=heads,
                                              linear_units=units, num_blocks=decoder_blocks)
        self.teacher_head = nn.Linear(dim, TEACHER_DIM) if config["teacher"] else None
        if config["norm"] == "frame":
            replace_batch_norm(self)

    def encode(self, video, lengths):
        mask = (torch.arange(video.shape[1])[None, :] < lengths[:, None]).to(video.device).unsqueeze(-2)
        out, _ = self.encoder(self.proj(self.frontend(video)), mask)
        return out, mask


def build(auto_avsr: str, size: str, recipe: str, units: str, teacher: bool,
          frontend_activation: str = "swish", frontend_init: Path | None = None) -> tuple[dict, Model]:
    config: dict[str, Any] = {"size": size, "recipe": recipe, "units": units, "teacher": teacher, **RECIPES[recipe]}
    config["input_view"] = "video"
    config["vocab"] = vocabulary(units, config["decoder"])
    config["frontend_activation"] = frontend_activation
    config["frontend_init"] = None
    if frontend_init is not None:
        with frontend_init.open("rb") as handle:
            config["frontend_init"] = hashlib.file_digest(handle, "sha256").hexdigest()
    return config, Model(auto_avsr, config, frontend_init)


def load_view_rows(root: Path, view: str = "video") -> list[dict]:
    """Read one modality training-view manifest written by grid_modality.py."""
    path = root / "modality" / "views" / f"{view}.jsonl"
    if not path.is_file():
        raise SystemExit(f"{path} is missing; run ops/vsr_train/grid_modality.py after grid_prepare.py")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    required = {"id", "speaker", "split", "source_row", "input_modality", "role", "text"}
    for row in rows:
        missing = required - row.keys()
        if missing:
            raise SystemExit(f"{path} row {row.get('id', '<unknown>')} misses {sorted(missing)}")
        if row["input_modality"] != view:
            raise SystemExit(f"{path} row {row['id']} has input_modality {row['input_modality']!r}")
    return rows


class Data:
    def __init__(self, root: Path, teacher: Path | None, input_view: str = "video"):
        self.video, self.teacher = {}, {}
        self.splits: dict[str, list[dict]] = {"train": [], "seen": [], "unseen": []}
        views = load_view_rows(root, input_view)
        by_speaker: dict[int, list[dict]] = {}
        for view in views:
            by_speaker.setdefault(int(view["speaker"]), []).append(view)
        for index in sorted(root.glob("s*/index.jsonl")):
            rows = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines()]
            speaker = rows[0]["speaker"]
            self.video[speaker] = np.load(index.parent / "video.npy")
            source_rows = {row["id"]: row for row in rows}
            selected: list[dict] = []
            seen_ids: set[str] = set()
            for view in by_speaker.get(int(speaker), []):
                if view["id"] in seen_ids:
                    raise SystemExit(f"duplicate {input_view} view row {view['id']}")
                seen_ids.add(view["id"])
                row = source_rows.get(view["id"])
                if row is None:
                    raise SystemExit(f"{input_view} view row {view['id']} is absent from {index}")
                if row["row"] != view["source_row"] or row["split"] != view["split"] or int(row["speaker"]) != int(view["speaker"]):
                    raise SystemExit(f"{input_view} view row {view['id']} does not match {index}")
                selected.append(row)
            for row in selected:
                self.splits[row["split"]].append(row)
            if teacher is not None and any(row["split"] == "train" for row in selected):
                self.teacher[speaker] = np.load(teacher / f"s{speaker}.npy")


def batch_tensors(data: Data, rows: list[dict], config: dict, mask_time, rng: random.Random, segments: bool):
    """(video [B,T,1,88,88], lengths, labels per clip, teacher targets or None)."""
    length = SEGMENT_FRAMES if segments else FRAMES
    video = torch.zeros(len(rows), length, 1, 88, 88)
    lengths = torch.zeros(len(rows), dtype=torch.long)
    targets = torch.zeros(len(rows), length, TEACHER_DIM) if data.teacher else None
    labels = []
    for i, row in enumerate(rows):
        if segments:
            words, start, end = segment(row["words"], row["frames"], rng)
        else:
            words, start, end = [w for w, _, _ in row["words"]], 0, row["frames"]
        frames = torch.from_numpy(np.array(data.video[row["speaker"]][row["row"], start:end]))
        top, left = rng.randrange(9), rng.randrange(9)
        frames = (frames[:, top:top + 88, left:left + 88].float() / 255).unsqueeze(1)
        if config["flip"] and rng.random() < 0.5:
            frames = frames.flip(-1)
        if not segments:
            frames = mask_time(frames)
        video[i, : end - start] = (frames - MEAN) / STD
        lengths[i] = end - start
        labels.append(encode(words, config["units"], config["vocab"]))
        if targets is not None:
            targets[i, : end - start] = torch.from_numpy(data.teacher[row["speaker"]][row["row"], start:end].astype(np.float32))
    return video, lengths, labels, targets


def losses(model: Model, config: dict, video, lengths, labels, targets, smoothing):
    device = video.device
    encoded, mask = model.encode(video, lengths)
    log_probs = model.ctc(F.dropout(encoded, 0.1, model.training)).float().log_softmax(-1)
    # CTC runs on the CPU: the MPS kernel is not dependable and this tensor is small
    ctc = F.ctc_loss(log_probs.transpose(0, 1).cpu(), torch.tensor([t for label in labels for t in label]),
                     lengths, torch.tensor([len(label) for label in labels]),
                     reduction="sum", zero_infinity=True).to(device) / len(labels)
    parts = {"ctc": ctc}
    total = config["ctc_weight"] * ctc
    if model.decoder is not None:
        eos = len(config["vocab"]) - 1
        inputs = torch.full((len(labels), LABELS + 1), eos, dtype=torch.long)
        outputs = torch.full((len(labels), LABELS + 1), -1, dtype=torch.long)
        for i, label in enumerate(labels):
            inputs[i, 1 : len(label) + 1] = torch.tensor(label)
            outputs[i, : len(label) + 1] = torch.tensor(label + [eos])
        causal = torch.ones(LABELS + 1, LABELS + 1, dtype=torch.bool).tril()[None].expand(len(labels), -1, -1)
        predicted, _ = model.decoder(inputs.to(device), causal.to(device), encoded, mask)
        parts["att"] = smoothing(predicted.float(), outputs.to(device))
        total = total + (1 - config["ctc_weight"]) * parts["att"]
    if model.teacher_head is not None:
        similarity = F.cosine_similarity(model.teacher_head(encoded).float(), targets.to(device), dim=-1)
        parts["teacher"] = ((1 - similarity) * mask.squeeze(-2)).sum() / len(labels)
        total = total + 0.5 * parts["teacher"]
    return total, parts


def centre_video(crops: np.ndarray) -> torch.Tensor:
    """[T,88,88] uint8 -> [1,T,1,88,88], the evaluation transform."""
    return ((torch.from_numpy(np.array(crops)).float() / 255 - MEAN) / STD)[None, :, None]


@torch.no_grad()
def diagnostic(model: Model, config: dict, data: Data, split: str, device: str, count: int = 32) -> float:
    rows = data.splits[split]
    rows = rows[:: max(1, len(rows) // count)][:count]
    model.eval()
    errors = total = 0
    for row in rows:
        video = centre_video(data.video[row["speaker"]][row["row"], : row["frames"], 4:92, 4:92]).to(device)
        encoded, _ = model.encode(video, torch.tensor([row["frames"]]))
        best = torch.unique_consecutive(model.ctc(encoded).argmax(-1)[0].cpu()).tolist()
        words = [w for w, _, _ in row["words"]]
        errors += word_errors(words, words_from_tokens([t for t in best if t], config["units"], config["vocab"]))
        total += len(words)
    model.train()
    return errors / total


def save(obj: dict, path: Path) -> None:
    partial = path.with_name(path.name + ".partial")
    torch.save(obj, partial)
    partial.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--auto-avsr", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--size", choices=SIZES, required=True)
    parser.add_argument("--recipe", choices=RECIPES, required=True)
    parser.add_argument("--units", choices=("chars", "phones"), required=True)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-hours", type=float, default=12)
    parser.add_argument("--limit", type=int, help="smoke test: use this many training clips")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--fused-optim", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--frontend-activation", choices=("swish", "prelu"), default="swish")
    parser.add_argument("--init-frontend", type=Path,
                        help="AV-HuBERT model.safetensors; only its video ResNet is loaded (needs prelu)")
    args = parser.parse_args()
    if args.init_frontend and args.frontend_activation != "prelu":
        parser.error("--init-frontend needs --frontend-activation prelu")

    torch.manual_seed(0)
    random.seed(0)
    config, model = build(args.auto_avsr, args.size, args.recipe, args.units, args.teacher is not None,
                          args.frontend_activation, args.init_frontend)
    config["fused_optim"] = args.fused_optim
    config["activation_checkpointing"] = args.activation_checkpointing
    if args.activation_checkpointing:
        model.activation_checkpoint = ActivationCheckpoint(model.encoder, enabled=True, frontend=model.frontend)
    from datamodule.transforms import AdaptiveTimeMask
    from espnet.nets.pytorch_backend.transformer.label_smoothing_loss import LabelSmoothingLoss

    # grid_prepare.py writes the reference files last, so their absence means a partial data set
    if not (args.data / "eval/unseen/references.jsonl").is_file():
        raise SystemExit(f"{args.data} is not fully prepared")
    data = Data(args.data, args.teacher)
    train = data.splits["train"][: args.limit]
    batch = config["batch"]
    steps = len(train) // batch
    model.to(args.device).train()
    mask_time = AdaptiveTimeMask(10, 25)
    smoothing = LabelSmoothingLoss(len(config["vocab"]), -1, 0.1, False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.03, betas=(0.9, 0.98),
                                  fused=args.fused_optim)
    warmup, total = args.warmup_epochs * steps, args.epochs * steps

    def rate(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    args.run.mkdir(parents=True, exist_ok=True)
    resume, first = args.run / "resume.pt", 0
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        first = state["epoch"]
    parameters = sum(p.numel() for p in model.parameters())
    print(f"RUN size={args.size} recipe={args.recipe} units={args.units} teacher={config['teacher']} "
          f"input_view={config['input_view']} params={parameters / 1e6:.1f}M clips={len(train)} "
          f"steps/epoch={steps} from_epoch={first}", flush=True)

    began = time.time()
    for epoch in range(first, args.epochs):
        rng = random.Random(1000 + epoch)
        torch.manual_seed(1000 + epoch)
        random.seed(1000 + epoch)  # AdaptiveTimeMask draws from the global generators
        order = rng.sample(range(len(train)), len(train))
        segments = epoch < config["segment_epochs"]
        started, sums, frames = time.time(), {}, 0
        for step in range(steps):
            rows = [train[i] for i in order[step * batch : (step + 1) * batch]]
            video, lengths, labels, targets = batch_tensors(data, rows, config, mask_time, rng, segments)
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device != "cpu"):
                loss, parts = losses(model, config, video.to(args.device), lengths, labels, targets, smoothing)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            schedule.step()
            frames += video.shape[0] * video.shape[1]
            for name, value in {"loss": loss, **parts}.items():
                sums[name] = sums.get(name, 0) + value.detach()
            if step % 100 == 99:
                print(f"epoch {epoch} step {step + 1}/{steps} loss {float(sums['loss']) / (step + 1):.2f} "
                      f"{frames / (time.time() - started):.0f} frames/s", flush=True)
        seconds = time.time() - started
        record = {"epoch": epoch, "segments": segments, "seconds": round(seconds), "frames_per_s": round(frames / seconds),
                  **{name: round(float(value) / steps, 3) for name, value in sums.items()},
                  "diag_seen": round(diagnostic(model, config, data, "seen", args.device), 3),
                  "diag_unseen": round(diagnostic(model, config, data, "unseen", args.device), 3)}
        print("EPOCH " + json.dumps(record), flush=True)
        with (args.run / "log.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        weights = {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()}
        save({"config": config, "epochs_done": epoch + 1, "state_dict": weights}, args.run / "weights.pt")
        save({"epoch": epoch + 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
              "schedule": schedule.state_dict()}, resume)
        if args.device == "mps":
            torch.mps.empty_cache()
        if time.time() - began + seconds > args.max_hours * 3600 and epoch + 1 < args.epochs:
            print(f"STOPPED-AT-TIME-CAP epochs={epoch + 1}/{args.epochs}", flush=True)
            break  # resume.pt stays, so a second job can finish the schedule
    else:
        resume.unlink(missing_ok=True)
    print("LOWLABEL-TRAIN-DONE", flush=True)


if __name__ == "__main__":
    main()
