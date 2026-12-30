"""Builds the training script for one CPE variant from the repository's FDFSL.py.

FDFSL.py is a script: importing it would start a training run. So its text is read, the
patches below are applied in memory, and train.py runs the result. FDFSL.py is never written.

1. The Colab patches are copied from the notebook cells that run the original FDFSL
   (compatibility, split/episode settings, history.json, paper.json). Two things differ:
   live values are printed instead of sent to W&B, and paper.json also has the CPE settings.
2. The CPE patches are applied for every mode except "original", and the fusion patch when
   shallow_percent is set.
"""

from pathlib import Path

from mechanisms import MAPS, NO_MICD

REPO = Path(__file__).resolve().parents[2]
PATCHES = []


def patch(old: str, new: str) -> None:
    PATCHES.append((old, new))


def cpe_patches(config: dict) -> list[tuple[str, str]]:
    """config comes from mechanisms.make_config."""
    mode = config["cpe"]
    if mode == "original":
        return []
    if mode == NO_MICD:  # Mapping returns its convolution and batch normalization only
        return [
            ("import models\n", "import models\nimport mechanisms\n"),
            ("        x_attn = self.CAM(x)\n", ""),
            ("        return x+x_attn\n", "        return x\n"),
            ("    feature_encoder.apply(weights_init)\n",
             "    feature_encoder.apply(weights_init)\n    mechanisms.remove_micd(feature_encoder)\n"),
        ]
    if mode in MAPS:  # only the fixed map changes
        settings = "".join(f", {name}={value!r}" for name, value in config.items() if name == "cpe_sigma")
        return [
            ("import models\n", "import models\nimport mechanisms\n"),
            ("        self.pos_encode= torch.from_numpy(self.Position(9)).cuda()\n",
             f"        self.pos_encode= mechanisms.build_map({mode!r}, dim{settings}).cuda()\n"),
        ]
    return [
        ("import models\n", "import models\nimport mechanisms\n"),
        ("        self.pos_encode= torch.from_numpy(self.Position(9)).cuda()\n",
         f"        self.cpe = mechanisms.build({mode!r}, dim)\n"),
        ("        self.pos_embed = nn.Parameter(torch.ones(1, dim, 9, 9))\n", ""),
        ("        x = x + self.scaler_pos *self.pos_embed*self.pos_encode\n",
         "        x = self.cpe(x)\n"),
    ]


def fusion_patches(config: dict) -> list[tuple[str, str]]:
    if "shallow_percent" not in config:
        return []
    shallow = config["shallow_percent"] / 100
    return [("        feature=(feature_shellow+feature_final)/2\n",
             f"        feature={shallow}*feature_shellow+{1 - shallow}*feature_final\n")]


def original_source() -> str:
    return (REPO / "FDFSL.py").read_text(encoding="utf-8")


def build_source(config: dict) -> str:
    text = original_source().replace(".next()", ".__next__()")
    for old, new in PATCHES + cpe_patches(config) + fusion_patches(config):
        if text.count(old) != 1:
            raise RuntimeError(f"Expected exactly once in FDFSL.py: {old!r}")
        text = text.replace(old, new)
    return text + TAIL


# ---- Notebook cell "FDFSL_colab.py oluştur"
patch("utils.same_seeds(0)", """import json
SPLIT, EPISODES, OUT = int(os.environ["FDFSL_SPLIT"]), int(os.environ["FDFSL_EPISODES"]), os.environ["FDFSL_OUT"]
history = []

def _lean_init(self, imdb, train, d, medicinal):
    # Özgün matcifar ile aynı örnekler; kopya yerine görünüm kullanır (Colab RAM'i için).
    assert d == 3 and medicinal == 0
    idx = np.flatnonzero(imdb["set"] == (1 if train else 3))
    assert np.array_equal(idx, np.arange(idx[0], idx[-1] + 1))
    part = slice(idx[0], idx[-1] + 1)
    self.train, name = train, "train" if train else "test"
    setattr(self, name + "_data", imdb["data"][:, :, :, part].transpose((3, 2, 0, 1)))
    setattr(self, name + "_labels", imdb["Labels"][part])

utils.matcifar.__init__ = _lean_init
utils.same_seeds(SPLIT)""")
patch("1337, 1224]", "1337, 1224]\nseeds = [seeds[SPLIT]]")
patch("nDataSet = 1\n", "nDataSet = 1  # her split ayrı süreçte\n")
patch("for episode in range(5000):", "for episode in range(EPISODES):")
patch("if (episode + 1) % 500 == 0 or episode == 0:",
      "if (episode + 1) % 500 == 0 or episode == 0 or episode + 1 == EPISODES:")
patch("            test_end = time.time()\n", """            test_end = time.time()
            _C = metrics.confusion_matrix(labels, predict, labels=np.arange(CLASS_NUM))
            _acc = np.diag(_C) / _C.sum(1)
            history.append({"episode": episode + 1, "OA": float(np.diag(_C).sum() / _C.sum()), "AA": float(_acc.mean()),
                            "kappa": float(metrics.cohen_kappa_score(labels, predict)), "class_accuracy": _acc.tolist(),
                            "seconds": test_end - train_start})
            with open(os.path.join(OUT, "history.json"), "w") as _f:
                json.dump({"split_seed": seeds[0], "history": history}, _f, indent=1)
""")

# ---- Live values for the experiment's W&B run, printed for train.py (see tracking.py)
patch("utils.same_seeds(SPLIT)", "_prev = [0, 0]\nutils.same_seeds(SPLIT)")
patch("        if (episode + 1) % 100 == 0:  # display", '''        if (episode + 1) % 10 == 0:
            _acc10 = (total_hit - _prev[0]) / (total_num - _prev[1])  # last 10 episodes
            _prev[:] = [total_hit, total_num]
            print("@live " + json.dumps({"episode": episode + 1, "train/loss": loss.item(), "train/fsl_loss": f_loss.item(),
                                         "train/domain_loss": domain_loss.item(), "train/accuracy": _acc10}))
        if (episode + 1) % 100 == 0:  # display''')
patch('            with open(os.path.join(OUT, "history.json"), "w") as _f:\n', '''            print("@live " + json.dumps({"episode": episode + 1, **{"test/" + m: 100 * history[-1][m] for m in ("OA", "AA", "kappa")}}))
            with open(os.path.join(OUT, "history.json"), "w") as _f:
''')

# ---- Notebook cell "Koşu, ölçüm, özet ve W&B"
patch("utils.same_seeds(SPLIT)", '''import threading, subprocess, resource, platform
_P = dict(train_s=0.0, test_s=0.0, last_test_s=0.0, train_mb=0.0, test_mb=0.0)
_cur, _gpu = [None, 0.0], []
def _phase(name):
    torch.cuda.synchronize()
    if _cur[0]:
        dt = time.perf_counter() - _cur[1]
        _P[_cur[0] + "_s"] += dt
        _P[_cur[0] + "_mb"] = max(_P[_cur[0] + "_mb"], torch.cuda.max_memory_allocated() / 2**20)
        if _cur[0] == "test": _P["last_test_s"] = dt
    torch.cuda.reset_peak_memory_stats()
    _cur[:] = [name, time.perf_counter()]
def _watch():
    while True:
        time.sleep(1)
        if _cur[0] == "train":
            try:
                q = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw",
                                             "--format=csv,noheader,nounits", "-i", "0"], text=True)
                _gpu.append([float(v) for v in q.split(",")])
            except Exception: pass
threading.Thread(target=_watch, daemon=True).start()
utils.same_seeds(SPLIT)''')
patch("    train_start = time.time()\n", "    train_start = time.time()\n    _phase('train')\n")
patch("            train_end = time.time()\n", "            _phase('test')\n            train_end = time.time()\n")
patch("            test_end = time.time()\n", "            _phase(None)\n            test_end = time.time()\n")
b = "            print('best episode:[{}], best accuracy={}'.format(best_episdoe + 1, last_accuracy))\n"
patch(b, b + "            _phase('train' if episode + 1 < EPISODES else None)\n")

# ---- Added after the last line of FDFSL.py, from the same two cells
TAIL = """
torch.save(feature_encoder.state_dict(), os.path.join(OUT, "final_checkpoint.pt"))
"""
TAIL += '''
_t = RandPerm[nTrain:]
np.savez_compressed(os.path.join(OUT, "predictions.npz"), true=labels, pred=predict, row=Row[_t] - 4, col=Column[_t] - 4)
np.savetxt(os.path.join(OUT, "confusion.csv"), metrics.confusion_matrix(labels, predict), fmt="%d", delimiter=",")
feature_encoder.eval()
_x = torch.zeros(100, TAR_INPUT_DIMENSION, 9, 9).cuda()
with torch.no_grad():
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as _f: feature_encoder(_x, domain="test")
        _P["MFLOPs_per_pixel"] = _f.get_total_flops() / 100 / 1e6
    except Exception as e: print("FLOPs hesaplanamadi:", e)
    for _ in range(10): feature_encoder(_x, domain="test")
    torch.cuda.synchronize(); _t0 = time.perf_counter()
    for _ in range(50): feature_encoder(_x, domain="test")
    torch.cuda.synchronize(); _P["forward_us_per_pixel"] = (time.perf_counter() - _t0) / 5000 * 1e6
# Size of the two branches that the fusion adds up, over the test pixels: mean L2 norm, and
# spread = root mean squared distance to the mean feature.
_b = {"shallow": [], "deep": []}
feature_encoder.fc_norm.register_forward_hook(lambda m, i, o: _b["shallow"].append(o.cpu()))
feature_encoder.feature_encoder.register_forward_hook(lambda m, i, o: _b["deep"].append(o.cpu()))
with torch.no_grad():
    for _x, _y in test_loader: feature_encoder(_x.cuda(), domain="test")
for _n, _v in _b.items():
    _v = torch.cat(_v)
    _P[_n + "_norm"] = _v.norm(dim=1).mean().item()
    _P[_n + "_spread"] = _v.var(dim=0).sum().sqrt().item()
_P.update(parameters=sum(p.numel() for p in feature_encoder.parameters()),
          macro_F1=100 * metrics.f1_score(labels, predict, average="macro"),
          peak_ram_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
if _gpu:
    _P["gpu_util"], _P["gpu_watt"] = np.mean(_gpu, axis=0).tolist()
    _P["train_energy_wh"] = _P["gpu_watt"] * _P["train_s"] / 3600
_P.update({m: 100 * history[-1][m] for m in ("OA", "AA", "kappa")})
_env = dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda,
            python=platform.python_version(), learning_rate=LEARNING_RATE,
            **json.loads(os.environ["FDFSL_CPE"]))
with open(os.path.join(OUT, "paper.json"), "w") as _f: json.dump({"values": _P, "env": _env}, _f, indent=1)
'''
