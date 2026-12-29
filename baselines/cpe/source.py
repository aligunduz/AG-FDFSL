"""Builds the training script for one CPE mode from the repository's FDFSL.py.

FDFSL.py is a script: importing it would start a training run. So its text is read, the
patches below are applied in memory, and train.py runs the result. FDFSL.py is never written.

1. The Colab patches are copied from the notebook cells that run the original FDFSL
   (compatibility, split/episode settings, history.json, W&B curves, paper.json). The only
   addition is the CPE mode in the W&B config and in paper.json.
2. The CPE patches are applied for every mode except "original".
"""

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PATCHES = []


def patch(old: str, new: str) -> None:
    PATCHES.append((old, new))


def cpe_patches(mode: str) -> list[tuple[str, str]]:
    if mode == "original":
        return []
    return [
        ("import models\n", "import models\nimport mechanisms\n"),
        ("        self.pos_encode= torch.from_numpy(self.Position(9)).cuda()\n",
         f"        self.cpe = mechanisms.build({mode!r}, dim)\n"),
        ("        self.pos_embed = nn.Parameter(torch.ones(1, dim, 9, 9))\n", ""),
        ("        x = x + self.scaler_pos *self.pos_embed*self.pos_encode\n",
         "        x = self.cpe(x)\n"),
    ]


def original_source() -> str:
    return (REPO / "FDFSL.py").read_text(encoding="utf-8")


def build_source(mode: str) -> str:
    text = original_source().replace(".next()", ".__next__()")
    for old, new in PATCHES + cpe_patches(mode):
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

# ---- Notebook cell "W&B canlı grafikler"
patch("utils.same_seeds(SPLIT)", '''_W, _prev = None, [0, 0]
if os.environ.get("FDFSL_WANDB"):
    try:
        import wandb, atexit
        _exp = os.path.basename(os.path.dirname(OUT))
        _W = wandb.init(project=os.environ["FDFSL_WANDB"], name=f"{_exp}_split_{SPLIT:02d}", group=_exp, job_type="split",
                        config=dict(method="FDFSL", cpe=os.environ["FDFSL_CPE"], dataset=Target_data, split=SPLIT, episodes=EPISODES,
                                    k=TEST_LSAMPLE_NUM_PER_CLASS, learning_rate=LEARNING_RATE))
        _W.define_metric("train/iteration")
        _W.define_metric("train/*", step_metric="train/iteration")
        _W.define_metric("test/*", step_metric="train/iteration")
        def _summary():
            _p = os.path.join(OUT, "paper.json")
            if os.path.exists(_p):
                _W.summary.update({"final/" + k: v for k, v in json.load(open(_p))["values"].items()})
        atexit.register(_summary)
    except Exception as e:
        _W = None
        print("episode 0: W&B canli kayit acilamadi:", e)
utils.same_seeds(SPLIT)''')
patch("        if (episode + 1) % 100 == 0:  # display", '''        if _W and (episode + 1) % 10 == 0:
            _it = episode + 1
            _acc10 = (total_hit - _prev[0]) / (total_num - _prev[1])  # son 10 episode
            _prev[:] = [total_hit, total_num]
            _W.log({"train/iteration": _it, "train/loss": loss.item(), "train/fsl_loss": f_loss.item(),
                    "train/domain_loss": domain_loss.item(), "train/accuracy": _acc10,
                    "train/progress_percent": 100 * _it / EPISODES,
                    "train/eta_minutes": (time.time() - train_start) / _it * (EPISODES - _it) / 60})
        if (episode + 1) % 100 == 0:  # display''')
patch('            with open(os.path.join(OUT, "history.json"), "w") as _f:\n', '''            if _W:
                _W.log({"train/iteration": episode + 1, **{"test/" + m: 100 * history[-1][m] for m in ("OA", "AA", "kappa")}})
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
_P.update(parameters=sum(p.numel() for p in feature_encoder.parameters()),
          macro_F1=100 * metrics.f1_score(labels, predict, average="macro"),
          peak_ram_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
if _gpu:
    _P["gpu_util"], _P["gpu_watt"] = np.mean(_gpu, axis=0).tolist()
    _P["train_energy_wh"] = _P["gpu_watt"] * _P["train_s"] / 3600
_P.update({m: 100 * history[-1][m] for m in ("OA", "AA", "kappa")})
_env = dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda,
            python=platform.python_version(), learning_rate=LEARNING_RATE,
            cpe=os.environ["FDFSL_CPE"])
with open(os.path.join(OUT, "paper.json"), "w") as _f: json.dump({"values": _P, "env": _env}, _f, indent=1)
'''
