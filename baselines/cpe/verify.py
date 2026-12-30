"""Checks the CPE baseline against the original FDFSL.py. Needs a GPU, no data, no training:

    python baselines/cpe/verify.py

1. The original files are the ones that were imported into the repository.
2. "original" has the same model code, initial weights and outputs as FDFSL.py.
3. "none" differs from "original" only in the CPE lines of the training script.
4. "none" passes Map(x) on unchanged in the source and the target branch, and equals the
   original network with E_pos set to zero. Everything else starts from the same weights.
5. "gaussian", for each sigma, differs from "original" only in the line that makes the fixed
   map. The map is a 2D Gaussian centred on the middle pixel in both branches, pos_embed keeps
   its initial values and is trained, and F = Map(x) + pos_embed * map.
6. "no_micd" has no hor_Block: both mappings return the output of their convolution and batch
   normalization, once. The rest starts from the same weights and random state, and equals the
   original network with only its mappings replaced.
7. "shallow", for each percentage, differs from "original" only in the fusion line, and gives
   the weighted sum of the two branches. 50 gives the original's outputs. At 0 and 100 the
   branch without weight gets no gradient from the outputs.
8. Every variant has its own experiment name, and original and none keep the old ones.
"""

import ast
import copy
import difflib
import math
import subprocess
import sys

import torch

from mechanisms import MODES, SHALLOW_PERCENTS, make_config, remove_micd
from source import REPO, build_source, original_source
from train import experiment_name

sys.path.insert(0, str(REPO))
import utils  # noqa: E402  (the repository's own module)

IMPORT_COMMIT = "57f637f"  # "Import original FDFSL code (Qba-heu/FDFSL, 0e4c06b)"
SIGMAS = (1.0, 1.5, 2.5)
POSITION = {"source_mapping.CAM.pos_embed", "target_mapping.CAM.pos_embed"}


def check(ok: bool, text: str) -> None:
    print("OK    " if ok else "FAILED", text, flush=True)
    if not ok:
        raise SystemExit(1)


def definitions(source: str) -> dict:
    return {node.name: ast.dump(node) for node in ast.parse(source).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))}


def network(source: str, bands: int, classes: int):
    """Build Network as the script does, without running the script's data and training code."""
    kinds = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef)
    body = [node for node in ast.parse(source).body if isinstance(node, kinds)]
    names = {"__name__": "fdfsl_definitions", "SRC_INPUT_DIMENSION": 128, "N_DIMENSION": 100,
             "TAR_INPUT_DIMENSION": bands, "CLASS_NUM": classes}
    exec(compile(ast.Module(body, []), "FDFSL definitions", "exec"), names)
    utils.same_seeds(0)
    net = names["Network"]()
    net.apply(names["weights_init"])
    return net.cuda(), torch.cat([torch.get_rng_state(), torch.cuda.get_rng_state()])


def same(a, b) -> bool:
    return len(a) == len(b) and all(
        x.shape == y.shape and torch.allclose(x, y, rtol=0, atol=0, equal_nan=True)
        for x, y in zip(a, b))


def same_weights(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[name], b[name]) for name in a)


def run(net, x, domain):
    """Outputs, Map(x) and F, where F is what the interaction layers receive."""
    seen = {}
    branch = net.source_mapping if domain == "source" else net.target_mapping
    hooks = [
        branch.preconv_bn.register_forward_hook(lambda m, i, o: seen.update(mapped=o)),
        branch.CAM.norm1.register_forward_pre_hook(lambda m, i: seen.update(F=i[0]))]
    with torch.no_grad():
        outputs = net(x, domain=domain)
    for hook in hooks:
        hook.remove()
    return outputs, seen["mapped"], seen["F"], branch.CAM


def changed_lines(before: str, after: str, title: str) -> list[str]:
    # Blank lines are left out: difflib may list unchanged ones next to a change.
    diff = [line for line in difflib.unified_diff(before.splitlines(), after.splitlines(),
                                                  lineterm="", n=0)
            if not line.startswith(("---", "+++", "@@")) and line[1:].strip()]
    print(f"Whole difference between the original and {title} training scripts:")
    print("\n".join("    " + line for line in diff))
    return sorted(diff)


def branches(net):
    return net.source_mapping.CAM, net.target_mapping.CAM


def check_gaussian(name: str, bands: int, ref, ref_rng, net, rng, sigma: float) -> None:
    title = f"{name} gaussian sigma={sigma}"
    check(same_weights(ref.state_dict(), net.state_dict()) and torch.equal(ref_rng, rng),
          f"{title}: same weights, pos_embed included, and random state as FDFSL.py")
    wanted = torch.tensor([[math.exp(-((r - 4) ** 2 + (c - 4) ** 2) / (2 * sigma ** 2))
                            for c in range(9)] for r in range(9)]).cuda()
    check(all(cam.pos_encode.shape == old.pos_encode.shape
              and cam.pos_encode.dtype == old.pos_encode.dtype
              and torch.allclose(cam.pos_encode, wanted.expand_as(cam.pos_encode), rtol=1e-5, atol=1e-7)
              for cam, old in zip(branches(net), branches(ref))),
          f"{title}: both maps are the Gaussian centred on the middle pixel")

    swapped = copy.deepcopy(ref)  # FDFSL.py's own network, with only its fixed map swapped
    for cam, new in zip(branches(swapped), branches(net)):
        cam.pos_encode = new.pos_encode.clone()
    ref = copy.deepcopy(ref)
    for training in (True, False):
        for model in (ref, net, swapped):
            model.train(training)
        for domain in ("source", "target", "test"):
            x = torch.randn(20, 128 if domain == "source" else bands, 9, 9).cuda()
            out, mapped, f, cam = run(net, x, domain)
            check(torch.equal(f, mapped + cam.scaler_pos * cam.pos_embed * cam.pos_encode)
                  and same(out, run(swapped, x, domain)[0])
                  and not torch.equal(out[1], run(ref, x, domain)[0][1]),
                  f"{title} {domain} {'train' if training else 'eval'}: F = Map(x) + pos_embed * map, "
                  "same outputs as FDFSL.py with this map")

    net.train()
    for domain, cam in zip(("source", "target"), branches(net)):
        x = torch.randn(20, 128 if domain == "source" else bands, 9, 9).cuda()
        net.zero_grad()
        net(x, domain=domain)[0].pow(2).sum().backward()
        grad = cam.pos_embed.grad
        check(grad is not None and bool(grad.abs().sum() > 0), f"{title} {domain}: pos_embed is trained")


def check_no_micd(name: str, bands: int, ref, ref_rng, net, rng) -> None:
    title = f"{name} no_micd"
    remove_micd(net)  # the training script does this right after weights_init
    weights = ref.state_dict()
    rest = {key: value for key, value in weights.items() if "_mapping.CAM." not in key}
    check(same_weights(rest, net.state_dict()) and torch.equal(ref_rng, rng),
          f"{title}: everything but hor_Block has the same weights and random state as FDFSL.py")
    check(not any(type(module).__name__ == "hor_Block" for module in net.modules()),
          f"{title}: no hor_Block is left in either branch")
    sizes = [sum(p.numel() for p in model.parameters()) for model in (ref, net)]
    blocks = sum(p.numel() for cam in branches(ref) for p in cam.parameters())
    check(sizes[0] - sizes[1] == blocks, f"{title} parameters: {sizes[0]} -> {sizes[1]}")

    swapped = copy.deepcopy(ref)  # FDFSL.py's own network, with only its mappings replaced
    swapped.source_mapping, swapped.target_mapping = (
        torch.nn.Sequential(mapping.preconv, mapping.preconv_bn)
        for mapping in (swapped.source_mapping, swapped.target_mapping))
    for training in (True, False):
        net.train(training)
        swapped.train(training)
        for domain in ("source", "target", "test"):
            x = torch.randn(20, 128 if domain == "source" else bands, 9, 9).cuda()
            seen = {}
            branch = net.source_mapping if domain == "source" else net.target_mapping
            hooks = [
                branch.preconv_bn.register_forward_hook(lambda m, i, o: seen.update(mapped=o.clone())),
                branch.register_forward_hook(lambda m, i, o: seen.update(returned=o.clone()))]
            with torch.no_grad():
                out, wanted = net(x, domain=domain), swapped(x, domain=domain)
            for hook in hooks:
                hook.remove()
            check(torch.equal(seen["returned"], seen["mapped"]) and same(out, wanted),
                  f"{title} {domain} {'train' if training else 'eval'}: Mapping returns BN(Conv(x)) once, "
                  "same outputs as FDFSL.py with this mapping")

    net.train()
    for domain, mapping in (("source", net.source_mapping), ("target", net.target_mapping)):
        x = torch.randn(20, 128 if domain == "source" else bands, 9, 9).cuda()
        net.zero_grad()
        net(x, domain=domain)[0].pow(2).sum().backward()
        grad = mapping.preconv.weight.grad
        check(grad is not None and bool(grad.abs().sum() > 0), f"{title} {domain}: the mapping is trained")


def check_fusion(name: str, bands: int, ref, ref_rng, net, rng, percent: int) -> None:
    title = f"{name} shallow={percent}%"
    check(same_weights(ref.state_dict(), net.state_dict()) and torch.equal(ref_rng, rng),
          f"{title}: same weights and random state as FDFSL.py")
    ref, share = copy.deepcopy(ref), percent / 100
    for training in (True, False):
        ref.train(training)
        net.train(training)
        for domain in ("source", "target", "test"):
            x = torch.randn(20, 128 if domain == "source" else bands, 9, 9).cuda()
            seen = {}
            hooks = [
                net.fc_norm.register_forward_hook(lambda m, i, o: seen.update(shallow=o)),
                net.feature_encoder.register_forward_hook(lambda m, i, o: seen.update(deep=o))]
            with torch.no_grad():
                out, wanted = net(x, domain=domain), ref(x, domain=domain)
            for hook in hooks:
                hook.remove()
            equal = all(torch.allclose(a, b, rtol=1e-4, atol=1e-4) for a, b in zip(out[:2], wanted[:2]))
            check(torch.allclose(out[1], share * seen["shallow"] + (1 - share) * seen["deep"],
                                 rtol=1e-4, atol=1e-4) and equal == (percent == 50),
                  f"{title} {domain} {'train' if training else 'eval'}: weighted sum of the branches, "
                  f"{'same outputs as' if percent == 50 else 'other outputs than'} FDFSL.py")

    net.train()
    x = torch.randn(20, bands, 9, 9).cuda()
    net.zero_grad()
    net(x, domain="target")[0].pow(2).sum().backward()
    for branch, weight, used in (("shallow", net.fea_emd.weight, percent > 0),
                                 ("deep", net.feature_encoder.conv.weight, percent < 100)):
        check(bool(weight.grad.abs().sum() > 0) == used,
              f"{title}: the {branch} branch {'gets' if used else 'gets no'} gradient from the outputs")


def main() -> None:
    # Results/ is left out: FDFSL.py itself appends to those logs whenever it runs.
    changed = subprocess.check_output(
        ["git", "-C", str(REPO), "diff", "--name-only", IMPORT_COMMIT, "--", ".",
         ":(exclude)baselines", ":(exclude)Results"], text=True).split()
    check(not changed, f"original files unchanged since {IMPORT_COMMIT} {changed or ''}")

    pristine, original, none = original_source(), *(
        build_source(make_config(mode)) for mode in ("original", "none"))
    built = definitions(original)
    expected = definitions(pristine.replace(".next()", ".__next__()"))  # for newer PyTorch
    check(all(built.get(name) == code for name, code in expected.items()),
          "original: every class and function is FDFSL.py's (only .next() became .__next__())")

    expected = ["+import mechanisms",
                "-        self.pos_encode= torch.from_numpy(self.Position(9)).cuda()",
                "-        self.pos_embed = nn.Parameter(torch.ones(1, dim, 9, 9))",
                "+        self.cpe = mechanisms.build('none', dim)",
                "-        x = x + self.scaler_pos *self.pos_embed*self.pos_encode",
                "+        x = self.cpe(x)"]
    check(changed_lines(original, none, "none") == sorted(expected), "none: only the CPE lines differ")

    gaussian = {sigma: build_source(make_config("gaussian", sigma)) for sigma in SIGMAS}
    for sigma, source in gaussian.items():
        expected = ["+import mechanisms",
                    "-        self.pos_encode= torch.from_numpy(self.Position(9)).cuda()",
                    f"+        self.pos_encode= mechanisms.build_map('gaussian', dim, cpe_sigma={sigma}).cuda()"]
        check(changed_lines(original, source, f"gaussian sigma={sigma}") == sorted(expected),
              f"gaussian sigma={sigma}: only the fixed map differs")
    check(make_config("gaussian") == make_config("gaussian", 1.5), "gaussian: the default sigma is 1.5")

    no_micd = build_source(make_config("no_micd"))
    expected = ["+import mechanisms",
                "-        x_attn = self.CAM(x)",
                "-        return x+x_attn",
                "+        return x",
                "+    mechanisms.remove_micd(feature_encoder)"]
    check(changed_lines(original, no_micd, "no_micd") == sorted(expected),
          "no_micd: only the use of hor_Block differs")

    fusion = {percent: build_source(make_config("original", shallow=percent))
              for percent in SHALLOW_PERCENTS}
    for percent, source in fusion.items():
        expected = ["-        feature=(feature_shellow+feature_final)/2",
                    f"+        feature={percent / 100}*feature_shellow+{1 - percent / 100}*feature_final"]
        check(changed_lines(original, source, f"shallow={percent}%") == sorted(expected),
              f"shallow={percent}%: only the fusion line differs")

    configs = [make_config(mode) for mode in MODES if mode != "gaussian"]
    configs += [make_config("gaussian", sigma) for sigma in SIGMAS]
    configs += [make_config("original", shallow=percent) for percent in SHALLOW_PERCENTS]
    names = [experiment_name(config, "IP", 5, "dev") for config in configs]
    print("\n".join("    " + name for name in names))
    check(len(set(names)) == len(names) and names[:2] == [
        "fdfsl_cpe-original_ip_k5_dev_ep1000_log", "fdfsl_cpe-none_ip_k5_dev_ep1000_log"],
          "every variant has its own experiment name; original and none keep theirs")

    for name, bands, classes in (("UP", 103, 9), ("IP", 200, 16), ("SA", 204, 16)):
        ref, ref_rng = network(pristine, bands, classes)
        ori, ori_rng = network(original, bands, classes)
        non, non_rng = network(none, bands, classes)
        weights = ref.state_dict()
        check(same_weights(weights, ori.state_dict()) and torch.equal(ref_rng, ori_rng),
              f"{name} original: same initial weights and random state as FDFSL.py")
        rest = {key: value for key, value in weights.items() if key not in POSITION}
        check(len(weights) - len(rest) == 2 and same_weights(rest, non.state_dict())
              and torch.equal(ref_rng, non_rng),
              f"{name} none: only the two pos_embed tensors are gone, the rest is identical")
        sizes = [sum(p.numel() for p in net.parameters()) for net in (ref, non)]
        check(sizes[0] - sizes[1] == 2 * 100 * 9 * 9, f"{name} parameters: {sizes[0]} -> {sizes[1]}")

        for sigma, source in gaussian.items():
            check_gaussian(name, bands, ref, ref_rng, *network(source, bands, classes), sigma)

        for percent, source in fusion.items():
            check_fusion(name, bands, ref, ref_rng, *network(source, bands, classes), percent)

        check_no_micd(name, bands, ref, ref_rng, *network(no_micd, bands, classes))

        zero = copy.deepcopy(ref)  # FDFSL.py's own network with E_pos = 0
        with torch.no_grad():
            zero.source_mapping.CAM.pos_embed.zero_()
            zero.target_mapping.CAM.pos_embed.zero_()

        for training in (True, False):
            for net in (ref, ori, non, zero):
                net.train(training)
            for domain in ("source", "target", "test"):
                x = torch.randn(20, 128 if domain == "source" else bands, 9, 9).cuda()
                label = f"{name} {domain} {'train' if training else 'eval'}"
                ref_out, *_ = run(ref, x, domain)
                ori_out, mapped, f, cam = run(ori, x, domain)
                check(same(ref_out, ori_out), f"{label} original: same outputs as FDFSL.py")
                check(torch.equal(f, mapped + cam.scaler_pos * cam.pos_embed * cam.pos_encode)
                      and not torch.equal(f, mapped), f"{label} original: F = Map(x) + E_pos")
                non_out, mapped, f, _ = run(non, x, domain)
                check(torch.equal(f, mapped), f"{label} none: F = Map(x)")
                check(same(non_out, run(zero, x, domain)[0]),
                      f"{label} none: same outputs as FDFSL.py with E_pos = 0")
                check(not torch.equal(ref_out[1], non_out[1]), f"{label}: CPE changes the features")
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
