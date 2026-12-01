"""PREREG-ADDENDUM-2 A1: preregistered twin acceptance test (PREREGISTRATION section 5.2, DEVIATIONS A8)
for the new encoders, using the wrappers of scripts/18_new_encoders_pilot.py.

Test: every parameter (weight) tensor of a twin differs from the checkpoint and from the other twins;
tensors that the default initialisation sets to constants (e.g. normalisation scales) are listed, not
failed (as tests_chronos/test_chronos.py for Chronos-T5). Buffers are not tested (A8).

Run per model in its env (CPU):
  envs/<env>/bin/python scripts/19_a1_twin_acceptance.py <model>   -> results/a1/twin_acceptance_<model>.json
"""
import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 7, 42, 123, 2026)


def params(f):
    mod = f.p.model if hasattr(f, "p") else (f.m if hasattr(f, "m") else f.b)
    return {k: v.detach().cpu().clone() for k, v in mod.named_parameters()}


def main(model):
    spec = importlib.util.spec_from_file_location("pilot18", ROOT / "scripts" / "18_new_encoders_pilot.py")
    P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
    _, repo, rev = P.MODELS[model]
    pre = params(P.WRAP[model]("pre", repo, rev, "cpu"))
    tws = [params(P.WRAP[model](f"twin{s}", repo, rev, "cpu")) for s in SEEDS]
    names_match = all(set(t) == set(pre) for t in tws)
    shapes_match = names_match and all(t[k].shape == pre[k].shape for t in tws for k in pre)
    eq_pre, const, eq_tw = [], [], []
    for k, v in pre.items():
        ts = [t[k] for t in tws]
        if any(torch.equal(t, v) for t in ts):
            eq_pre.append(k)
        if any(torch.equal(ts[i], ts[j]) for i in range(5) for j in range(i + 1, 5)):
            f = ts[0].flatten()
            (const if bool(torch.all(f == f[0])) else eq_tw).append(k)
    # a constant-initialised tensor is allowed to equal the checkpoint only if the checkpoint has the
    # same constant (i.e. it was not trained away from it); list both cases explicitly
    eq_pre_nonconst = [k for k in eq_pre if k not in const]
    res = dict(model=model, repo=repo, revision=rev, n_param_tensors=len(pre),
               n_params=int(sum(v.numel() for v in pre.values())),
               names_match=names_match, shapes_match=shapes_match,
               equal_to_checkpoint=eq_pre, equal_to_checkpoint_nonconstant=eq_pre_nonconst,
               constant_init_shared_between_twins=const, equal_between_twins_nonconstant=eq_tw)
    res["passed"] = bool(shapes_match and not eq_pre_nonconst and not eq_tw)
    out = ROOT / "results" / "a1" / f"twin_acceptance_{model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v if not isinstance(v, list) else (len(v), v[:8])) for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
