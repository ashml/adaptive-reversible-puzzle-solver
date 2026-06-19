import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent


GENERIC_GYM = r'''
import json, os, random
import numpy as np

SPEC = json.loads(r"""__SPEC_JSON__""")
ENV_ID = SPEC["env_id"]
SCRAMBLE_LENGTHS_DEFAULT = SPEC["lengths"]
NUM_INSTANCES_DEFAULT = 1000

CONTENT_EMPTY=0; CONTENT_NUM=1; CONTENT_COLOR=2; CONTENT_MASKED=3
ACTION_SWAP=0; ACTION_ROTATE=1; ACTION_TOGGLE=2; ACTION_PERMUTE=3
AXIS_NONE=-1; AXIS_X=0; AXIS_Y=1; AXIS_Z=2
DIRECTION_NEG=-1; DIRECTION_NONE=0; DIRECTION_POS=1

def to_jsonable(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, tuple): return [to_jsonable(v) for v in x]
    if isinstance(x, list): return [to_jsonable(v) for v in x]
    if isinstance(x, dict): return {k: to_jsonable(v) for k, v in x.items()}
    return x

def norm(i, n):
    return 0.0 if n <= 1 else float(i) / float(n - 1)

class Env:
    def __init__(self):
        self.n = int(SPEC["n"])
        self.shape = SPEC.get("shape", [self.n, 1])
        self.goal_values = np.asarray(SPEC["goal_values"], dtype=np.int32)
        self.goal_types = np.asarray(SPEC["goal_types"], dtype=np.int16)
        self.values = self.goal_values.copy()
        self.types = self.goal_types.copy()
        self.ops = SPEC["ops"]
        self.actions = [op["name"] for op in self.ops]
        self.name_to_op = {op["name"]: op for op in self.ops}
        self.mode = SPEC.get("mode", "static")
        self.inv = {}
        for op in self.ops:
            if op["kind"] == "toggle":
                self.inv[op["name"]] = op["name"]
                continue
            src = op.get("src", [])
            dst = op.get("dst", [])
            self.inv[op["name"]] = op["name"]
            for cand in self.ops:
                if cand["kind"] != "perm":
                    continue
                if cand.get("src", []) == dst and cand.get("dst", []) == src:
                    self.inv[op["name"]] = cand["name"]
                    break

    def reset(self, seed=None):
        self.values = self.goal_values.copy()
        self.types = self.goal_types.copy()
        return self.get_state()

    def get_state(self):
        if len(self.shape) == 2 and self.shape[0] * self.shape[1] == self.n:
            return self.values.reshape(self.shape).copy()
        return self.values.copy()

    def set_state(self, state):
        self.values = np.asarray(state, dtype=np.int32).reshape(self.n).copy()
        self.types = self.goal_types.copy()

    def solved_state(self):
        if len(self.shape) == 2 and self.shape[0] * self.shape[1] == self.n:
            return self.goal_values.reshape(self.shape).copy()
        return self.goal_values.copy()

    def is_solved(self):
        return bool(np.array_equal(self.values, self.goal_values))

    def valid_actions(self):
        if self.mode == "sliding":
            h, w = self.shape
            z = int(np.where(self.values == 0)[0][0])
            r, c = divmod(z, w)
            acts = []
            if c > 0: acts.append("X-")
            if c + 1 < w: acts.append("X+")
            if r > 0: acts.append("Y-")
            if r + 1 < h: acts.append("Y+")
            return acts
        if self.mode == "hanoi":
            pegs = int(SPEC.get("pegs", 3))
            top = {}
            for disk, peg in enumerate(self.values):
                p = int(peg)
                if p not in top or disk < top[p]:
                    top[p] = disk
            acts = []
            for a in range(pegs):
                if a not in top:
                    continue
                disk = top[a]
                for b in range(pegs):
                    if a == b:
                        continue
                    if b not in top or disk < top[b]:
                        acts.append(f"M_{a}_{b}")
            return acts
        return list(self.actions)

    def inverse_action(self, a):
        if self.mode == "sliding":
            return {"X-": "X+", "X+": "X-", "Y-": "Y+", "Y+": "Y-"}.get(a, a)
        if self.mode == "hanoi":
            _, s, d = a.split("_")
            return f"M_{d}_{s}"
        return self.inv.get(a, a)

    def step(self, a):
        if self.mode == "sliding":
            h, w = self.shape
            z = int(np.where(self.values == 0)[0][0])
            r, c = divmod(z, w)
            dr, dc = {"X-": (0, -1), "X+": (0, 1), "Y-": (-1, 0), "Y+": (1, 0)}[a]
            nr, nc = r + dr, c + dc
            nz = nr * w + nc
            self.values[z], self.values[nz] = self.values[nz], self.values[z]
            return self.get_state(), int(self.is_solved()), self.is_solved(), {}
        if self.mode == "hanoi":
            _, s, d = a.split("_")
            s = int(s); d = int(d)
            disks = [i for i, peg in enumerate(self.values) if int(peg) == s]
            if not disks:
                raise ValueError(a)
            disk = min(disks)
            dst_disks = [i for i, peg in enumerate(self.values) if int(peg) == d]
            if dst_disks and min(dst_disks) < disk:
                raise ValueError(a)
            self.values[disk] = d
            return self.get_state(), int(self.is_solved()), self.is_solved(), {}
        op = self.name_to_op[a]
        if op["kind"] == "toggle":
            idx = np.asarray(op["src"], dtype=np.int32)
            mod = int(op.get("mod", 2))
            self.values[idx] = (self.values[idx] + 1) % mod
        else:
            src = np.asarray(op["src"], dtype=np.int32)
            dst = np.asarray(op["dst"], dtype=np.int32)
            old = self.values.copy()
            self.values[dst] = old[src]
        return self.get_state(), int(self.is_solved()), self.is_solved(), {}

    def scramble(self, length, seed=None, no_backtrack=True):
        rng = random.Random(seed)
        self.reset(seed)
        out = []
        prev = None
        for _ in range(length):
            acts = self.valid_actions()
            if no_backtrack and prev is not None:
                inv = self.inverse_action(prev)
                acts = [a for a in acts if a != inv] or self.valid_actions()
            a = rng.choice(acts)
            self.step(a)
            out.append(a)
            prev = a
        return self.get_state(), out

    def _positions(self):
        if len(self.shape) == 2:
            h, w = self.shape
            return [[norm(c, w), norm(r, h), 0.0] for r in range(h) for c in range(w)]
        side = max(1, int(np.ceil(np.sqrt(self.n))))
        return [[norm(i % side, side), norm(i // side, side), 0.0] for i in range(self.n)]

    def encode_state(self, state=None):
        vals = self.values if state is None else np.asarray(state, dtype=np.int32).reshape(self.n)
        return {
            "positions": self._positions(),
            "content_types": self.goal_types.tolist(),
            "content_values": vals.astype(int).tolist(),
            "target_types": self.goal_types.astype(int).tolist(),
            "target_values": self.goal_values.astype(int).tolist(),
        }

    def encode_actions(self, actions=None, state=None):
        if actions is None:
            actions = self.valid_actions()
        if self.mode == "sliding":
            return {
                "actions": list(actions),
                "action_types": [ACTION_SWAP] * len(actions),
                "axes": [AXIS_NONE] * len(actions),
                "indices": list(range(len(actions))),
                "directions": [DIRECTION_NONE] * len(actions),
                "affected": [[] for _ in actions],
                "map_from": [[] for _ in actions],
                "map_to": [[] for _ in actions],
            }
        if self.mode == "hanoi":
            return {
                "actions": list(actions),
                "action_types": [ACTION_PERMUTE] * len(actions),
                "axes": [AXIS_NONE] * len(actions),
                "indices": list(range(len(actions))),
                "directions": [DIRECTION_NONE] * len(actions),
                "affected": [[] for _ in actions],
                "map_from": [[] for _ in actions],
                "map_to": [[] for _ in actions],
            }
        ats, axes, idxs, dirs, aff, mf, mt = [], [], [], [], [], [], []
        for a in actions:
            op = self.name_to_op[a]
            src = [int(x) for x in op.get("src", [])]
            dst = [int(x) for x in op.get("dst", [])]
            kind = op["kind"]
            ats.append(ACTION_TOGGLE if kind == "toggle" else ACTION_PERMUTE)
            axes.append(int(op.get("axis", AXIS_NONE)))
            idxs.append(int(op.get("index", 0)))
            dirs.append(int(op.get("direction", DIRECTION_NONE)))
            aff.append(src if kind == "toggle" else sorted(set(src + dst)))
            mf.append([] if kind == "toggle" else src)
            mt.append([] if kind == "toggle" else dst)
        return {
            "actions": list(actions),
            "action_types": ats,
            "axes": axes,
            "indices": idxs,
            "directions": dirs,
            "affected": aff,
            "map_from": mf,
            "map_to": mt,
        }

def make_env():
    return Env()
'''


def op_perm(name, src, dst, axis=-1, direction=0, index=0):
    return {"name": name, "kind": "perm", "src": list(src), "dst": list(dst), "axis": axis, "direction": direction, "index": index}


def op_toggle(name, src, mod=2, index=0):
    return {"name": name, "kind": "toggle", "src": sorted(set(src)), "mod": mod, "index": index}


TIER_CFG = {
    "easy": {"size": -1, "length_mul": 0.65},
    "medium": {"size": 0, "length_mul": 1.0},
    "hard": {"size": 1, "length_mul": 1.45},
    "brutal": {"size": 2, "length_mul": 2.0},
}


def scaled_lengths(lengths, tier):
    mul = TIER_CFG.get(tier, TIER_CFG["medium"])["length_mul"]
    return sorted(set(max(1, int(round(x * mul))) for x in lengths))


def rand_range(rng, lo, hi, tier, cap_hi=None):
    bump = TIER_CFG.get(tier, TIER_CFG["medium"])["size"]
    lo = max(2, lo + bump)
    hi = hi + bump
    if cap_hi is not None:
        hi = min(hi, cap_hi)
    lo = min(lo, hi)
    return rng.randint(lo, hi)


def make_rowcol(rng, i, tier="medium"):
    h = rand_range(rng, 3, 7, tier, cap_hi=9)
    w = rand_range(rng, 3, 8, tier, cap_hi=10)
    n = h * w
    vals = []
    if rng.random() < 0.55:
        for _r in range(h):
            vals.extend(range(1, w + 1))
        ctype = 2
    else:
        vals = list(range(1, n + 1))
        ctype = 1
    ops = []
    for r in range(h):
        cells = [r * w + c for c in range(w)]
        ops.append(op_perm(f"L_{r}", cells, cells[-1:] + cells[:-1], axis=0, direction=-1, index=r))
        ops.append(op_perm(f"R_{r}", cells, cells[1:] + cells[:1], axis=0, direction=1, index=r))
    for c in range(w):
        cells = [r * w + c for r in range(h)]
        ops.append(op_perm(f"U_{c}", cells, cells[-1:] + cells[:-1], axis=1, direction=-1, index=c))
        ops.append(op_perm(f"D_{c}", cells, cells[1:] + cells[:1], axis=1, direction=1, index=c))
    return {
        "env_id": f"broad_{tier}_rowcol_{i}",
        "family": "rowcol",
        "tier": tier,
        "n": n,
        "shape": [h, w],
        "goal_values": vals,
        "goal_types": [ctype] * n,
        "ops": ops,
        "lengths": scaled_lengths([20, 35, 55, 80], tier),
    }


def make_lights(rng, i, tier="medium"):
    h = rand_range(rng, 4, 8, tier, cap_hi=10)
    w = rand_range(rng, 4, 8, tier, cap_hi=10)
    torus = rng.random() < 0.45
    diag = rng.random() < 0.35
    knight = rng.random() < 0.15
    ops = []
    for r in range(h):
        for c in range(w):
            cells = [(r, c), (r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
            if diag:
                cells += [(r - 1, c - 1), (r - 1, c + 1), (r + 1, c - 1), (r + 1, c + 1)]
            if knight:
                cells += [(r - 2, c - 1), (r - 2, c + 1), (r + 2, c - 1), (r + 2, c + 1)]
            flat = []
            for rr, cc in cells:
                if torus:
                    flat.append((rr % h) * w + (cc % w))
                elif 0 <= rr < h and 0 <= cc < w:
                    flat.append(rr * w + cc)
            ops.append(op_toggle(f"P_{r}_{c}", flat, index=r * w + c))
    n = h * w
    return {
        "env_id": f"broad_{tier}_lights_{i}",
        "family": "lights",
        "tier": tier,
        "n": n,
        "shape": [h, w],
        "goal_values": [0] * n,
        "goal_types": [1] * n,
        "ops": ops,
        "lengths": scaled_lengths([20, 35, 60, 90], tier),
    }


def make_cycles(rng, i, tier="medium"):
    n = rand_range(rng, 18, 48, tier, cap_hi=64)
    ops = []
    cycles = []
    for j in range(rand_range(rng, 7, 18, tier, cap_hi=28)):
        k = rng.randint(3, min(10, n))
        cells = rng.sample(range(n), k)
        cycles.append(cells)
        ops.append(op_perm(f"C{j}+", cells, cells[1:] + cells[:1], axis=2, direction=1, index=j))
        ops.append(op_perm(f"C{j}-", cells, cells[-1:] + cells[:-1], axis=2, direction=-1, index=j))
    return {
        "env_id": f"broad_{tier}_cycles_{i}",
        "family": "cycles",
        "tier": tier,
        "n": n,
        "shape": [1, n],
        "goal_values": list(range(1, n + 1)),
        "goal_types": [1] * n,
        "ops": ops,
        "lengths": scaled_lengths([30, 50, 75, 100], tier),
    }


def make_mixed(rng, i, tier="medium"):
    base = make_rowcol(rng, i, tier=tier)
    n = base["n"]
    base["env_id"] = f"broad_{tier}_mixed_{i}"
    base["family"] = "mixed"
    base["tier"] = tier
    base["goal_values"] = [v % 2 for v in base["goal_values"]]
    base["goal_types"] = [1] * n
    for j in range(max(6, n // 3)):
        k = rng.randint(3, min(9, n))
        base["ops"].append(op_toggle(f"T_{j}", rng.sample(range(n), k), index=j))
    base["lengths"] = scaled_lengths([20, 35, 55, 80], tier)
    return base


def make_random_rules(rng, i, tier="medium"):
    n = rand_range(rng, 20, 54, tier, cap_hi=72)
    binary = rng.random() < 0.45
    vals = [0] * n if binary else list(range(1, n + 1))
    ctype = 1 if binary else rng.choice([1, 2])
    ops = []
    for j in range(rand_range(rng, 12, 28, tier, cap_hi=38)):
        if binary and rng.random() < 0.55:
            ops.append(op_toggle(f"T{j}", rng.sample(range(n), rng.randint(2, min(10, n))), index=j))
        else:
            k = rng.randint(2, min(10, n))
            src = rng.sample(range(n), k)
            dst = src[1:] + src[:1] if rng.random() < 0.55 else rng.sample(src, len(src))
            ops.append(op_perm(f"A{j}a", src, dst, index=j))
            ops.append(op_perm(f"A{j}b", dst, src, index=j))
    return {
        "env_id": f"broad_{tier}_random_{i}",
        "family": "random_rules",
        "tier": tier,
        "n": n,
        "shape": [1, n],
        "goal_values": vals,
        "goal_types": [ctype] * n,
        "ops": ops,
        "lengths": scaled_lengths([25, 45, 70, 100], tier),
    }


def make_pancake(rng, i, tier="medium"):
    n = rand_range(rng, 10, 28, tier, cap_hi=40)
    ops = []
    for k in range(2, n + 1):
        src = list(range(k))
        dst = list(reversed(src))
        ops.append(op_perm(f"F_{k}", src, dst, index=k))
    return {
        "env_id": f"broad_{tier}_pancake_{i}",
        "family": "pancake",
        "tier": tier,
        "n": n,
        "shape": [1, n],
        "goal_values": list(range(1, n + 1)),
        "goal_types": [1] * n,
        "ops": ops,
        "lengths": scaled_lengths([15, 25, 40, 65], tier),
    }


def make_topspin(rng, i, tier="medium"):
    n = rand_range(rng, 14, 32, tier, cap_hi=48)
    window = rng.randint(4, min(8, n - 2))
    ops = []
    all_cells = list(range(n))
    # Rotate the ring and reverse a fixed window, the classic TopSpin move set.
    ops.append(op_perm("R+", all_cells, all_cells[1:] + all_cells[:1], axis=2, direction=1, index=0))
    ops.append(op_perm("R-", all_cells, all_cells[-1:] + all_cells[:-1], axis=2, direction=-1, index=0))
    win = list(range(window))
    ops.append(op_perm("T", win, list(reversed(win)), axis=2, direction=0, index=window))
    return {
        "env_id": f"broad_{tier}_topspin_{i}",
        "family": "topspin",
        "tier": tier,
        "n": n,
        "shape": [1, n],
        "goal_values": list(range(1, n + 1)),
        "goal_types": [1] * n,
        "ops": ops,
        "lengths": scaled_lengths([25, 45, 70, 100], tier),
    }


def make_token_swap(rng, i, tier="medium"):
    h = rand_range(rng, 3, 6, tier, cap_hi=8)
    w = rand_range(rng, 3, 7, tier, cap_hi=9)
    n = h * w
    ops = []
    edges = []
    for r in range(h):
        for c in range(w):
            u = r * w + c
            if c + 1 < w:
                edges.append((u, u + 1))
            if r + 1 < h:
                edges.append((u, u + w))
    # Add a few long chords to mimic non-grid token swapping instances.
    for _ in range(max(1, n // 5)):
        a, b = rng.sample(range(n), 2)
        edges.append((a, b))
    seen = set()
    for j, (a, b) in enumerate(edges):
        e = tuple(sorted((a, b)))
        if e in seen:
            continue
        seen.add(e)
        ops.append(op_perm(f"S_{a}_{b}", [a, b], [b, a], index=j))
    return {
        "env_id": f"broad_{tier}_tokenswap_{i}",
        "family": "token_swap",
        "tier": tier,
        "n": n,
        "shape": [h, w],
        "goal_values": list(range(1, n + 1)),
        "goal_types": [1] * n,
        "ops": ops,
        "lengths": scaled_lengths([20, 35, 55, 80], tier),
    }


def make_sliding(rng, i, tier="medium"):
    h = rand_range(rng, 3, 5, tier, cap_hi=6)
    w = rand_range(rng, 3, 5, tier, cap_hi=6)
    n = h * w
    vals = list(range(1, n)) + [0]
    return {
        "env_id": f"broad_{tier}_sliding_{i}",
        "family": "sliding",
        "tier": tier,
        "mode": "sliding",
        "n": n,
        "shape": [h, w],
        "goal_values": vals,
        "goal_types": [1] * (n - 1) + [0],
        "ops": [],
        "lengths": scaled_lengths([20, 35, 55, 80], tier),
    }


def make_hanoi(rng, i, tier="medium"):
    disks = rand_range(rng, 6, 10, tier, cap_hi=13)
    pegs = 4 if rng.random() < 0.35 else 3
    return {
        "env_id": f"broad_{tier}_hanoi_{i}",
        "family": "hanoi",
        "tier": tier,
        "mode": "hanoi",
        "pegs": pegs,
        "n": disks,
        "shape": [1, disks],
        "goal_values": [0] * disks,
        "goal_types": [1] * disks,
        "ops": [{"name": f"M_{a}_{b}", "kind": "dynamic"} for a in range(pegs) for b in range(pegs) if a != b],
        "lengths": scaled_lengths([20, 35, 60, 90], tier),
    }


MAKERS = [
    make_rowcol,
    make_lights,
    make_cycles,
    make_mixed,
    make_random_rules,
    make_pancake,
    make_topspin,
    make_token_swap,
    make_sliding,
    make_hanoi,
]


def make_specs(count, seed, tiers):
    rng = random.Random(seed)
    specs = []
    for i in range(count):
        maker = MAKERS[i % len(MAKERS)]
        tier = tiers[i % len(tiers)]
        specs.append(maker(rng, i, tier=tier))
    return specs


def gym_source(spec):
    src = GENERIC_GYM.replace("__SPEC_JSON__", json.dumps(spec, separators=(",", ":")))
    return src


def scale_lengths(lengths, factor):
    return sorted(set(max(1, int(round(float(x) * float(factor)))) for x in lengths))


def run(cmd, cwd, env, timeout):
    t0 = time.time()
    p = subprocess.run(cmd, cwd=cwd, env=env, timeout=timeout, text=True, capture_output=True)
    return {"code": p.returncode, "sec": time.time() - t0, "stdout": p.stdout[-2000:], "stderr": p.stderr[-2000:]}


def copy_submit(name, dst):
    src = ROOT if name == "solution" else ROOT / f"{name}_submit"
    for fn in ["train.py", "solve.py", "Dockerfile"]:
        shutil.copy2(src / fn, dst / fn)


def bench_one(submit, spec, num_instances, train_time, solve_time, seed):
    with tempfile.TemporaryDirectory(prefix=f"broad_{submit}_{spec['env_id']}_") as td:
        work = Path(td)
        copy_submit(submit, work)
        (work / "gym.py").write_text(gym_source(spec), encoding="utf-8")
        shutil.copy2(ROOT / "baseline" / "generate_states.py", work / "generate_states.py")
        shutil.copy2(ROOT / "baseline" / "check.py", work / "check.py")
        env = os.environ.copy()
        env["ENV_ID"] = spec["env_id"]
        env["TRAIN_TIME_LIMIT"] = str(train_time)
        env["SOLVE_TIME_LIMIT"] = str(solve_time)
        steps = [
            run([sys.executable, "generate_states.py", "--num_instances", str(num_instances), "--seed", str(seed)], work, env, 120),
            run([sys.executable, "train.py"], work, env, train_time + 60),
            run([sys.executable, "solve.py"], work, env, solve_time + 60),
            run([sys.executable, "check.py"], work, env, 120),
        ]
        score = {}
        if (work / "score.json").exists():
            score = json.loads((work / "score.json").read_text(encoding="utf-8"))
        details = []
        if (work / "details.jsonl").exists():
            details = [json.loads(x) for x in (work / "details.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        solved = [d for d in details if d.get("solved")]
        return {
            "submit": submit,
            "env_id": spec["env_id"],
            "family": spec["family"],
            "tier": spec.get("tier", "medium"),
            "n": spec["n"],
            "num_actions": len(spec["ops"]),
            "scramble_lengths": spec["lengths"],
            "score": score.get("score", 0.0),
            "solved_rate": len(solved) / max(1, len(details)),
            "valid_rate": sum(bool(d.get("valid")) for d in details) / max(1, len(details)),
            "avg_moves": sum(d.get("moves", 0) for d in solved) / max(1, len(solved)),
            "time_sec": sum(s["sec"] for s in steps),
            "steps": steps,
        }


def all_steps_ok(report):
    return all(int(s.get("code", 1)) == 0 for s in report.get("steps", []))


def parse_factors(text):
    out = []
    for x in str(text).split(","):
        x = x.strip()
        if not x:
            continue
        try:
            out.append(float(x))
        except ValueError:
            pass
    if 1.0 not in out:
        out.append(1.0)
    uniq = []
    seen = set()
    for v in sorted(out):
        k = round(v, 6)
        if k in seen:
            continue
        seen.add(k)
        uniq.append(float(v))
    return uniq or [1.0]


def calibrate_spec_lengths(
    submit,
    spec,
    num_instances,
    train_time,
    solve_time,
    seed,
    solved_low,
    solved_high,
    factors,
    max_trials,
):
    base_lengths = list(spec.get("lengths", []))
    if not base_lengths:
        return spec, {"used": False, "reason": "no_lengths"}
    trials = list(factors[: max(1, int(max_trials))])
    target_mid = 0.5 * (float(solved_low) + float(solved_high))
    best = None
    tried = []
    idx = 0
    while idx < len(trials):
        factor = trials[idx]
        cand = dict(spec)
        cand["lengths"] = scale_lengths(base_lengths, factor)
        rep = bench_one(
            submit,
            cand,
            num_instances=num_instances,
            train_time=train_time,
            solve_time=solve_time,
            seed=seed + idx * 17,
        )
        sr = float(rep.get("solved_rate", 0.0))
        ok = all_steps_ok(rep)
        in_band = solved_low <= sr <= solved_high and ok
        band_penalty = 0.0 if in_band else min(abs(sr - solved_low), abs(sr - solved_high)) + (0.5 if not ok else 0.0)
        center_penalty = abs(sr - target_mid)
        score = (band_penalty, center_penalty, float(rep.get("score", 0.0)))
        tried.append(
            {
                "factor": factor,
                "lengths": cand["lengths"],
                "solved_rate": sr,
                "score": float(rep.get("score", 0.0)),
                "ok": ok,
            }
        )
        if best is None:
            best = (score, cand["lengths"], factor)
        else:
            prev = best[0]
            if score[0] < prev[0] or (score[0] == prev[0] and score[1] < prev[1]) or (
                score[0] == prev[0] and score[1] == prev[1] and score[2] > prev[2]
            ):
                best = (score, cand["lengths"], factor)
        if in_band:
            break
        # If all tested points are too hard/easy, expand factors adaptively.
        if idx + 1 == len(trials) and len(trials) < int(max_trials):
            solved_vals = [float(x["solved_rate"]) for x in tried]
            if solved_vals and max(solved_vals) < float(solved_low):
                next_factor = max(0.15, float(min(trials)) * 0.7)
                if all(abs(next_factor - t) > 1e-9 for t in trials):
                    trials.append(next_factor)
            elif solved_vals and min(solved_vals) > float(solved_high):
                next_factor = float(max(trials)) * 1.3
                if all(abs(next_factor - t) > 1e-9 for t in trials):
                    trials.append(next_factor)
        idx += 1
    if tried:
        solved_vals = [float(x["solved_rate"]) for x in tried]
        if max(solved_vals) < float(solved_low):
            pick = sorted(tried, key=lambda x: (-float(x["solved_rate"]), float(x["factor"])))[0]
            best = ((0.0, 0.0, pick["score"]), pick["lengths"], pick["factor"])
        elif min(solved_vals) > float(solved_high):
            pick = sorted(tried, key=lambda x: (float(x["solved_rate"]), -float(x["factor"])))[0]
            best = ((0.0, 0.0, pick["score"]), pick["lengths"], pick["factor"])
    tuned = dict(spec)
    tuned["lengths"] = list(best[1]) if best is not None else base_lengths
    return tuned, {
        "used": True,
        "submit": submit,
        "base_lengths": base_lengths,
        "chosen_lengths": tuned["lengths"],
        "chosen_factor": None if best is None else best[2],
        "tried": tried,
    }


def compute_diagnostic(spec_reports, too_easy):
    if not spec_reports or too_easy:
        return 0.0
    scores = [float(r.get("score", 0.0)) for r in spec_reports]
    solved = [float(r.get("solved_rate", 0.0)) for r in spec_reports]
    valid = [float(r.get("valid_rate", 0.0)) for r in spec_reports]
    spread = max(scores) - min(scores)
    mean_solved = sum(solved) / max(1, len(solved))
    # Challenge peaks around ~50% solved and fades for trivial always-solved/never-solved cases.
    challenge = max(0.0, 1.0 - abs(mean_solved - 0.5) * 2.0)
    coverage_gap = max(0.0, 1.0 - mean_solved)
    mean_valid = max(0.0, min(1.0, sum(valid) / max(1, len(valid))))
    raw = (0.60 * spread + 0.25 * challenge + 0.15 * coverage_gap) * mean_valid
    return round(max(0.0, min(1.0, raw)), 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submits", default="solution")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--tiers", default="medium,hard,brutal")
    ap.add_argument("--num_instances", type=int, default=20)
    ap.add_argument("--train_time", type=int, default=90)
    ap.add_argument("--solve_time", type=int, default=90)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--mark_easy", action="store_true")
    ap.add_argument("--easy_score", type=float, default=1.90)
    ap.add_argument("--easy_solved", type=float, default=0.98)
    ap.add_argument("--adaptive_calibrate", action="store_true")
    ap.add_argument("--calibrate_submit", default="")
    ap.add_argument("--calibrate_instances", type=int, default=6)
    ap.add_argument("--calibrate_train_time", type=int, default=25)
    ap.add_argument("--calibrate_solve_time", type=int, default=25)
    ap.add_argument("--calibrate_solved_low", type=float, default=0.35)
    ap.add_argument("--calibrate_solved_high", type=float, default=0.90)
    ap.add_argument("--calibrate_factors", default="0.60,0.85,1.0,1.25,1.60,2.0")
    ap.add_argument("--calibrate_max_trials", type=int, default=5)
    ap.add_argument("--calibrate_seed_offset", type=int, default=7919)
    ap.add_argument("--out", default="broad_report.json")
    args = ap.parse_args()

    tiers = [x.strip() for x in args.tiers.split(",") if x.strip()]
    specs = make_specs(args.games, args.seed, tiers or ["medium"])
    submits = [x.strip() for x in args.submits.split(",") if x.strip()]
    factors = parse_factors(args.calibrate_factors)
    reports = []
    for idx, spec in enumerate(specs):
        calibrated = dict(spec)
        calibration = {"used": False}
        if args.adaptive_calibrate and submits:
            probe = args.calibrate_submit.strip() or submits[0]
            calibrated, calibration = calibrate_spec_lengths(
                submit=probe,
                spec=spec,
                num_instances=args.calibrate_instances,
                train_time=args.calibrate_train_time,
                solve_time=args.calibrate_solve_time,
                seed=args.seed + args.calibrate_seed_offset + idx * 31,
                solved_low=args.calibrate_solved_low,
                solved_high=args.calibrate_solved_high,
                factors=factors,
                max_trials=args.calibrate_max_trials,
            )
            print(
                json.dumps(
                    {
                        "calibration_env": calibrated["env_id"],
                        "probe": probe,
                        "base_lengths": spec.get("lengths", []),
                        "chosen_lengths": calibrated.get("lengths", []),
                        "factor": calibration.get("chosen_factor"),
                    },
                    ensure_ascii=False,
                )
            )
        spec_reports = []
        for submit in submits:
            rep = bench_one(submit, calibrated, args.num_instances, args.train_time, args.solve_time, args.seed)
            spec_reports.append(rep)
        too_easy = bool(spec_reports) and all(
            r.get("score", 0.0) >= args.easy_score and r.get("solved_rate", 0.0) >= args.easy_solved
            for r in spec_reports
        )
        diagnostic_value = compute_diagnostic(spec_reports, too_easy=bool(args.mark_easy and too_easy))
        for rep in spec_reports:
            rep["too_easy"] = bool(args.mark_easy and too_easy)
            rep["weight"] = 0.0 if rep["too_easy"] else 1.0
            rep["diagnostic_value"] = diagnostic_value
            rep["diagnostic_weight"] = round(float(rep["weight"]) * diagnostic_value, 6)
            rep["calibrated"] = bool(calibration.get("used", False))
            rep["calibration"] = calibration
            rep["base_lengths"] = spec.get("lengths", [])
            rep["effective_lengths"] = calibrated.get("lengths", spec.get("lengths", []))
            reports.append(rep)
            printable = {k: v for k, v in rep.items() if k != "steps"}
            print(json.dumps(printable, ensure_ascii=False, indent=2))
    (ROOT / args.out).write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

