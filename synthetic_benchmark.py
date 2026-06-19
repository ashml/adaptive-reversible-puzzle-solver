import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent


ROWCOL_GYM = r'''
import os, random, numpy as np
ENV_ID = os.environ.get("ENV_ID", "synthetic_rowcol")
SCRAMBLE_LENGTHS_DEFAULT = [20, 30, 40, 60]
NUM_INSTANCES_DEFAULT = 1000
CONTENT_EMPTY=0; CONTENT_NUM=1; CONTENT_COLOR=2; CONTENT_MASKED=3
ACTION_SWAP=0; ACTION_ROTATE=1; ACTION_TOGGLE=2; ACTION_PERMUTE=3
AXIS_NONE=-1; AXIS_X=0; AXIS_Y=1; AXIS_Z=2
DIRECTION_NEG=-1; DIRECTION_NONE=0; DIRECTION_POS=1
def to_jsonable(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,(np.integer,)): return int(x)
    if isinstance(x,tuple): return [to_jsonable(v) for v in x]
    if isinstance(x,list): return [to_jsonable(v) for v in x]
    if isinstance(x,dict): return {k:to_jsonable(v) for k,v in x.items()}
    return x
def norm(i,n): return 0.0 if n<=1 else float(i)/float(n-1)
class Env:
    def __init__(self):
        self.h=4; self.w=5
        self.goal=np.tile(np.arange(1,self.w+1,dtype=np.int32),(self.h,1))
        self.board=self.goal.copy()
    def reset(self, seed=None): self.board=self.goal.copy(); return self.get_state()
    def get_state(self): return self.board.copy()
    def set_state(self,state): self.board=np.array(state,dtype=np.int32).reshape(self.h,self.w)
    def solved_state(self): return self.goal.copy()
    def is_solved(self): return np.array_equal(self.board,self.goal)
    def valid_actions(self):
        return [f"L_{r}" for r in range(self.h)]+[f"R_{r}" for r in range(self.h)]+[f"U_{c}" for c in range(self.w)]+[f"D_{c}" for c in range(self.w)]
    def inverse_action(self,a):
        if a[0]=="L": return "R_"+a.split("_")[1]
        if a[0]=="R": return "L_"+a.split("_")[1]
        if a[0]=="U": return "D_"+a.split("_")[1]
        if a[0]=="D": return "U_"+a.split("_")[1]
        return a
    def step(self,a):
        k,i=a.split("_"); i=int(i)
        if k=="L": self.board[i]=np.roll(self.board[i],-1)
        elif k=="R": self.board[i]=np.roll(self.board[i],1)
        elif k=="U": self.board[:,i]=np.roll(self.board[:,i],-1)
        elif k=="D": self.board[:,i]=np.roll(self.board[:,i],1)
        else: raise ValueError(a)
        return self.get_state(), int(self.is_solved()), self.is_solved(), {}
    def scramble(self,length,seed=None,no_backtrack=True):
        rng=random.Random(seed); self.reset(seed); out=[]; prev=None
        for _ in range(length):
            acts=self.valid_actions()
            if no_backtrack and prev is not None:
                inv=self.inverse_action(prev); acts=[a for a in acts if a!=inv] or self.valid_actions()
            a=rng.choice(acts); self.step(a); out.append(a); prev=a
        return self.get_state(), out
    def encode_state(self,state=None):
        b=self.board if state is None else np.array(state,dtype=np.int32).reshape(self.h,self.w)
        pos=[]; ct=[]; cv=[]; tt=[]; tv=[]
        for r in range(self.h):
            for c in range(self.w):
                pos.append([norm(c,self.w),norm(r,self.h),0.0])
                ct.append(CONTENT_COLOR); cv.append(int(b[r,c]))
                tt.append(CONTENT_COLOR); tv.append(int(self.goal[r,c]))
        return {"positions":pos,"content_types":ct,"content_values":cv,"target_types":tt,"target_values":tv}
    def encode_actions(self,actions=None,state=None):
        if actions is None: actions=self.valid_actions()
        ats=[]; axes=[]; idx=[]; dirs=[]; aff=[]; mf=[]; mt=[]
        for a in actions:
            k,i=a.split("_"); i=int(i)
            if k in ("L","R"):
                cells=[i*self.w+c for c in range(self.w)]
                to=cells[-1:]+cells[:-1] if k=="L" else cells[1:]+cells[:1]
                axis=AXIS_X; dire=DIRECTION_NEG if k=="L" else DIRECTION_POS
            else:
                cells=[r*self.w+i for r in range(self.h)]
                to=cells[-1:]+cells[:-1] if k=="U" else cells[1:]+cells[:1]
                axis=AXIS_Y; dire=DIRECTION_NEG if k=="U" else DIRECTION_POS
            ats.append(ACTION_ROTATE); axes.append(axis); idx.append(i); dirs.append(dire); aff.append(cells); mf.append(cells); mt.append(to)
        return {"actions":actions,"action_types":ats,"axes":axes,"indices":idx,"directions":dirs,"affected":aff,"map_from":mf,"map_to":mt}
def make_env(): return Env()
'''


MIXED_GYM = r'''
import os, random, numpy as np
ENV_ID = os.environ.get("ENV_ID", "synthetic_mixed")
SCRAMBLE_LENGTHS_DEFAULT = [15, 25, 35, 45]
NUM_INSTANCES_DEFAULT = 1000
CONTENT_EMPTY=0; CONTENT_NUM=1; CONTENT_COLOR=2; CONTENT_MASKED=3
ACTION_SWAP=0; ACTION_ROTATE=1; ACTION_TOGGLE=2; ACTION_PERMUTE=3
AXIS_NONE=-1; AXIS_X=0; AXIS_Y=1; AXIS_Z=2
DIRECTION_NEG=-1; DIRECTION_NONE=0; DIRECTION_POS=1
def to_jsonable(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,(np.integer,)): return int(x)
    if isinstance(x,tuple): return [to_jsonable(v) for v in x]
    if isinstance(x,list): return [to_jsonable(v) for v in x]
    if isinstance(x,dict): return {k:to_jsonable(v) for k,v in x.items()}
    return x
def norm(i,n): return 0.0 if n<=1 else float(i)/float(n-1)
class Env:
    def __init__(self):
        self.h=5; self.w=5; self.n=self.h*self.w
        self.goal=np.zeros((self.h,self.w),dtype=np.int8); self.board=self.goal.copy()
        self.masks=[]
        for r in range(self.h):
            for c in range(self.w):
                cells=[]
                for rr,cc in [(r,c),(r-1,c),(r+1,c),(r,c-1),(r,c+1),(r-1,c-1),(r+1,c+1)]:
                    if 0<=rr<self.h and 0<=cc<self.w: cells.append(rr*self.w+cc)
                self.masks.append(cells)
    def reset(self,seed=None): self.board=self.goal.copy(); return self.get_state()
    def get_state(self): return self.board.copy()
    def set_state(self,state): self.board=np.array(state,dtype=np.int8).reshape(self.h,self.w)
    def solved_state(self): return self.goal.copy()
    def is_solved(self): return np.array_equal(self.board,self.goal)
    def valid_actions(self): return [f"T_{i}" for i in range(self.n)] + [f"S_{r}" for r in range(self.h)]
    def inverse_action(self,a): return a
    def step(self,a):
        k,i=a.split("_"); i=int(i)
        if k=="T":
            for cell in self.masks[i]:
                r,c=divmod(cell,self.w); self.board[r,c]^=1
        elif k=="S":
            self.board[i]=np.roll(self.board[i],1)
        else: raise ValueError(a)
        return self.get_state(), int(self.is_solved()), self.is_solved(), {}
    def scramble(self,length,seed=None,no_backtrack=True):
        rng=random.Random(seed); self.reset(seed); out=[]
        for _ in range(length):
            a=rng.choice(self.valid_actions()); self.step(a); out.append(a)
        return self.get_state(), out
    def encode_state(self,state=None):
        b=self.board if state is None else np.array(state,dtype=np.int8).reshape(self.h,self.w)
        pos=[]; ct=[]; cv=[]; tt=[]; tv=[]
        for r in range(self.h):
            for c in range(self.w):
                pos.append([norm(c,self.w),norm(r,self.h),0.0])
                ct.append(CONTENT_NUM); cv.append(int(b[r,c])); tt.append(CONTENT_NUM); tv.append(0)
        return {"positions":pos,"content_types":ct,"content_values":cv,"target_types":tt,"target_values":tv}
    def encode_actions(self,actions=None,state=None):
        if actions is None: actions=self.valid_actions()
        ats=[]; axes=[]; idx=[]; dirs=[]; aff=[]; mf=[]; mt=[]
        for a in actions:
            k,i=a.split("_"); i=int(i)
            if k=="T":
                ats.append(ACTION_TOGGLE); axes.append(AXIS_NONE); idx.append(i); dirs.append(DIRECTION_NONE); aff.append(self.masks[i]); mf.append([]); mt.append([])
            else:
                cells=[i*self.w+c for c in range(self.w)]
                ats.append(ACTION_ROTATE); axes.append(AXIS_X); idx.append(i); dirs.append(DIRECTION_POS); aff.append(cells); mf.append(cells); mt.append(cells[1:]+cells[:1])
        return {"actions":actions,"action_types":ats,"axes":axes,"indices":idx,"directions":dirs,"affected":aff,"map_from":mf,"map_to":mt}
def make_env(): return Env()
'''


GYMS = {"rowcol": ROWCOL_GYM, "mixed": MIXED_GYM}


TORUS_LIGHTS_GYM = r'''
import os, random, numpy as np
ENV_ID = os.environ.get("ENV_ID", "synthetic_torus_lights")
SCRAMBLE_LENGTHS_DEFAULT = [20, 30, 45, 60]
NUM_INSTANCES_DEFAULT = 1000
CONTENT_EMPTY=0; CONTENT_NUM=1; CONTENT_COLOR=2; CONTENT_MASKED=3
ACTION_SWAP=0; ACTION_ROTATE=1; ACTION_TOGGLE=2; ACTION_PERMUTE=3
AXIS_NONE=-1; AXIS_X=0; AXIS_Y=1; AXIS_Z=2
DIRECTION_NEG=-1; DIRECTION_NONE=0; DIRECTION_POS=1
def to_jsonable(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,(np.integer,)): return int(x)
    if isinstance(x,tuple): return [to_jsonable(v) for v in x]
    if isinstance(x,list): return [to_jsonable(v) for v in x]
    if isinstance(x,dict): return {k:to_jsonable(v) for k,v in x.items()}
    return x
def norm(i,n): return 0.0 if n<=1 else float(i)/float(n-1)
class Env:
    def __init__(self):
        self.h=6; self.w=6; self.goal=np.zeros((self.h,self.w),dtype=np.int8); self.board=self.goal.copy()
    def reset(self,seed=None): self.board=self.goal.copy(); return self.get_state()
    def get_state(self): return self.board.copy()
    def set_state(self,state): self.board=np.array(state,dtype=np.int8).reshape(self.h,self.w)
    def solved_state(self): return self.goal.copy()
    def is_solved(self): return np.array_equal(self.board,self.goal)
    def valid_actions(self): return [f"P_{r}_{c}" for r in range(self.h) for c in range(self.w)]
    def inverse_action(self,a): return a
    def step(self,a):
        _,rs,cs=a.split("_"); r=int(rs); c=int(cs)
        for rr,cc in [(r,c),((r-1)%self.h,c),((r+1)%self.h,c),(r,(c-1)%self.w),(r,(c+1)%self.w)]:
            self.board[rr,cc]^=1
        return self.get_state(), int(self.is_solved()), self.is_solved(), {}
    def scramble(self,length,seed=None,no_backtrack=True):
        rng=random.Random(seed); self.reset(seed); out=[]
        for _ in range(length):
            a=rng.choice(self.valid_actions()); self.step(a); out.append(a)
        return self.get_state(), out
    def encode_state(self,state=None):
        b=self.board if state is None else np.array(state,dtype=np.int8).reshape(self.h,self.w)
        pos=[]; ct=[]; cv=[]; tt=[]; tv=[]
        for r in range(self.h):
            for c in range(self.w):
                pos.append([norm(c,self.w),norm(r,self.h),0.0]); ct.append(CONTENT_NUM); cv.append(int(b[r,c])); tt.append(CONTENT_NUM); tv.append(0)
        return {"positions":pos,"content_types":ct,"content_values":cv,"target_types":tt,"target_values":tv}
    def encode_actions(self,actions=None,state=None):
        if actions is None: actions=self.valid_actions()
        ats=[]; axes=[]; idx=[]; dirs=[]; aff=[]; mf=[]; mt=[]
        for a in actions:
            _,rs,cs=a.split("_"); r=int(rs); c=int(cs); cells=[]
            for rr,cc in [(r,c),((r-1)%self.h,c),((r+1)%self.h,c),(r,(c-1)%self.w),(r,(c+1)%self.w)]:
                cells.append(rr*self.w+cc)
            ats.append(ACTION_TOGGLE); axes.append(AXIS_NONE); idx.append(r*self.w+c); dirs.append(DIRECTION_NONE); aff.append(cells); mf.append([]); mt.append([])
        return {"actions":actions,"action_types":ats,"axes":axes,"indices":idx,"directions":dirs,"affected":aff,"map_from":mf,"map_to":mt}
def make_env(): return Env()
'''


RINGS_GYM = r'''
import os, random, numpy as np
ENV_ID = os.environ.get("ENV_ID", "synthetic_rings")
SCRAMBLE_LENGTHS_DEFAULT = [30, 45, 60, 80]
NUM_INSTANCES_DEFAULT = 1000
CONTENT_EMPTY=0; CONTENT_NUM=1; CONTENT_COLOR=2; CONTENT_MASKED=3
ACTION_SWAP=0; ACTION_ROTATE=1; ACTION_TOGGLE=2; ACTION_PERMUTE=3
AXIS_NONE=-1; AXIS_X=0; AXIS_Y=1; AXIS_Z=2
DIRECTION_NEG=-1; DIRECTION_NONE=0; DIRECTION_POS=1
def to_jsonable(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,(np.integer,)): return int(x)
    if isinstance(x,tuple): return [to_jsonable(v) for v in x]
    if isinstance(x,list): return [to_jsonable(v) for v in x]
    if isinstance(x,dict): return {k:to_jsonable(v) for k,v in x.items()}
    return x
class Env:
    def __init__(self):
        self.n=24; self.goal=np.arange(1,self.n+1,dtype=np.int32); self.state=self.goal.copy()
        self.cycles=[[0,1,2,3,4,5,6,7],[8,9,10,11,12,13,14,15],[16,17,18,19,20,21,22,23],[0,8,16,17,9,1],[6,14,22,23,15,7],[3,11,19,20,12,4]]
    def reset(self,seed=None): self.state=self.goal.copy(); return self.get_state()
    def get_state(self): return self.state.copy()
    def set_state(self,state): self.state=np.array(state,dtype=np.int32).reshape(self.n)
    def solved_state(self): return self.goal.copy()
    def is_solved(self): return np.array_equal(self.state,self.goal)
    def valid_actions(self): return [f"C{i}+" for i in range(len(self.cycles))]+[f"C{i}-" for i in range(len(self.cycles))]
    def inverse_action(self,a): return a[:-1]+("-" if a[-1]=="+" else "+")
    def step(self,a):
        i=int(a[1:-1]); cyc=self.cycles[i]; vals=self.state[cyc].copy()
        vals=np.roll(vals,1 if a[-1]=="+" else -1); self.state[cyc]=vals
        return self.get_state(), int(self.is_solved()), self.is_solved(), {}
    def scramble(self,length,seed=None,no_backtrack=True):
        rng=random.Random(seed); self.reset(seed); out=[]; prev=None
        for _ in range(length):
            acts=self.valid_actions()
            if no_backtrack and prev is not None:
                inv=self.inverse_action(prev); acts=[a for a in acts if a!=inv] or self.valid_actions()
            a=rng.choice(acts); self.step(a); out.append(a); prev=a
        return self.get_state(), out
    def encode_state(self,state=None):
        s=self.state if state is None else np.array(state,dtype=np.int32).reshape(self.n)
        pos=[]; ct=[]; cv=[]; tt=[]; tv=[]
        for i in range(self.n):
            pos.append([float(i%8)/7.0,float(i//8)/2.0,0.0]); ct.append(CONTENT_NUM); cv.append(int(s[i])); tt.append(CONTENT_NUM); tv.append(int(self.goal[i]))
        return {"positions":pos,"content_types":ct,"content_values":cv,"target_types":tt,"target_values":tv}
    def encode_actions(self,actions=None,state=None):
        if actions is None: actions=self.valid_actions()
        ats=[]; axes=[]; idx=[]; dirs=[]; aff=[]; mf=[]; mt=[]
        for a in actions:
            i=int(a[1:-1]); cells=list(self.cycles[i])
            to=cells[1:]+cells[:1] if a[-1]=="+" else cells[-1:]+cells[:-1]
            ats.append(ACTION_ROTATE); axes.append(AXIS_Z); idx.append(i); dirs.append(DIRECTION_POS if a[-1]=="+" else DIRECTION_NEG); aff.append(cells); mf.append(cells); mt.append(to)
        return {"actions":actions,"action_types":ats,"axes":axes,"indices":idx,"directions":dirs,"affected":aff,"map_from":mf,"map_to":mt}
def make_env(): return Env()
'''

RANDOM_RULES_GYM = r'''
import os, random, numpy as np
ENV_ID = os.environ.get("ENV_ID", "synthetic_random_rules")
SCRAMBLE_LENGTHS_DEFAULT = [20, 35, 50, 70]
NUM_INSTANCES_DEFAULT = 1000
CONTENT_EMPTY=0; CONTENT_NUM=1; CONTENT_COLOR=2; CONTENT_MASKED=3
ACTION_SWAP=0; ACTION_ROTATE=1; ACTION_TOGGLE=2; ACTION_PERMUTE=3
AXIS_NONE=-1; AXIS_X=0; AXIS_Y=1; AXIS_Z=2
DIRECTION_NEG=-1; DIRECTION_NONE=0; DIRECTION_POS=1
def to_jsonable(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,(np.integer,)): return int(x)
    if isinstance(x,tuple): return [to_jsonable(v) for v in x]
    if isinstance(x,list): return [to_jsonable(v) for v in x]
    if isinstance(x,dict): return {k:to_jsonable(v) for k,v in x.items()}
    return x
class Env:
    def __init__(self):
        rng=random.Random(12345)
        self.n=32
        self.binary=rng.random()<0.45
        if self.binary:
            self.goal=np.zeros(self.n,dtype=np.int8)
        else:
            self.goal=np.arange(1,self.n+1,dtype=np.int16)
        self.state=self.goal.copy()
        self.ops=[]
        # Random reversible rules: cycles, swaps, and toggle masks.
        for i in range(18):
            if self.binary and rng.random()<0.55:
                cells=sorted(set(rng.sample(range(self.n),rng.randint(3,8))))
                self.ops.append(("T",cells,[]))
            else:
                k=rng.randint(2,8); cells=rng.sample(range(self.n),k)
                if rng.random()<0.6:
                    dst=cells[1:]+cells[:1]
                else:
                    dst=list(cells); rng.shuffle(dst)
                self.ops.append(("P",cells,dst)); self.ops.append(("P",dst,cells))
    def reset(self,seed=None): self.state=self.goal.copy(); return self.get_state()
    def get_state(self): return self.state.copy()
    def set_state(self,state): self.state=np.array(state,dtype=self.goal.dtype).reshape(self.n)
    def solved_state(self): return self.goal.copy()
    def is_solved(self): return np.array_equal(self.state,self.goal)
    def valid_actions(self): return [f"A{i}" for i in range(len(self.ops))]
    def inverse_action(self,a):
        i=int(a[1:]); kind,src,dst=self.ops[i]
        if kind=="T": return a
        for j,(k,s,d) in enumerate(self.ops):
            if k=="P" and s==dst and d==src: return f"A{j}"
        return a
    def step(self,a):
        kind,src,dst=self.ops[int(a[1:])]
        if kind=="T":
            self.state[src]^=1
        else:
            old=self.state.copy(); self.state[dst]=old[src]
        return self.get_state(), int(self.is_solved()), self.is_solved(), {}
    def scramble(self,length,seed=None,no_backtrack=True):
        rng=random.Random(seed); self.reset(seed); out=[]; prev=None
        for _ in range(length):
            acts=self.valid_actions()
            if no_backtrack and prev is not None:
                inv=self.inverse_action(prev); acts=[a for a in acts if a!=inv] or self.valid_actions()
            a=rng.choice(acts); self.step(a); out.append(a); prev=a
        return self.get_state(), out
    def encode_state(self,state=None):
        s=self.state if state is None else np.array(state,dtype=self.goal.dtype).reshape(self.n)
        pos=[]; ct=[]; cv=[]; tt=[]; tv=[]
        for i in range(self.n):
            pos.append([float(i%8)/7.0,float(i//8)/3.0,0.0])
            ct.append(CONTENT_NUM if self.binary else CONTENT_COLOR); cv.append(int(s[i]))
            tt.append(CONTENT_NUM if self.binary else CONTENT_COLOR); tv.append(int(self.goal[i]))
        return {"positions":pos,"content_types":ct,"content_values":cv,"target_types":tt,"target_values":tv}
    def encode_actions(self,actions=None,state=None):
        if actions is None: actions=self.valid_actions()
        ats=[]; axes=[]; idx=[]; dirs=[]; aff=[]; mf=[]; mt=[]
        for a in actions:
            i=int(a[1:]); kind,src,dst=self.ops[i]
            if kind=="T":
                ats.append(ACTION_TOGGLE); axes.append(AXIS_NONE); idx.append(i); dirs.append(DIRECTION_NONE); aff.append(src); mf.append([]); mt.append([])
            else:
                ats.append(ACTION_PERMUTE); axes.append(AXIS_NONE); idx.append(i); dirs.append(DIRECTION_NONE); aff.append(src); mf.append(src); mt.append(dst)
        return {"actions":actions,"action_types":ats,"axes":axes,"indices":idx,"directions":dirs,"affected":aff,"map_from":mf,"map_to":mt}
def make_env(): return Env()
'''


GYMS.update({"torus_lights": TORUS_LIGHTS_GYM, "rings": RINGS_GYM, "random_rules": RANDOM_RULES_GYM})


def run(cmd, cwd, env, timeout):
    t0 = time.time()
    p = subprocess.run(cmd, cwd=cwd, env=env, timeout=timeout, text=True, capture_output=True)
    return {"code": p.returncode, "sec": time.time() - t0, "stdout": p.stdout[-2000:], "stderr": p.stderr[-2000:]}


def copy_submit(name, dst):
    src = ROOT if name == "solution" else ROOT / f"{name}_submit"
    for fn in ["train.py", "solve.py", "Dockerfile"]:
        shutil.copy2(src / fn, dst / fn)


def bench_one(submit, gym_name, num_instances, train_time, solve_time, seed):
    with tempfile.TemporaryDirectory(prefix=f"syn_{submit}_{gym_name}_") as td:
        work = Path(td)
        copy_submit(submit, work)
        (work / "gym.py").write_text(GYMS[gym_name], encoding="utf-8")
        shutil.copy2(ROOT / "baseline" / "generate_states.py", work / "generate_states.py")
        shutil.copy2(ROOT / "baseline" / "check.py", work / "check.py")
        env = os.environ.copy()
        env["ENV_ID"] = f"synthetic_{gym_name}"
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
            "gym": gym_name,
            "score": score.get("score", 0.0),
            "solved_rate": len(solved) / max(1, len(details)),
            "valid_rate": sum(bool(d.get("valid")) for d in details) / max(1, len(details)),
            "avg_moves": sum(d.get("moves", 0) for d in solved) / max(1, len(solved)),
            "time_sec": sum(s["sec"] for s in steps),
            "steps": steps,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submits", default="solution")
    ap.add_argument("--gyms", default="rowcol,mixed")
    ap.add_argument("--num_instances", type=int, default=50)
    ap.add_argument("--train_time", type=int, default=60)
    ap.add_argument("--solve_time", type=int, default=80)
    ap.add_argument("--seed", type=int, default=239)
    ap.add_argument("--out", default="synthetic_report.json")
    args = ap.parse_args()
    reps = []
    for g in [x.strip() for x in args.gyms.split(",") if x.strip()]:
        for s in [x.strip() for x in args.submits.split(",") if x.strip()]:
            rep = bench_one(s, g, args.num_instances, args.train_time, args.solve_time, args.seed)
            reps.append(rep)
            print(json.dumps({k: v for k, v in rep.items() if k != "steps"}, indent=2))
    (ROOT / args.out).write_text(json.dumps(reps, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

