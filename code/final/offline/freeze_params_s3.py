"""OFFLINE (step 3). Freezes the forced-0 indicator calibrators of tree T_off (chain g1f0 = runs/measure/07ad c0_g1: calib_07ad variant a with
the is_click column forced to 0, i.e. calibrate.py's own PA fitter on expert35 + 28 user PA clicks) for the 10 members.
Used by the --t1088-pa-undo option (research50 R50b2 step A needs the G1 ens11 PA, step B the forced-0 R PA model).
Check: every member output equals runs/measure/07ad/c0_g1/g1/<member>.csv byte for byte.  python code/final/offline/freeze_params_s3.py"""
import os, sys, json, time, hashlib
print("BOOT", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "freeze_params_s3.py", flush=True)
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "runs", "audit31"))
import s31lib as L  # noqa: E402
from s31lib import G, CA  # noqa: E402
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
OUTP = os.path.join(ROOT, "code", "final", "params", "calib", "T_off", "g1f0")
MEMBERS = ["H0", "T1", "T2", "T3", "MB", "V1", "V2", "V3", "N1", "R"]
CA.LOG = open(os.path.join(ROOT, "runs", "rebuild", "s3", "freeze_s3_calib.log"), "w", newline="\n")
ru, keys = CA.setup()
L.restore_stored()
base = os.path.join(ROOT, "runs", "audit40", "trees", "T_off")
L.set_roots({g: os.path.join(base, g) for g in L.GROUPS}, L.STORED_CONSTS, os.path.join(base, "tex_test.csv"))
CA.VARIANT, CA.FORCE0, CA.STRICT = "a", True, False
rmap = {i: G.R_G1[l] for i, l in ru["layout"].items() if l in G.R_G1}
tmp = os.path.join(ROOT, "runs", "rebuild", "s3", "_freeze_tmp"); os.makedirs(tmp, exist_ok=True); os.makedirs(OUTP, exist_ok=True)
ok = 0
for name in MEMBERS:
    p, info, _ = CA.calibrate_member(name, rmap, tmp, keys)
    p2 = CA.ANS[name][1]
    o = {"targets": {t: {k: p2["targets"][t][k] for k in ("chosen", "model", "all_models")} for t in ("pa_deg", "fl_mm", "mt_mm")}}
    with open(os.path.join(OUTP, name + ".json"), "w", newline="\n", encoding="utf-8") as fh:
        json.dump(o, fh, indent=1, sort_keys=True, default=float); fh.write("\n")
    same = sha(p) == sha("runs/measure/07ad/c0_g1/g1/%s.csv" % name); ok += same
    print(name, "PA cand", info["chosen"], sha(p)[:8], "== 07ad c0_g1:", same, flush=True)
print("%d / %d members equal runs/measure/07ad/c0_g1" % (ok, len(MEMBERS)))
import shutil; shutil.rmtree(tmp)
