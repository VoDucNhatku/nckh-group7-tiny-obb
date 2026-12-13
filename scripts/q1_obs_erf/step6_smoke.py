"""Smoke test CPU cho nckh-group7-tiny-obb, commit 3d8d98e.
Chạy từ gốc repo: python step6_smoke.py
Kiểm tra thêm cache val của C11x_explore_val_colab.ipynb:
python step6_smoke.py --cache /path/to/c11x-explore-val --bootstrap 2000
Cần numpy, pandas, scipy, shapely, opencv-python-headless. Chế độ cache cần thêm pyarrow.
Chỉ đọc kết quả val. Không train, không đọc ảnh test. Kết quả JSON in ra stdout.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import numpy as np
import pandas as pd

def require(ok, message):
    if not ok:
        raise ValueError(message)

def summary(d):
    t=pd.DataFrame(d["recall_iou_e2e_0.25"])
    require(len(t)==20 and not t.duplicated(["arm","bin"]).any(),"Unexpected table")
    out={}
    for size in ("vt","t","s","m"):
        u=t[t.bin==size].set_index("arm")
        a,b=(u.loc[k,["det_0.5","det_0.75"]].to_numpy(dtype=float) for k in ("A0","A2"))
        require(np.all((0<a)&(a<=1)&(0<b)&(b<=1)), "Recall out of range")
        diff=(b-a)*100
        out[size]={"A0_pct":(100*a).round(4).tolist(),"A2_pct":(100*b).round(4).tolist(),
                   "delta_pp":diff.round(4).tolist(),"gap_pp":round(diff[0]-diff[1],4),
                   "relative_change_pct":((b/a-1)*100).round(3).tolist()}
    return out

def synthetic(g,errors,did):
    # Compare the repo's local enumeration with a full, independent grid scan.
    rng=np.random.default_rng(2026)
    grids=[]
    for stride in (8,16,32):
        x=(np.arange(800//stride)+0.5)*stride
        grids.append(np.stack(np.meshgrid(x,x),axis=-1).reshape(-1,2))
    grid=np.vstack(grids)
    empty={"A0":0,"A2":0}
    for _ in range(200):
        cx,cy=rng.uniform(48,752,2)
        w,h=rng.uniform(2,7.99,2)
        theta=rng.uniform(-np.pi,np.pi)
        dx,dy=(grid-[cx,cy]).T
        c,s=np.cos(theta),np.sin(theta)
        for arm,k in (("A0",0),("A2",16)):
            ids=g.candidates_one((cx,cy,w,h,theta),g.ARMS[arm])
            got=g.anchor_xy(ids)
            want=grid[(abs(dx*c+dy*s)<=max(w,k)/2)&(abs(-dx*s+dy*c)<=max(h,k)/2)]
            require(np.array_equal(got,want),"Grid membership mismatch")
            empty[arm]+=int(len(ids)==0)
    require(empty["A0"]>0 and empty["A2"]==0,"Coverage control failed")
    def box(x):
        return np.array(g.corners(x,100.,6.,6.,0.)).reshape(-1)
    def hit(x):
        r=errors.fates_image([box(100.)],np.array([0]),{0:(np.array([.9]),np.array([box(x)]))},.25)
        return [int(r["det_0.5"][0]),int(r["det_0.75"][0])]
    require([hit(x) for x in (100.,101.,103.)]==[[1,1],[1,0],[0,0]],"IoU test failed")
    # Real paired bootstrap code on synthetic scenes, two matched seeds.
    scenarios={}
    for name,delta in (("good",.2),("null",0.),("reversed",-.2)):
        rows=[]
        for seed in (1,2):
            for scene in range(24):
                for arm in ("A0","A2"):
                    for i in range(10):
                        n=4+(int(delta*10) if arm=="A2" else 0)
                        rows.append((seed,scene,arm,int(i<n)))
        frame=pd.DataFrame(rows,columns=["seed","scene","arm","detected"])
        r=did.did_bootstrap(frame,"A2","A0",B=200,seed=2026)["scene"]
        require(all(abs(r[k]-delta)<1e-9 for k in ("delta","ci_lo","ci_hi")),"Paired bootstrap error")
        scenarios[name]=round(r["delta"],3)
    return {"grid_comparisons":400,"synthetic_boxes_without_candidate":empty,
            "six_pixel_box_offsets_0_1_3_px":"PASS","synthetic_recall_delta":scenarios}

def _check_non_test_path(p: Path, label: str = "path"):
    for cand in (p, Path(os.path.realpath(str(p)))):
        for pt in (x.lower() for x in cand.parts):
            require(not (pt == "test" or pt.startswith("test_") or pt.endswith("_test")), f"Forbidden test path ({label}): {p}")


def from_cache(folder,B,did,cr,expected,decision,manifest_path=None,val_images=None):
    _check_non_test_path(folder, "cache_folder")
    key=["stem","gt"]
    off=pd.read_csv(folder/"rq2_trainval"/"rq2_per_gt.csv.gz",dtype={"stem":str})
    require(not off.duplicated(key).any(),"Duplicate offline GT")
    require(not off["stem"].astype(str).str.lower().str.contains("test", regex=False).any(), "Test stem detected in rq2_per_gt!")

    # Verify independent val image directory & dataset_manifest BEFORE filtering trainval CSV down to val stems
    manifest_info = {"verified": False, "val_stems_sha256": None, "n_val_images": 0}
    val_img_stems = None
    if val_images is not None:
        _check_non_test_path(val_images, "val_images")
        require(val_images.is_dir(), f"Missing val_images dir: {val_images}")
        val_img_stems = sorted(p.stem for p in val_images.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        require(len(val_img_stems) > 0, f"Empty val_images dir: {val_images}")
        require(not any("test" in s.lower() for s in val_img_stems), "Test stem detected in val_images!")
        val_sha = hashlib.sha256("\n".join(val_img_stems).encode("utf-8")).hexdigest()
        manifest_info["val_stems_sha256"] = val_sha
        manifest_info["n_val_images"] = len(val_img_stems)

    if manifest_path is not None:
        _check_non_test_path(manifest_path, "manifest")
        require(manifest_path.is_file(), f"Missing dataset manifest: {manifest_path}")
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        require(man.get("test_touched") is False, f"Manifest reports test_touched != False: {man.get('test_touched')}")
        exp_sha = man.get("val_stems_sha256")
        require(bool(exp_sha), "Manifest missing required val_stems_sha256!")
        require("n_val" in man, "Manifest missing required n_val!")
        if val_img_stems is not None:
            require(exp_sha == manifest_info["val_stems_sha256"], f"Manifest val_stems_sha256 mismatch vs val_images: {manifest_info['val_stems_sha256']} != {exp_sha}")
            require(int(man["n_val"]) == len(val_img_stems), f"Manifest n_val mismatch: {len(val_img_stems)} != {man['n_val']}")
            manifest_info["verified"] = True
        else:
            manifest_info["val_stems_sha256"] = str(exp_sha)
        manifest_info["manifest_path"] = str(manifest_path)

    if val_img_stems is not None:
        off = off[off["stem"].isin(set(val_img_stems))].copy()
    off=off.set_index(key)
    result={"manifest": manifest_info}
    ref=None
    for score in ("0.25","0.05"):
        rows=[]
        for seed in (1,2,3):
            for arm in ("A0","A2"):
                src=folder/"fates"/f"e2e_score{score}_{arm}_s{seed}.parquet"
                f=pd.read_parquet(src,columns=key+["det_0.5","det_0.75"])
                f["stem"]=f.stem.astype(str)
                require(not f["stem"].str.lower().str.contains("test", regex=False).any(), "Test stem detected in parquet!")
                if val_img_stems is not None:
                    require(f["stem"].isin(set(val_img_stems)).all(), "Parquet stem outside verified val_images!")
                f=f.set_index(key).sort_index()
                require(f.index.is_unique and len(f)==decision["n_gt_val"],"Check unique val GT and count")
                if ref is None:
                    ref=f.index
                require(ref.equals(f.index) and ref.isin(off.index).all(),"Mismatch between paired GT keys")
                require(f.isin([0,1]).all().all(),"Bad detection flag")
                f=f.join(off[["scene","bin","A0_cand"]],validate="one_to_one")
                require(not f.isna().any().any(), "Missing val metadata")
                f=f[f.bin=="vt"].copy()
                f["starved"]=f.A0_cand==0
                require(f.starved.sum()==decision["C1_rescue"]["n_gt"],"Starved count mismatch")
                f["gap"]=f["det_0.5"].astype(int)-f["det_0.75"].astype(int)
                rows.append(f.assign(arm=arm,seed=seed))
        data=pd.concat(rows,ignore_index=True)
        if score=="0.25":
            for arm in ("A0","A2"):
                v=data[data.arm==arm][["det_0.5","det_0.75"]].mean().values
                require(np.allclose(v,np.array(expected["vt"][arm+"_pct"])/100,atol=.000051,rtol=0),
                        "Cache does not reproduce archived val means")
        report={"n_vt_per_run":len(rows[0]),"scenes_with_vt":data.scene.nunique()}
        for y in ("det_0.5","det_0.75","gap"):
            for label,kw in (("all",{}),("starved_minus_other",dict(group="starved",g0=False,g1=True))):
                est=did.did_bootstrap(data,"A2","A0",outcome=y,B=B,seed=2026,**kw)
                combined=cr.combine_scene_seed(est["scene"],est["seed"])
                report[y+"_"+label]={"delta_pp":100*est["scene"]["delta"],
                    "by_seed_pp":{str(k):100*v for k,v in est["seed"]["per_seed"].items()},
                    "scene_CI95_pp":[100*est["scene"][k] for k in ("ci_lo","ci_hi")],
                    "approx_scene_seed_CI95_pp":[100*combined[k] for k in ("lo","hi")]}
        result[score]=report
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,default=Path.cwd())
    ap.add_argument("--cache",type=Path)
    ap.add_argument("--manifest",type=Path,default=None)
    ap.add_argument("--val-images",type=Path,default=None)
    ap.add_argument("--bootstrap",type=int,default=2000)
    a=ap.parse_args()
    require(a.bootstrap>=100,"Use >= 100 bootstrap draws")
    sys.path[:0]=[str(a.repo/"scripts"/s) for s in ("rq2","c11x")]
    import geometry as g, rq2_errors as errors, rq2_did as did, c11x_results as cr
    d=json.loads((a.repo/"experiments/2026-11-06-c11x-explore-val/decision.json").read_text(encoding="utf8"))
    tab=summary(d)
    out={"scope":"CPU checks and archived exploratory val means only, no new inference",
         "order":["R50","R75"],"score":0.25,"archived_val":tab,
         "synthetic":synthetic(g,errors,did),"paired_val":"NOT_RUN: requires --cache"}
    if a.cache:
        man_p = a.manifest
        if man_p is None:
            cand = Path("/content/aitodr/dataset_manifest.json")
            if cand.exists():
                man_p = cand
        vi_p = a.val_images
        if vi_p is None:
            cand_v = Path("/content/aitodr/yolo_woX/images/val")
            if cand_v.exists():
                vi_p = cand_v
        out["paired_val"]=from_cache(a.cache,a.bootstrap,did,cr,tab,d,manifest_path=man_p,val_images=vi_p)
    print(json.dumps(out,indent=2,default=float,allow_nan=False))
if __name__=="__main__":
    main()
