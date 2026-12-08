import sys, os, csv, json, collections, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, h5py
from pipeline.clipmodel import ClipEncoder, unit_vectors
from pipeline.cluster import unit_vector
SP=os.environ.get("YFCC_OUT", os.path.join("YFCC100M", "summary_images"))
SUMMARY=os.environ.get("YFCC_SUMMARY", "YFCC100M/summary-set (1)")
MAT={"New York":"NewYork","Istanbul":"Istanbul","Amsterdam":"Amsterdam","Venice":"Venice","Tokyo":"Tokyo"}
def human_picks(city):
    out=[]
    with h5py.File(os.path.join(SUMMARY,f"{MAT[city]}_humansummary.mat"),"r") as h:
        s=h["humansummary"]
        for i in range(s.shape[0]):
            cell=h[s[i,0]]
            out.append(["".join(chr(int(c)) for c in np.array(h[cell[j,0]][()]).ravel()) for j in range(cell.shape[0])])
    return out
def mapping(city):
    rec=json.load(open(os.path.join(SUMMARY,f"{city}.json"),encoding="utf-8"))
    rec=[r for r in rec if r.get("latitude") and r.get("longitude") and r.get("url")]
    rec.sort(key=lambda r: str(r.get("name") or r.get("url")))
    return {f"UP{i:04d}.jpg": str(r.get("name") or "") for i,r in enumerate(rec)}

rows=[r for r in csv.DictReader(open(os.path.join(SP,"manifest.csv"),encoding="utf-8")) if os.path.exists(r["file"])]
by=collections.defaultdict(list)
for r in rows: by[r["city"]].append(r)
enc=ClipEncoder()
import cv2
print(f"{'Sammlung':11s} {'Mensch':>7s} {'Zufall':>7s} | {'Zentral.':>8s} {'Schärfe':>8s} {'Score':>7s} {'MMR':>6s}")
print("-"*66)
agg=collections.defaultdict(list)
for city in ("New York","Istanbul","Amsterdam","Venice","Tokyo"):
    members=sorted(by[city], key=lambda r: r["file"])
    paths=[r["file"] for r in members]
    raw,used=enc.encode_images(paths,batch_size=64,progress=False,normalize=False)
    E=unit_vectors(raw); m=mapping(city); ann=human_picks(city)
    centroid=unit_vector(E.mean(axis=0)); centrality=E@centroid
    sharp=np.array([cv2.Laplacian(cv2.imread(p,cv2.IMREAD_GRAYSCALE),cv2.CV_64F).var() for p in used])
    def scale(v):
        lo,hi=v.min(),v.max()
        return np.full_like(v,0.5) if hi-lo<1e-9 else (v-lo)/(hi-lo)
    score=0.65*scale(centrality)+0.35*scale(np.log1p(np.clip(sharp,0,None)))
    def top(v,k=10): return [m.get(os.path.basename(used[i]),"") for i in np.argsort(-v)[:k]]
    # MMR über die ganze Sammlung, Budget 10
    sim=E@E.T; chosen=[]; rest=set(range(len(used)))
    while len(chosen)<10 and rest:
        best,bv=None,-1e9
        for i in rest:
            pen=max((sim[i][c] for c in chosen),default=0.0)
            v=score[i]-0.5*pen
            if v>bv: best,bv=i,v
        chosen.append(best); rest.discard(best)
    mmr=[m.get(os.path.basename(used[i]),"") for i in chosen]
    pairs=[len(set(a)&set(b)) for i,a in enumerate(ann) for b in ann[i+1:]]
    res={"Mensch":statistics.mean(pairs),"Zufall":10*10/len(m),
         "Zentral.":statistics.mean(len(set(top(centrality))&set(a)) for a in ann),
         "Schärfe":statistics.mean(len(set(top(sharp))&set(a)) for a in ann),
         "Score":statistics.mean(len(set(top(score))&set(a)) for a in ann),
         "MMR":statistics.mean(len(set(mmr)&set(a)) for a in ann)}
    for k,v in res.items(): agg[k].append(v)
    print(f"{city:11s} {res['Mensch']:7.2f} {res['Zufall']:7.2f} | {res['Zentral.']:8.2f} "
          f"{res['Schärfe']:8.2f} {res['Score']:7.2f} {res['MMR']:6.2f}")
print("-"*66)
print(f"{'Mittel':11s} {statistics.mean(agg['Mensch']):7.2f} {statistics.mean(agg['Zufall']):7.2f} | "
      f"{statistics.mean(agg['Zentral.']):8.2f} {statistics.mean(agg['Schärfe']):8.2f} "
      f"{statistics.mean(agg['Score']):7.2f} {statistics.mean(agg['MMR']):6.2f}")
