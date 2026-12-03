"""Per-feature separability vs the hint (evaluation only): area-weighted ROC AUC, |AUC-0.5|*2 shown."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from features import face_graph
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from sklearn.metrics import roc_auc_score
mesh=Mesh(); hint,_=hint_labels(len(mesh.f)); F=dict(np.load(OUT/"features.npz"))
a,b,e,cd=face_graph(mesh.v,mesh.f,mesh.twin); n=len(mesh.f)
G=sp.coo_matrix((np.r_[cd,cd],(np.r_[a,b],np.r_[b,a])),shape=(n,n)).tocsr()
d=dijkstra(G,directed=False,indices=np.flatnonzero(hint=="spine"),min_only=True)
tasks={"spine_vs_dend":(hint=="spine",hint=="dendrite"),
       "soma_vs_dend":(hint=="soma",hint=="dendrite"),
       "base_zone_vs_far_dend":((hint=="dendrite")&(d<300),(hint=="dendrite")&(d>1500))}
print(f"{'feature':24s}"+"".join(f"{t:>24s}" for t in tasks))
rows=[]
for k,x in F.items():
    r=[]
    for t,(pos,neg) in tasks.items():
        s=pos|neg; au=roc_auc_score(pos[s],x[s],sample_weight=mesh.area[s]); r.append(abs(au-0.5)*2)
    rows.append((k,r)); print(f"{k:24s}"+"".join(f"{v:24.2f}" for v in r))
print("base zone area um2", mesh.area[tasks['base_zone_vs_far_dend'][0]].sum()/1e6)
