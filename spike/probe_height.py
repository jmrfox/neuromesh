import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from scipy.sparse.csgraph import dijkstra
from features import face_graph
import scipy.sparse as sp
mesh=Mesh(); hint,_=hint_labels(len(mesh.f)); h=np.load(OUT/"height1000.npy"); F=np.load(OUT/"features.npz")
a,b,e,cd=face_graph(mesh.v,mesh.f,mesh.twin); n=len(mesh.f)
G=sp.coo_matrix((np.r_[cd,cd],(np.r_[a,b],np.r_[b,a])),shape=(n,n)).tocsr()
fk=np.load(OUT/"kind_baseline.npy",allow_pickle=True)
d=dijkstra(G,directed=False,indices=np.flatnonzero(fk=="spine"),min_only=True)
for lo,hi in [(0,150),(150,300),(300,600),(600,1200),(1200,3000),(3000,1e9)]:
    s=(fk=="dendrite")&(d>=lo)&(d<hi)
    print(f"dendrite d[{lo},{hi}) area {mesh.area[s].sum()/1e6:6.2f} height q50/90/99 {np.quantile(h[s],[.5,.9,.99]).round(2)} prot500 q90 {np.quantile(F['protrusion_s500'][s],.9):.2f} ratio q10 {np.quantile(F['sdf_ratio_local_large'][s],.1):.2f}")
s=fk=="spine"; print("spine height q10/50/90", np.quantile(h[s],[.1,.5,.9]).round(2))
