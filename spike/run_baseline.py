import json, sys, time
import numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from common import *
from neuromesh.partition.segment import segment_from_sdf

t=time.perf_counter(); mesh=Mesh(); print("load", time.perf_counter()-t, mesh.v.min(0), mesh.v.max(0), "mean edge", np.linalg.norm(mesh.v[mesh.f[:,0]]-mesh.v[mesh.f[:,1]],axis=1).mean(), "area um2", mesh.area.sum()/1e6)
hint, hseg = hint_labels(len(mesh.f))
from collections import Counter; print(Counter(hint))
t=time.perf_counter(); seg=segment_from_sdf(mesh.v, mesh.f, mesh.sdf, twin=mesh.twin); ts=time.perf_counter()-t
print("segment", ts, seg.n_segments)
res=downstream(mesh, seg.segments)
ev=evaluate(mesh, hint, hseg, res); ev.update(t_segment=ts, t_merge=res['t_merge'])
print(json.dumps(ev, indent=1))
np.save(OUT/"baseline_face_kind.npy", res['face_kind'].astype(str)); np.save(OUT/"baseline_parts.npy", res['tree'].labels)
