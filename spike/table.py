import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT
R = json.loads((OUT/"results.json").read_text()); T = json.loads((OUT/"tunnels.json").read_text())
print("| variant | k / segs | feat s | mix+cut s | merge s | agree | soma / dend / spine recall | spines (dend) | hint spines recov. | D-13 warnings | tunnels in soma/dend | spine near / far / missed µm² | neck remnant µm² |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for n, r in R.items():
    t = r["time"]; info = r.get("info", {})
    feat = t.get("features", 0); mix = t.get("gaussianize", 0) + t.get("mixture", 0) + t.get("graph_cut", 0) + t.get("segment", 0)
    lam = f", λ={info['lambda']}" if info.get("lambda", 0.22) != 0.22 else ""
    print(f"| {n} | {info.get('k',3)} / {info.get('segments','')}{lam} | {feat:.1f} | {mix:.1f} | {t['merge_label']:.1f} | {r['agree']:.3f} | "
          f"{r['recall_soma']:.2f} / {r['recall_dendrite']:.2f} / {r['recall_spine']:.2f} | {r['spines']} ({r['dendrites']}) | {r['hint_spines_recovered']} | "
          f"{sum(r['mixed'].values())} | {T.get(n,{}).get('tunnels_nonspine','?')} | "
          f"{r['spine_area_outside_hint_near_um2']:.2f} / {r['spine_area_outside_hint_far_um2']:.2f} / {r['hint_spine_area_missed_um2']:.2f} | {r['neck_remnant_um2']:.2f} |")
