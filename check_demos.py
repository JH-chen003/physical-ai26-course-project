import glob, sys, numpy as np, pyarrow.parquet as pq
ds = sys.argv[1]
import pandas as pd
t = pd.concat([pq.read_table(f).to_pandas() for f in sorted(glob.glob(f"{ds}/data/*/*.parquet"))])
ok=0; n=0; xy=[]; z=[]; lens=[]
for ep, g in t.groupby("episode_index"):
    g = g.sort_values("frame_index")
    b = np.array(g["object_position.blue_cup"].iloc[-1]); p = np.array(g["object_position.pink_cup"].iloc[-1])
    d = b - p; n += 1; lens.append(len(g))
    xy.append(max(abs(d[0]), abs(d[1]))); z.append(d[2])
    ok += (abs(d[0]) <= 0.02 and abs(d[1]) <= 0.02 and 0.08 <= d[2] <= 0.10)
xy=np.array(xy); z=np.array(z)
print(f"episodes {n}  frames/ep median {int(np.median(lens))}")
print(f"final pose passes eval success term: {ok}/{n} ({ok/n:.0%})")
print(f"xy offset cm  median {100*np.median(xy):.1f}  p90 {100*np.percentile(xy,90):.1f}  max {100*xy.max():.1f}")
print(f"z offset cm   min {100*z.min():.1f}  median {100*np.median(z):.1f}  max {100*z.max():.1f}")
