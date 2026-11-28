"""Plot the checkpoint sweep using its verified summary CSV."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter


def chart(rows, kind, out):
    fig, axes = plt.subplots(2, 1, figsize=(9.8, 6.75), sharex=True, sharey=True)
    fig.subplots_adjust(left=.096, right=.795, top=.82, bottom=.115, hspace=.35)
    title = "PPO win rate on 5,000 unseen boards"
    if kind == "adjusted":
        title = "Luck-adjusted PPO win rate on 5,000 unseen boards"
    fig.text(.096,.965,title,va="top",fontsize=19.5,weight="bold",color="#192f3a")
    fig.text(.096,.90,"26 checkpoints  ·  10,000 games per policy and depth  ·  Shading shows pointwise 95% board-bootstrap intervals",
             va="top",fontsize=9.4,color="#435763")
    for depth,ax,color in zip((2,3),axes,("#006b67","#24569a")):
        panel = sorted((r for r in rows if int(r["opponent_depth"])==depth),key=lambda r:int(r["training_transitions"]))
        x = [int(r["training_transitions"])/1e6 for r in panel]
        y = [float(r[f"ppo_{kind}_pct"]) for r in panel]
        low = [float(r[f"ppo_{kind}_low95_pct"]) for r in panel]
        high = [float(r[f"ppo_{kind}_high95_pct"]) for r in panel]
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#e1e7eb",lw=.8)
        for arm,tag,style,col in (("9962","9962",(0,(6,3)),"#80572e"),("bc","BC",(0,(1.2,2.3)),"#566674")):
            yy = [float(r[f"{arm}_{kind}_pct"]) for r in panel]
            ax.plot(x,yy,color=col,ls=style,lw=1.6)
            ax.annotate(f"{tag}   {yy[-1]:.2f}%",(x[-1],yy[-1]),xytext=(10,0),textcoords="offset points",
                        color=col,va="center",fontsize=10,annotation_clip=False)
        ax.fill_between(x,low,high,color=color,alpha=.14,linewidth=0)
        ax.plot(x,y,color=color,marker="o",ms=4.3,markeredgecolor="white",markeredgewidth=.5,lw=1.9,clip_on=False)
        ax.annotate(f"PPO   {y[-1]:.2f}%",(x[-1],y[-1]),xytext=(10,0),textcoords="offset points",
                    va="center",color=color,weight="bold",fontsize=10,annotation_clip=False)
        ax.set_title(f"Depth {depth} AlphaBeta",loc="left",pad=7,fontsize=12.3,weight="bold",color="#253a45")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c7d3d8")
        ax.tick_params(axis="both",length=0,pad=6,color="#465969",labelcolor="#465969")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f"{v:g}%"))
    lo = min(float(r[f"{a}_{kind}_pct"]) for r in rows for a in ("bc","9962","ppo"))
    hi = max(float(r[f"ppo_{kind}_high95_pct"]) for r in rows)
    lower,upper = 5*int((lo-2)//5),5*int((hi+5)//5)
    axes[-1].set_ylim(lower,upper)
    axes[-1].set_yticks(range(((lower+9)//10)*10,upper+1,10))
    axes[-1].set_xlim(-.25,x[-1]+.2)
    axes[-1].set_xticks([0,20,40,60,80,x[-1]],["0","20","40","60","80",f"{x[-1]:.1f}"])
    axes[-1].set_xlabel("Cumulative PPO training transitions (millions)",labelpad=10,fontsize=11,color="#344856")
    fig.savefig(out/f"win-rate-{kind}.png",dpi=185,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir",type=Path)
    out=parser.parse_args().output_dir
    with (out/"win-rates.csv").open(newline="") as source:
        rows=list(csv.DictReader(source))
    for metric in ("raw","adjusted"):
        chart(rows,metric,out)
