"""Figures 1-7 of the paper. Run parse_spoof_reports.py first.
Usage: python make_paper_figures.py ../results_paper ../figures"""
import json, sys, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, RegularPolygon, Rectangle
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#666666","axes.labelcolor":"#191919","xtick.color":"#666666","ytick.color":"#666666",
    "axes.titlesize":9,"axes.titleweight":"bold","legend.frameon":False,"savefig.dpi":300})
ORANGE,BLUE,YEL,AQUA,GRAY,INK,INK2="#f47230","#257de0","#f2a600","#00b894","#bdbdbd","#191919","#666666"
NAMES={1:"ConstPos",2:"ConstPosOffset",3:"RandomPos",4:"RandomPosOffset",5:"ConstSpeed",6:"ConstSpeedOffset",7:"RandomSpeed",
 8:"RandomSpeedOffset",9:"EventualStop",10:"Disruptive",11:"DataReplay",12:"DelayedMessages",13:"DoS",14:"DoSRandom",
 15:"DoSDisruptive",16:"GridSybil",17:"DataReplaySybil",18:"DoSRandomSybil",19:"DoSDisruptiveSybil"}
RD=sys.argv[1] if len(sys.argv)>1 else "../results_paper"; OUT=sys.argv[2] if len(sys.argv)>2 else "../figures"
os.makedirs(OUT,exist_ok=True)
D=json.load(open(os.path.join(RD,"parsed.json"))); F=D["final"]
FAM=[("tmodel","Transformer, standard training",ORANGE,""),("tmixnd_own","Transformer, mixed-scene training",BLUE,""),
     ("lsage","Bi-LSTM+SAGE, standard training",ORANGE,"////"),("lsage_own","Bi-LSTM+SAGE, mixed-scene training",BLUE,"////")]
def save(fig,name):
    fig.savefig(os.path.join(OUT,name+".pdf"),bbox_inches="tight"); fig.savefig(os.path.join(OUT,name+".png"),bbox_inches="tight"); plt.close(fig)

# ---------- Fig 1: concept ----------
def scene(ax,title,colors,target_col,target_label,colluder=None,verdict=None,vcol=INK):
    ax.set_xlim(-1.25,1.25); ax.set_ylim(-1.55,1.15); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Circle((0,0),1.0,fill=False,ls=(0,(3,3)),ec=GRAY,lw=1))
    ax.add_patch(Rectangle((-0.09,-0.09),0.18,0.18,color=INK)); ax.text(0,-0.22,"receiver",ha="center",va="top",fontsize=7,color=INK2)
    rng=np.random.default_rng(3); pts=[(0.62,0.55),(-0.7,0.35),(-0.35,-0.72),(0.75,-0.35),(0.1,0.82),(-0.82,-0.25),(0.4,-0.78),(-0.45,0.72),(0.88,0.12)]
    for (x,y),c in zip(pts,colors):
        if c is None: ax.add_patch(Circle((x,y),0.055,color=GRAY))
        else: ax.add_patch(RegularPolygon((x,y),3,radius=0.09,color=c))
    if colluder is not None:
        x,y=pts[colluder]; ax.add_patch(Circle((x,y),0.16,fill=False,ec=INK,lw=1)); ax.text(x,y-0.22,"colluder",ha="center",va="top",fontsize=6.8,color=INK)
    ax.add_patch(RegularPolygon((0.3,0.42),3,radius=0.11,color=target_col,ec=INK,lw=1.2)); ax.text(0.3,0.56,target_label,ha="center",va="bottom",fontsize=6.8,color=INK)
    ax.set_title(title,fontsize=8,loc="center")
    if verdict: ax.text(0,-1.15,verdict,ha="center",va="top",fontsize=7,color=vcol,style="italic")
fig,axs=plt.subplots(1,3,figsize=(7.4,3.1))
scene(axs[0],"(a) Training scene:\none attack type per scene",[None,ORANGE,None,ORANGE,None,None,ORANGE,None,None],ORANGE,"target",
      verdict="the model learns:\nDoS neighbors \u2192 \"DoS scene\"")
scene(axs[1],"(b) Test, real scene",[None,AQUA,None,AQUA,None,None,None,None,None],AQUA,"target (ConstPosOffset)",
      verdict="target detected\n(98% recall)",vcol=INK)
scene(axs[2],"(c) Test, scene spoofing:\none colluder changes its attack",[None,ORANGE,None,AQUA,None,None,None,None,None],AQUA,"target (ConstPosOffset)",colluder=1,
      verdict="colluder runs DoSRandom\n\u2192 target missed (recall 7%)",vcol=INK)
h=[plt.Line2D([],[],marker="s",ls="",color=INK,ms=5,label="receiver"),plt.Line2D([],[],marker="o",ls="",color=GRAY,ms=5,label="genuine sender"),
   plt.Line2D([],[],marker="^",ls="",color=ORANGE,ms=6,label="attacker running a DoS attack"),
   plt.Line2D([],[],marker="^",ls="",color=AQUA,ms=6,label="attacker running a position attack")]
fig.legend(handles=h,loc="lower center",ncol=4,bbox_to_anchor=(0.5,-0.04),fontsize=7)
save(fig,"Fig1_concept")

# ---------- Fig 2: mixed-scene training ----------
fig,ax=plt.subplots(figsize=(7.6,3.3)); ax.axis("off"); ax.set_xlim(0,11.2); ax.set_ylim(0,4.6)
def box(x,y,w,h,txt,fc="#f3f6fb",ec=INK2,fs=7.2,bold=False,ha="center"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.08",fc=fc,ec=ec,lw=0.9))
    if txt: ax.text(x+w/2 if ha=="center" else x+0.12,y+h/2,txt,ha=ha,va="center",fontsize=fs,color=INK,weight="bold" if bold else "normal",linespacing=1.3)
def arrow(x1,y1,x2,y2): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=9,lw=0.9,color=INK2))
folders=[("ConstPos folder",ORANGE),("DoSRandom folder",YEL),("GridSybil folder",AQUA)]
for i,(t,c) in enumerate(folders):
    y=3.7-i*0.62; box(0.1,y,3.0,0.48,"",fc="white")
    ax.text(0.22,y+0.24,t,va="center",fontsize=7,color=INK)
    for j in range(4):
        xx=2.3+j*0.21
        if j==1: ax.add_patch(RegularPolygon((xx,y+0.24),3,radius=0.085,color=c))
        else: ax.add_patch(Circle((xx,y+0.24),0.05,color=GRAY))
ax.text(1.55,1.95,"The same traffic is replayed in\nevery folder; only the attack type\nof the attacker vehicles differs.",ha="center",va="top",fontsize=7,color=INK2,linespacing=1.3)
box(3.45,2.75,3.05,1.4,"For each neighbor token of a\ntraining message, find the same\nreception (same receiver, same\nsender, |\u0394t| \u2264 0.5 s) in all folders",fs=7)
arrow(3.12,3.45,3.4,3.45)
box(6.95,3.45,4.15,0.72,"Sender is the target's own vehicle:\nkeep (its other pseudonyms are its evidence)",fc="#fff3e8",fs=6.7)
box(6.95,2.55,4.15,0.72,"Any other sender, with probability q = 0.5:\nreplace by a randomly drawn folder's version",fc="#eaf2fc",fs=6.7)
arrow(6.52,3.6,6.9,3.8); arrow(6.52,3.2,6.9,2.9)
box(3.45,0.35,7.65,1.55,"",fc="white")
ax.text(3.6,1.6,"Result: training scenes in which several attack types co-occur",fontsize=7.5,color=INK,weight="bold",va="center")
ax.text(3.6,1.12,"\u2022 no labels, no new simulation, no change to the model or its inference cost",fontsize=7,color=INK,va="center")
ax.text(3.6,0.7,"\u2022 active only during gradient updates; validation and test use the real scenes",fontsize=7,color=INK,va="center")
arrow(9.0,2.5,9.0,1.95)
save(fig,"Fig2_mixed_scene")

# ---------- Fig 3: detectors ----------
fig,ax=plt.subplots(figsize=(7.4,2.8)); ax.axis("off"); ax.set_xlim(0,10); ax.set_ylim(-0.2,3.6)
box(0.1,2.2,2.1,1.1,"Link history\n16 previous messages\nof the same pseudonym",fs=7)
box(0.1,0.3,2.1,1.1,"Neighborhood\n32 latest messages from\nother pseudonyms (1 s)",fs=7)
box(2.7,2.2,2.6,1.1,"Link encoder\nTransformer (2 layers)\nor Bi-LSTM",fs=7,fc="#eef6ee")
box(2.7,0.3,2.6,1.1,"Neighbor encoder\nMLP per token",fs=7,fc="#eef6ee")
box(5.8,1.25,2.2,1.1,"Context\ncross-attention\nor SAGE (mean + max)",fs=7,fc="#eef6ee")
box(8.4,1.25,1.5,1.1,"Classifier\n20 classes",fs=7)
arrow(2.2,2.75,2.65,2.75); arrow(2.2,0.85,2.65,0.85); arrow(5.3,2.75,5.75,2.1); arrow(5.3,0.85,5.75,1.5); arrow(8.0,1.8,8.35,1.8)
ax.text(5.0,3.48,"Causal and receiver-local: only messages received before the target are used",ha="center",fontsize=7.5,color=INK2)
ax.text(1.15,0.05,"\u2191 scene spoofing (attack) and\nmixed-scene training (defense) act on this input",ha="left",va="top",fontsize=6.8,color=INK,linespacing=1.2)
save(fig,"Fig3_detectors")

# ---------- Fig 4: per spoof type ----------
types=[t for t in range(1,20) if F["tmodel_s0"]["cond"][f"spoof_{t}"]["cover"]>=80]
fig,axs=plt.subplots(2,1,figsize=(7.2,4.6),sharex=True)
for ax,(fa,fb,arch) in zip(axs,[("tmodel","tmixnd_own","Transformer detector"),("lsage","lsage_own","Bi-LSTM + SAGE detector")]):
    x=np.arange(len(types)); w=0.38
    for k,(fam,col,lab) in enumerate([(fa,ORANGE,"standard training"),(fb,BLUE,"mixed-scene training")]):
        vals=np.array([[F[f"{fam}_s{s}"]["cond"][f"spoof_{t}"]["f1"] for t in types] for s in range(3)])
        ax.bar(x+(k-0.5)*w,vals.mean(0),w*0.92,yerr=vals.std(0,ddof=1),color=col,label=lab,error_kw=dict(lw=0.7,capsize=1.5,ecolor=INK2))
        real=np.mean([F[f"{fam}_s{s}"]["cond"]["real"]["f1"] for s in range(3)])
    ax.axhline(np.mean([F[f"{fa}_s{s}"]["cond"]["real"]["f1"] for s in range(3)]),color=INK2,lw=0.8,ls="--")
    ax.text(len(types)-0.4,96.2,"real scene",fontsize=7,color=INK2,ha="right")
    ax.set_ylim(0,100); ax.set_ylabel("macro-F1 (%)"); ax.set_title(arch,loc="left"); ax.grid(axis="y",color="#e6e6e6",lw=0.6); ax.set_axisbelow(True)
axs[0].legend(loc="lower right",ncol=2,fontsize=7.5,bbox_to_anchor=(1.0,1.02))
axs[1].set_xticks(np.arange(len(types))); axs[1].set_xticklabels([NAMES[t] for t in types],rotation=55,ha="right",fontsize=7)
axs[1].set_xlabel("Attack type run by the colluding vehicles")
save(fig,"Fig4_spoof_types")

# ---------- Fig 5: colluders ----------
five=[1,3,7,14,15]
def m5(R,label): return np.mean([R[label]["cond"][f"spoof_{t}"]["f1"] for t in five])
fig,ax=plt.subplots(figsize=(3.6,2.7))
xs=["0","1","2","4","all"]
for fam,lab,col,ls,mk in [("tmodel","Transformer, standard",ORANGE,"-","o"),("lsage","Bi-LSTM+SAGE, standard",ORANGE,"--","s"),
                          ("tmixnd_own","Transformer, mixed-scene",BLUE,"-","o"),("lsage_own","Bi-LSTM+SAGE, mixed-scene",BLUE,"--","s")]:
    y=[D["k1"][fam]["cond"]["real"]["f1"]]+[m5(D[k],fam) for k in ("k1","k2","k4")]+[m5(F,fam+"_s0")]
    ax.plot(xs,y,ls=ls,marker=mk,color=col,lw=1.6,ms=5,label=lab,markeredgecolor="white",markeredgewidth=0.8)
ax.set_ylim(40,100); ax.set_xlabel("Number of colluding vehicles"); ax.set_ylabel("macro-F1 (%)")
ax.grid(axis="y",color="#e6e6e6",lw=0.6); ax.legend(fontsize=6.5,loc="lower left")
save(fig,"Fig5_colluders")

# ---------- Fig 6: worst-case recall heatmap ----------
classes=list(NAMES.values())
cols=[("tmodel","Transformer\nstandard"),("tmixnd_own","Transformer\nmixed-scene"),("lsage","Bi-LSTM+SAGE\nstandard"),("lsage_own","Bi-LSTM+SAGE\nmixed-scene")]
Mx=np.array([[np.mean([F[f"{fam}_s{s}"]["worst"][c]["worst"] for s in range(3)]) for fam,_ in cols] for c in classes])
fig,ax=plt.subplots(figsize=(4.4,5.0))
from matplotlib.colors import LinearSegmentedColormap
cmap=LinearSegmentedColormap.from_list("b",["#ffffff","#cfe2f8","#7fb2ec","#257de0","#0f4f9a"])
im=ax.imshow(Mx,cmap=cmap,vmin=0,vmax=100,aspect="auto")
for i in range(Mx.shape[0]):
    for j in range(Mx.shape[1]):
        ax.text(j,i,f"{Mx[i,j]:.0f}",ha="center",va="center",fontsize=6.5,color="white" if Mx[i,j]>70 else INK)
ax.set_xticks(range(4)); ax.set_xticklabels([c[1] for c in cols],fontsize=7); ax.xaxis.tick_top()
ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes,fontsize=7); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
cb=fig.colorbar(im,ax=ax,fraction=0.04,pad=0.02); cb.set_label("worst-case recall of the target class (%)",fontsize=7); cb.ax.tick_params(labelsize=7)
save(fig,"Fig6_worst_case")

# ---------- Fig 7: MixAll ----------
items=[("XGBoost\n(no context)",78.41,GRAY,""),("Bi-LSTM\n(no context)",80.61,GRAY,""),
       ("Transformer\nstandard",60.31,ORANGE,""),("Transformer\nmixed-\nscene",83.72,BLUE,""),
       ("Bi-LSTM\n+SAGE\nstandard",63.28,ORANGE,"////"),("Bi-LSTM\n+SAGE\nmixed-scene",83.45,BLUE,"////")]
fig,ax=plt.subplots(figsize=(5.0,2.8))
for i,(l,v,c,h) in enumerate(items):
    ax.bar(i,v,0.7,color=c,hatch=h,edgecolor="white",lw=0)
    ax.text(i,v+1.2,f"{v:.1f}",ha="center",fontsize=7,color=INK)
ax.set_xticks(range(len(items))); ax.set_xticklabels([i[0] for i in items],fontsize=6.5)
ax.set_ylim(0,95); ax.set_ylabel("MixAll macro-F1 (%)"); ax.grid(axis="y",color="#e6e6e6",lw=0.6); ax.set_axisbelow(True)
save(fig,"Fig7_mixall")
print("ok")
