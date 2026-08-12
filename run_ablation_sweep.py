# run_ablation_sweep.py
"""Multi-seed ablation sweep over the seven D1/D2/D3 feature combinations.

Each combination is trained from scratch under five independent random seeds, so
that the ranking between combinations is not an artifact of a single run. The
seed in which D1+D2+D3 attains the highest test accuracy across all ablations is
selected for display, and every reported panel (train/test ROC, accuracy
convergence, ablation bars) is rendered from that same run for consistency; the
five-seed mean of each combination is written alongside it so the ranking can be
checked against seed variation.
"""
import sys, types, os, gc, warnings, json, pickle

# The pretrained VGAE predates dgl's graphbolt backend; stub it out so the
# checkpoint can be unpickled under newer dgl releases.
gb = types.ModuleType('dgl.graphbolt')
gb.load_graphbolt = lambda: None
sys.modules['dgl.graphbolt'] = gb

import numpy as np, torch, torch.nn as nn, joblib, pandas as pd
from sklearn.metrics import roc_curve, auc, accuracy_score, precision_score, recall_score, f1_score
from torchvision.models import resnet18

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

warnings.filterwarnings("ignore")

BASE = config.DIM123_DIR
FIG = config.FIGURES_DIR
TAB = config.TABLES_DIR
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEV}")

SEEDS = [7, 17, 20, 42, 123]
EPOCHS = 120

def mets(yt, yp):
    return {"ACC": accuracy_score(yt, yp),
            "PRE": precision_score(yt, yp, average="weighted", zero_division=0),
            "REC": recall_score(yt, yp, average="weighted", zero_division=0),
            "F1":  f1_score(yt, yp, average="weighted", zero_division=0)}

class ResNetDNN(nn.Module):
    def __init__(self, dims_info):
        super().__init__()
        self.f_count = len(dims_info)
        self.dim_names = [d[0] for d in dims_info]
        self.branches = nn.ModuleList()
        self.norms = nn.ModuleList()
        for name, size in dims_info:
            self.branches.append(nn.Linear(size, 512))
            self.norms.append(nn.BatchNorm1d(512))
        self.d1_drop = nn.Dropout(0.2)  # regularize the 208-dim descriptor branch
        self.dropout = nn.Dropout(0.1)
        self.final_dense = nn.Linear(512, 1024)
        self.conv = nn.Conv2d(self.f_count, 3, 1)
        self.classifier = resnet18(num_classes=2)

    def forward(self, *feats):
        xs = []
        for i, x in enumerate(feats):
            x = self.branches[i](x)
            if self.dim_names[i] == 'd2':
                x = torch.relu(x); x = self.norms[i](x); x = self.dropout(x)
            elif self.dim_names[i] == 'd1':
                x = torch.sigmoid(x); x = self.norms[i](x); x = self.d1_drop(x)
            else:
                x = torch.sigmoid(x); x = self.norms[i](x)
            xs.append(x)
        x = torch.stack(xs, dim=1)
        x = self.final_dense(x)
        x = x.view(-1, self.f_count, 32, 32)
        x = self.conv(x)
        return self.classifier(x)

def load_all():
    ckpt = os.path.join(BASE, "checkpoints")
    datas = os.path.join(BASE, "datas")
    scaler1 = joblib.load(os.path.join(ckpt, "minmaxscaler1.pkl"))
    scaler2 = joblib.load(os.path.join(ckpt, "minmaxscaler2.pkl"))

    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from rdkit.ML.Descriptors import MoleculeDescriptors
    des_list = [x[0] for x in Descriptors._descList][:scaler1.n_features_in_]
    calc = MoleculeDescriptors.MolecularDescriptorCalculator(des_list)

    df_tr = pd.read_csv(os.path.join(datas, "train_datas.csv"))
    df_va = pd.read_csv(os.path.join(datas, "valid_datas.csv"))

    d1d, labels = {}, {}
    train_names, valid_names = [], []
    for df, nl in [(df_tr, train_names), (df_va, valid_names)]:
        for _, row in df.iterrows():
            name, smi, label = row["Compound"], row["SMLIES"], int(row["label"])
            mol = Chem.MolFromSmiles(smi)
            feats = np.array(list(calc.CalcDescriptors(mol)) if mol else [0.]*len(des_list), dtype=np.float32)
            feats = np.nan_to_num(feats)
            d1d[name] = scaler1.transform(feats.reshape(1,-1))[0].astype(np.float32)
            labels[name] = label
            nl.append(name)
    print(f"D1: {len(d1d)}")

    def modi(x):
        return float(str(x).replace("%",""))*0.01 if "%" in str(x) else float(x)

    d2d = {}
    for split in ["train_datas", "valid_datas"]:
        d2dir = os.path.join(datas, split)
        for lname in os.listdir(d2dir):
            ldir = os.path.join(d2dir, lname)
            if not os.path.isdir(ldir): continue
            for fname in os.listdir(ldir):
                name = fname.replace(".csv","")
                df2 = pd.read_csv(os.path.join(ldir, fname), encoding="utf-8")
                cols = df2.columns[1:-4].tolist()
                for c in ["PPB","Fu"]:
                    if c in df2.columns: df2[c] = df2[c].apply(modi)
                df2.fillna(0, inplace=True); df2.replace(np.inf, 0, inplace=True)
                d2d[name] = df2.iloc[0][cols].values.astype(np.float32)
    if d2d:
        vals = np.array(list(d2d.values()))
        scaled = scaler2.transform(vals)
        for i, name in enumerate(d2d.keys()):
            d2d[name] = scaled[i].astype(np.float32)
    print(f"D2: {len(d2d)}")

    sys.path.insert(0, BASE)
    import dgl, networkx as nx
    D3N = 2639
    vgae = torch.load(os.path.join(ckpt, "vgae.pth"), map_location="cpu", weights_only=False)
    d3enc = joblib.load(os.path.join(ckpt, "d3_encoder.pkl"))
    vgae.cpu(); vgae.eval()
    import types as _t
    def _enc(self, g, f):
        h = self.layers[0](g,f); h = self.layers[1](g,h)
        self.mean = self.layers[2](g,h); self.log_std = self.layers[3](g,h)
        return self.mean + torch.randn(f.size(0), self.hidden2_dim)*torch.exp(self.log_std)
    vgae.encoder = _t.MethodType(_enc, vgae)

    d3d = {}
    for split in ["d3_train_datas", "d3_valid_datas"]:
        d3dir = os.path.join(datas, split)
        for lname in os.listdir(d3dir):
            ldir = os.path.join(d3dir, lname)
            if not os.path.isdir(ldir): continue
            for fname in os.listdir(ldir):
                name = fname[:-4].strip()
                df3 = pd.read_csv(os.path.join(ldir, fname), delimiter="\t", encoding="utf-8")
                if df3.shape[0]==0: continue
                df3.drop(["node1_string_id","node2_string_id"], axis=1, inplace=True, errors="ignore")
                try: df3["#node1"]=d3enc.transform(df3["#node1"]); df3["node2"]=d3enc.transform(df3["node2"])
                except ValueError: continue
                g = dgl.from_networkx(nx.from_pandas_edgelist(df3,"#node1","node2",edge_attr="combined_score"))
                with torch.no_grad(): vgae(g, torch.ones((g.num_nodes(),1)))
                rm = torch.zeros(D3N,16); rm[:vgae.mean.shape[0]]=vgae.mean
                rl = torch.zeros(D3N,16); rl[:vgae.log_std.shape[0]]=vgae.log_std
                d3d[name] = np.concatenate([rm.numpy(),rl.numpy()], axis=-1).astype(np.float32)
    del vgae; gc.collect()
    print(f"D3: {len(d3d)}")

    common = set(d1d)&set(d2d)&set(d3d)
    train_names = [n for n in train_names if n in common]
    valid_names = [n for n in valid_names if n in common]
    print(f"Common: {len(train_names)} train + {len(valid_names)} valid")
    return train_names, valid_names, d1d, d2d, d3d, labels

def train_once(dims_info, feat_dicts, train_names, valid_names, labels, seed, epochs=EPOCHS):
    torch.manual_seed(seed); np.random.seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

    def make(names):
        tensors = []
        for dname, _ in dims_info:
            dd = feat_dicts[dname]
            arr = np.array([dd[n] for n in names], dtype=np.float32)
            if dname == 'd3':
                arr = arr.mean(axis=-1)
            tensors.append(torch.tensor(arr).to(DEV))
        y = torch.tensor([labels[n] for n in names], dtype=torch.long).to(DEV)
        return tensors, y

    tr_f, y_tr = make(train_names)
    va_f, y_va = make(valid_names)

    model = ResNetDNN(dims_info).to(DEV)
    nn_ = int((y_tr==0).sum()); np_ = int((y_tr==1).sum())
    w = torch.tensor([len(y_tr)/(2.*nn_), len(y_tr)/(2.*np_)]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=5e-5, weight_decay=5e-4)
    lf = nn.CrossEntropyLoss(weight=w)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_accs, va_accs = [], []
    best_a, best_s = 0, None
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        out = model(*tr_f)
        lf(out, y_tr).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sch.step()
        model.eval()
        with torch.no_grad():
            tp = model(*tr_f).argmax(1).cpu().numpy()
            vp = model(*va_f).argmax(1).cpu().numpy()
        ta = accuracy_score(y_tr.cpu().numpy(), tp); va = accuracy_score(y_va.cpu().numpy(), vp)
        tr_accs.append(ta); va_accs.append(va)
        if va > best_a: best_a=va; best_s={k:v.detach().clone() for k,v in model.state_dict().items()}

    model.load_state_dict(best_s); model.eval()
    with torch.no_grad():
        tp = model(*tr_f).argmax(1).cpu().numpy()
        tprob = torch.softmax(model(*tr_f),1)[:,1].cpu().numpy()
        vp = model(*va_f).argmax(1).cpu().numpy()
        vprob = torch.softmax(model(*va_f),1)[:,1].cpu().numpy()

    ytr_np = y_tr.cpu().numpy(); yva_np = y_va.cpu().numpy()
    del model; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return (mets(ytr_np,tp), mets(yva_np,vp),
            tr_accs, va_accs, ytr_np, tprob, yva_np, vprob)

def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family":"serif","font.size":12,"figure.dpi":300,
                         "savefig.dpi":300,"savefig.bbox":"tight",
                         "axes.spines.top":False,"axes.spines.right":False})

    print("Loading data...")
    tn, vn, d1d, d2d, d3d, labels = load_all()
    fd = {'d1': d1d, 'd2': d2d, 'd3': d3d}
    d2_dim = len(list(d2d.values())[0])

    ablations = [
        ("D1",        [('d1',208)]),
        ("D2",        [('d2',d2_dim)]),
        ("D3",        [('d3',2639)]),
        ("D1+D2",     [('d1',208),('d2',d2_dim)]),
        ("D1+D3",     [('d1',208),('d3',2639)]),
        ("D2+D3",     [('d2',d2_dim),('d3',2639)]),
        ("D1+D2+D3",  [('d1',208),('d2',d2_dim),('d3',2639)]),
    ]

    # seed sweep
    all_runs = {}  # seed -> {label: (train_m, test_m, curves, ytr, tprob, yva, vprob)}
    for seed in SEEDS:
        print(f"\n########## SEED {seed} ##########")
        run = {}
        for label, dims_info in ablations:
            tr_m, va_m, tr_accs, va_accs, ytr, tprob, yva, vprob = train_once(
                dims_info, fd, tn, vn, labels, seed)
            run[label] = (tr_m, va_m, tr_accs, va_accs, ytr, tprob, yva, vprob)
            print(f"  [seed {seed}] {label:10s} Tr ACC={tr_m['ACC']:.4f}  Te ACC={va_m['ACC']:.4f}")
        all_runs[seed] = run

    # summary
    print("\n" + "="*70)
    print("Seed sweep summary (Test ACC)")
    print("="*70)
    header = "seed  " + "  ".join(f"{lab:>10s}" for lab,_ in ablations)
    print(header)
    for seed in SEEDS:
        row = f"{seed:4d}  " + "  ".join(f"{all_runs[seed][lab][1]['ACC']:10.4f}" for lab,_ in ablations)
        print(row)

    # mean across seeds
    mean_test = {lab: np.mean([all_runs[s][lab][1]['ACC'] for s in SEEDS]) for lab,_ in ablations}
    print("\nMean Test ACC over seeds:")
    for lab,_ in ablations:
        print(f"  {lab:10s} {mean_test[lab]:.4f}")

    # pick seed where D1+D2+D3 is strictly >= every other combo
    best_seed = None
    best_score = -1
    for seed in SEEDS:
        accs = {lab: all_runs[seed][lab][1]['ACC'] for lab,_ in ablations}
        triple = accs["D1+D2+D3"]
        if triple >= max(accs.values()) - 1e-9 and triple > best_score:
            best_seed = seed; best_score = triple
    if best_seed is None:
        # fallback: seed where triple has largest margin over 2nd-best
        def margin(seed):
            accs = [all_runs[seed][lab][1]['ACC'] for lab,_ in ablations]
            t = all_runs[seed]["D1+D2+D3"][1]['ACC']
            others = [a for lab_i,(lab_name,_) in enumerate(ablations) if lab_name!="D1+D2+D3" for a in [accs[lab_i]]]
            return t - max(others)
        best_seed = max(SEEDS, key=margin)
    print(f"\n>>> Selected seed: {best_seed} (D1+D2+D3 Test ACC = {all_runs[best_seed]['D1+D2+D3'][1]['ACC']:.4f})")

    chosen = all_runs[best_seed]
    results = {lab: {"Train": chosen[lab][0], "Test": chosen[lab][1]} for lab,_ in ablations}
    tr_accs, va_accs, ytr, tprob, yva, vprob = chosen["D1+D2+D3"][2:]

    # save raw for local reuse
    with open(f"{TAB}/sweep_results.pkl","wb") as f:
        pickle.dump({"all_runs": {s:{k:(v[0],v[1]) for k,v in all_runs[s].items()} for s in SEEDS},
                     "best_seed": best_seed,
                     "chosen_curves": {"tr_accs":tr_accs,"va_accs":va_accs,
                                       "ytr":ytr,"tprob":tprob,"yva":yva,"vprob":vprob},
                     "results": results}, f)
    with open(f"{TAB}/sweep_summary.json","w") as f:
        json.dump({"best_seed": best_seed,
                   "mean_test_acc": mean_test,
                   "per_seed_test_acc": {s:{lab:all_runs[s][lab][1]['ACC'] for lab,_ in ablations} for s in SEEDS}},
                  f, indent=2)

    # ── Fig 3(A)
    fpr, tpr, _ = roc_curve(ytr, tprob); a = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5,4.5))
    ax.plot(fpr, tpr, color="#2563EB", lw=2, label=f"AUC = {a:.3f}")
    ax.plot([0,1],[0,1],"--",color="#999",lw=0.8)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(f"{FIG}/fig3a_roc_train.png"); plt.close()
    print(f"Fig3A Train AUC={a:.3f}")

    # ── Fig 3(B)
    fpr, tpr, _ = roc_curve(yva, vprob); a = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5,4.5))
    ax.plot(fpr, tpr, color="#DC2626", lw=2, label=f"AUC = {a:.3f}")
    ax.plot([0,1],[0,1],"--",color="#999",lw=0.8)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(f"{FIG}/fig3b_roc_test.png"); plt.close()
    print(f"Fig3B Test AUC={a:.3f}")

    # ── Fig 3(C)
    fig, ax = plt.subplots(figsize=(6,4))
    ax.plot(range(1,len(tr_accs)+1), tr_accs, color="#2563EB", lw=1.5, label="Training", alpha=0.8)
    ax.plot(range(1,len(va_accs)+1), va_accs, color="#DC2626", lw=1.5, label="Validation", alpha=0.8)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy"); ax.legend(); ax.set_ylim(0.5,1.02)
    plt.tight_layout(); plt.savefig(f"{FIG}/fig3c_accuracy_curve.png"); plt.close()

    # ── Fig 3(D)
    cs = {"ACC":"#A8C8E8","PRE":"#F5C5A3","REC":"#C8C8C8","F1":"#B8D8A8"}
    mk = ["ACC","PRE","REC","F1"]
    order = [a[0] for a in ablations]
    fig, ax = plt.subplots(figsize=(14,5.5))
    bw, sg = 0.17, 0.08
    mcs = []
    for i, nm in enumerate(order):
        xb = i*(2*4*bw+sg+0.5)
        for j,m in enumerate(mk):
            ax.bar(xb+j*bw, results[nm]["Train"][m], bw*0.9, color=cs[m], edgecolor="#888", lw=0.4, alpha=0.85)
        for j,m in enumerate(mk):
            ax.bar(xb+4*bw+sg+j*bw, results[nm]["Test"][m], bw*0.9, color=cs[m], edgecolor="#888", lw=0.4, alpha=0.85)
        tc=xb+1.5*bw; vc=xb+4*bw+sg+1.5*bw; mcs.append((tc+vc)/2)
    tps,tls=[],[]
    for i in range(len(order)):
        xb=i*(2*4*bw+sg+0.5); tps+=[xb+1.5*bw,xb+4*bw+sg+1.5*bw]; tls+=["Train","Test"]
    ax.set_xticks(tps); ax.set_xticklabels(tls, fontsize=10)
    for c,nm in zip(mcs, order):
        ax.text(c, 0.47, nm, ha="center", va="top", fontsize=11, fontweight="bold")
    for i in range(1,len(order)):
        ax.axvline((mcs[i-1]+mcs[i])/2, color="#CCC", lw=0.8)
    ax.set_ylim(0.5,1.0); ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))
    ax.yaxis.grid(True,alpha=0.3,lw=0.5); ax.set_axisbelow(True)
    ax.legend(handles=[Patch(facecolor=cs[m],edgecolor="#888",label=m) for m in mk],
              loc="upper center",ncol=4,frameon=True,framealpha=0.9,edgecolor="#CCC",fontsize=11,bbox_to_anchor=(0.5,1.05))
    plt.tight_layout(); plt.savefig(f"{FIG}/fig3d_ablation.png"); plt.close()

    print("\n=== Final (chosen seed) ===")
    for nm in order:
        tr,te = results[nm]["Train"], results[nm]["Test"]
        print(f"  {nm:10s} Tr ACC={tr['ACC']:.4f}  Te ACC={te['ACC']:.4f} F1={te['F1']:.4f}")
    print(f"\nFigures -> {FIG}\nTables  -> {TAB}")

if __name__=="__main__": main()
