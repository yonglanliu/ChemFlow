#!/usr/bin/env python
"""Cluster ligands (Butina on Morgan fingerprints), map them with t-SNE, and explore them.

Writes ONE self-contained interactive HTML page:

  * two t-SNE plots, both coloured by the same fingerprint clusters
      left  : Morgan ECFP4 (2048 bit), Tanimoto distance  -> structural similarity
      right : RDKit physchem descriptors (standardised)    -> property space
  * a 3D pose viewer (3Dmol.js): CLICK a point (or a table row) to see that ligand's pose
    from the SDF together with the receptor (--receptor), pocket residues within 5 A
  * a sortable, filterable ligand table below (ID, SMILES + the ticked properties)

Properties: every SDF data field, RDKit descriptors, and LogD / LogS (kinetic and
thermodynamic) predicted with ChemFlow's bundled physchem models. In the page you choose
which properties show on hover and in the table, which one names a ligand, and what to
colour by (cluster or any numeric property). Hover also shows the 2D structure.
Click a legend chip to isolate a cluster; a button downloads everything as CSV.

Needs (chemflow env): rdkit, numpy, scipy, scikit-learn; chemprop for LogD/LogS.
Offline pose viewer: save 3Dmol-min.js and pass --3dmol-js (else it loads from the web).

    python scripts/tsne_cluster_ligands.py ligands.sdf -o ligands_tsne.html
    python scripts/tsne_cluster_ligands.py poses.sdf --receptor protein.pdb \\
        --receptor-radius 15 --3dmol-js 3Dmol-min.js -o ligands_tsne.html
    python scripts/tsne_cluster_ligands.py ligands.sdf --cutoff 0.4 --perplexity 40 --limit 500
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
           "#17becf", "#bcbd22", "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173",
           "#3182bd", "#e6550d", "#31a354", "#756bb1", "#636363", "#fd8d3c"]


# --------------------------------------------------------------------------- chemistry


def load_molecules(path: Path):
    """Return (ids, mols, props): unique ids from the SDF titles, hydrogen-stripped molecules
    and EVERY SDF data field per molecule (kept numeric when it parses as a number)."""
    from rdkit import Chem

    ids, mols, props = [], [], []
    seen: dict[str, int] = {}
    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    for i, mol in enumerate(supplier, start=1):
        if mol is None:
            continue
        name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
        name = name or f"lig{i}"
        if name in seen:  # keep ids unique (several poses/duplicates with one title)
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
        ids.append(name)
        props.append(dict(mol.GetPropsAsDict(includePrivate=False, includeComputed=False)))
        mols.append(Chem.RemoveHs(mol))
    return ids, mols, props


def fingerprints(mols, radius: int, n_bits: int):
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return [gen.GetFingerprint(m) for m in mols]


def distance_matrix(fps):
    import numpy as np
    from rdkit import DataStructs

    n = len(fps)
    sim = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        sim[i] = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
    return 1.0 - sim


def butina(dist, cutoff: float):
    """Butina clustering from a full distance matrix; returns labels ordered by size."""
    import numpy as np
    from rdkit.ML.Cluster import Butina

    n = dist.shape[0]
    flat = dist[np.tril_indices(n, k=-1)].tolist()  # lower triangle, row by row
    clusters = Butina.ClusterData(flat, n, cutoff, isDistData=True)
    labels = np.empty(n, dtype=int)
    for cid, members in enumerate(sorted(clusters, key=len, reverse=True)):
        labels[list(members)] = cid
    return labels


def physchem(mols):
    import numpy as np
    from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors as rd

    cols = ["MW", "logP", "TPSA", "HBD", "HBA", "RotB", "Rings", "AromRings", "Fsp3", "HeavyAtoms"]
    rows = [[Descriptors.MolWt(m), Crippen.MolLogP(m), rd.CalcTPSA(m), rd.CalcNumHBD(m),
             rd.CalcNumHBA(m), rd.CalcNumRotatableBonds(m), rd.CalcNumRings(m),
             rd.CalcNumAromaticRings(m), rd.CalcFractionCSP3(m), m.GetNumHeavyAtoms()]
            for m in mols]
    return cols, np.asarray(rows, dtype=float)


def admet_predictions(smiles, *, device: str = "auto", mc_samples: int = 0,
                      domain: bool = True, properties=("LOGD", "SOLUBILITY",
                                                      "THERMODYNAMIC_SOLUBILITY"),
                      batch_size: int = 256):
    """LogD and LogS (kinetic + thermodynamic) from ChemFlow's bundled physchem module.

    Uses ``chemflow.desktop.physchem_model.PhysChemModel`` with the bundled ``logd_best.pt`` /
    ``solubility_best.pt`` checkpoints - the same models as the desktop "Predict LogD and
    solubility" page. Returns a DataFrame aligned with ``smiles`` (without the SMILES column).
    """
    import sys

    try:
        from chemflow.desktop.physchem_model import PhysChemModel, bundled_physchem_checkpoints
    except ImportError:
        # run from a source checkout without `pip install -e .`
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from chemflow.desktop.physchem_model import PhysChemModel, bundled_physchem_checkpoints

    paths = bundled_physchem_checkpoints()
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"bundled physchem checkpoint(s) missing: {missing}")
    wanted = {k: v for k, v in paths.items() if k in properties}
    model = PhysChemModel(wanted, device=None if device == "auto" else device,
                          applicability_domain=domain)
    frame = model.predict_frame(list(smiles), properties=list(wanted), batch_size=batch_size,
                                mc_dropout_samples=mc_samples)
    return frame.drop(columns=["SMILES"])


def depict(mols, size=(220, 170)):
    """2D structure SVG per molecule (embedded in the page; hover shows it)."""
    import re

    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    svgs = []
    for m in mols:
        try:
            mm = Chem.Mol(m)
            rdDepictor.Compute2DCoords(mm)  # 2D layout; the SDF holds 3D poses
            d = rdMolDraw2D.MolDraw2DSVG(size[0], size[1])
            d.drawOptions().clearBackground = False
            d.DrawMolecule(mm)
            d.FinishDrawing()
            svg = re.sub(r"<\?xml[^>]*\?>\s*", "", d.GetDrawingText())
            svgs.append(svg)
        except Exception:
            svgs.append("")
    return svgs


def tsne(x, *, metric: str, perplexity: float, seed: int):
    from sklearn.manifold import TSNE

    perplexity = max(2.0, min(perplexity, (len(x) - 1) / 3.0))
    return TSNE(n_components=2, metric=metric, perplexity=perplexity, init="random",
                random_state=seed, learning_rate="auto").fit_transform(x)


# --------------------------------------------------------------------------- HTML

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Ligand t-SNE clusters</title>
__VIEWER_JS__
<style>
 :root{color-scheme:light}
 body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:16px;color:#222;background:#fff}
 h2{margin:0 0 4px} .sub{color:#666;font-size:13px;margin-bottom:10px}
 .bar{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin:8px 0;font-size:13px}
 .bar label{display:flex;align-items:center;gap:5px}
 select{font-size:13px;padding:2px 4px;max-width:260px}
 details{border:1px solid #ccc;border-radius:6px;padding:4px 10px;background:#fafafa;margin:6px 0}
 summary{cursor:pointer;font-size:13px;font-weight:600}
 #fields{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:2px 14px;
         margin:8px 0;font-size:12px;max-height:240px;overflow:auto}
 #fields label{display:flex;gap:5px;align-items:center;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
 .panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;align-items:start}
 @media (max-width:1250px){.panels{grid-template-columns:repeat(2,minmax(0,1fr))}
   .panels .panel:nth-child(3){grid-column:1/-1}}
 @media (max-width:760px){.panels{grid-template-columns:minmax(0,1fr)}}
 .panel{min-width:0}
 .panel h3{margin:4px 0;font-size:14px;font-weight:600}
 #c0,#c1{width:100%;height:460px;border:1px solid #ccc;border-radius:6px;background:#fafafa;display:block}
 #legend{margin:10px 0;display:flex;flex-wrap:wrap;gap:6px;align-items:center}
 .chip{display:flex;align-items:center;gap:5px;border:1px solid #ccc;border-radius:12px;padding:2px 9px;
       font-size:12px;cursor:pointer;user-select:none;background:#fff}
 .chip.on{border-color:#222;background:#eee} .sw{width:11px;height:11px;border-radius:50%}
 #grad{height:12px;width:260px;border-radius:3px;border:1px solid #bbb}
 #tip{position:fixed;pointer-events:none;display:none;background:#fffffff2;border:1px solid #888;
      border-radius:6px;padding:6px 9px;font-size:12px;max-width:440px;word-break:break-all;
      box-shadow:0 2px 8px #0003;z-index:9}
 .st2{background:#fff;border:1px solid #ddd;border-radius:4px;width:220px;height:170px;flex:none}
 #twrap{max-height:520px;overflow:auto;border:1px solid #ccc;border-radius:6px}
 table#tt{border-collapse:collapse;font-size:12px;width:100%}
 #tt th{position:sticky;top:0;background:#f0f0f0;border-bottom:1px solid #bbb;padding:4px 8px;text-align:left;
        cursor:pointer;white-space:nowrap;user-select:none}
 #tt th:hover{background:#e2e2e2}
 #tt td{padding:3px 8px;border-bottom:1px solid #eee;white-space:nowrap}
 #tt td.n{text-align:right;font-variant-numeric:tabular-nums}
 #tt td.smi{max-width:300px;overflow:hidden;text-overflow:ellipsis;font-family:monospace;font-size:11px}
 #tt tbody tr{cursor:pointer} #tt tbody tr:hover{background:#eef5ff} #tt tr.pk{background:#ffe9e9}
 .tbar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:6px 0;font-size:13px}
 #tip .k{color:#666} .st{background:#fff;border:1px solid #ddd;border-radius:4px;margin:4px 0;width:220px;height:170px}
 button{font-size:12px;padding:4px 10px;cursor:pointer}
 #viewer{width:100%;height:460px;position:relative;border:1px solid #ccc;border-radius:6px;background:#fff}
 .vopts{display:flex;gap:12px;font-size:12px;margin:2px 0 4px;flex-wrap:wrap}
 .vopts label{display:flex;align-items:center;gap:4px}
 #vmsg{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#777;
       font-size:13px;text-align:center;padding:20px;pointer-events:none;z-index:2}
</style></head><body>
<h2>Ligand t-SNE &amp; fingerprint clusters</h2>
<div class="sub" id="sub"></div>
<div class="bar">
 <label>Color by <select id="colorBy"></select></label>
 <label>Name from <select id="nameFrom"></select></label>
 <label><input type="checkbox" id="showStruct"> Show structure</label>
 <button id="csv">Download table (CSV)</button>
 <button id="clr">Show all clusters</button>
</div>
<details id="fdet"><summary>Hover fields &mdash; choose which properties to show (<span id="nf"></span>)</summary>
 <div style="margin-top:6px"><button id="fall">Select all</button> <button id="fnone">Select none</button></div>
 <div id="fields"></div>
</details>
<div id="legend"></div>
<div class="panels">
 <div class="panel"><h3>Morgan ECFP4 fingerprint (Tanimoto)</h3><canvas id="c0"></canvas></div>
 <div class="panel"><h3>Physicochemical descriptors</h3><canvas id="c1"></canvas></div>
 <div class="panel"><h3>Binding pose <span id="vname" style="font-weight:400;color:#555"></span></h3>
  <div class="vopts">
   <label><input type="checkbox" id="vRec" checked>receptor</label>
   <label><input type="checkbox" id="vPocket" checked>pocket residues (5 &Aring;)</label>
   <label><input type="checkbox" id="vSurf">pocket surface</label>
  </div>
  <div id="viewer"><div id="vmsg">Click a point to show its binding pose</div></div>
  <div id="vstat" style="font-size:11px;color:#777;margin-top:3px"></div>
  <div id="sel2d" style="display:flex;gap:10px;align-items:center;margin-top:6px;font-size:12px"></div>
 </div>
</div>
<div id="tbl" style="margin-top:18px">
 <h3 style="margin:4px 0;font-size:14px">Ligand table <span id="tcount" style="font-weight:400;color:#666"></span></h3>
 <div class="tbar">
  <input id="tfilter" type="search" placeholder="filter by ID or SMILES" style="padding:3px 6px;width:220px">
  <button id="tprev">&#9664;</button> <span id="tpage"></span> <button id="tnext">&#9654;</button>
  <label>rows per page <select id="tsize"><option>50</option><option selected>100</option><option>250</option><option>500</option></select></label>
  <span style="color:#777;font-size:12px">Columns follow the ticked "Hover fields". Click a header to sort, a row to show its pose.</span>
 </div>
 <div id="twrap"><table id="tt"></table></div>
</div>
<div id="tip"></div>
<script>
const D=__DATA__;
const PAL=__PALETTE__, GREY="#b0b0b0";
const pts=D.pts, N=pts.length;
const topC=D.top;                 // cluster ids that get their own colour (largest first)
const isNum=v=>typeof v==="number"&&isFinite(v);
// ---- fields: built-ins + every SDF/calculated property -------------------------------
const FIELDS=["Cluster","Cluster size","SMILES",...D.props];
const numeric=D.props.filter(k=>{let n=0;for(const p of pts){const v=p.props[k];
  if(v===undefined||v===null||v==="")continue; if(!isNum(v))return false; n++;} return n>0;});
const BOOKKEEP=k=>k.startsWith("s_m_subgroup")||k.startsWith("b_m_subgroup");
const checked=new Set(FIELDS.filter(f=>D.defaultFields?(["Cluster","Cluster size","SMILES"].includes(f)||D.defaultFields.includes(f)):!BOOKKEEP(f)));
let tSortKey=null, tDir=1, tPage=0, tSize=100, tFilter="", tCols=[], ready=false;
let sel=null, hover=-1, picked=-1, colorBy="Cluster", nameFrom=D.nameProp||"";
document.getElementById("sub").textContent=
  `${N} ligands, ${D.ncl} Butina clusters (Tanimoto distance cutoff ${D.cutoff}); `+
  `top ${topC.length} clusters coloured, the rest grey.`;

// ---- controls ---------------------------------------------------------------------------
const byId=id=>document.getElementById(id);
const cb=byId("colorBy"), nm=byId("nameFrom"), fl=byId("fields");
cb.innerHTML=`<option value="Cluster">Cluster (Butina)</option>`+
  numeric.map(k=>`<option value="${k}">${k}</option>`).join("");
nm.innerHTML=`<option value="">SDF title (ID)</option>`+
  D.props.map(k=>`<option value="${k}"${k===nameFrom?" selected":""}>${k}</option>`).join("");
FIELDS.forEach(f=>{
  const l=document.createElement("label"),i=document.createElement("input");
  i.type="checkbox";i.checked=checked.has(f);i.dataset.f=f;
  i.onchange=()=>{i.checked?checked.add(f):checked.delete(f);count();};
  l.title=f;l.appendChild(i);l.appendChild(document.createTextNode(f));fl.appendChild(l);
});
function count(){byId("nf").textContent=`${checked.size} of ${FIELDS.length} selected`;renderTable();}
function setAll(v){fl.querySelectorAll("input").forEach(i=>{i.checked=v;v?checked.add(i.dataset.f):checked.delete(i.dataset.f);});count();}
byId("fall").onclick=()=>setAll(true);byId("fnone").onclick=()=>setAll(false);
byId("showStruct").checked=!!D.svg;byId("showStruct").disabled=!D.svg;
count();

// ---- colour -----------------------------------------------------------------------------
const clusterColor=cl=>{const k=topC.indexOf(cl);return k<0?GREY:PAL[k%PAL.length]};
const STOPS=[[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];  // viridis-like
function ramp(t){t=Math.max(0,Math.min(1,t))*(STOPS.length-1);const a=Math.floor(t),b=Math.min(a+1,STOPS.length-1),f=t-a;
  return "rgb("+[0,1,2].map(j=>Math.round(STOPS[a][j]+(STOPS[b][j]-STOPS[a][j])*f)).join(",")+")";}
let lo=0,hi=1;
function setRange(k){
  const v=pts.map(p=>p.props[k]).filter(isNum).sort((a,b)=>a-b);
  lo=v[Math.floor(0.02*(v.length-1))];hi=v[Math.ceil(0.98*(v.length-1))];if(hi===lo){lo=v[0];hi=v[v.length-1]||lo+1;}
}
const colorOf=i=>{
  if(colorBy==="Cluster")return clusterColor(pts[i].cl);
  const v=pts[i].props[colorBy];return isNum(v)?ramp((v-lo)/((hi-lo)||1)):GREY;};
const lg=byId("legend");
function buildLegend(){
  lg.innerHTML="";
  if(colorBy==="Cluster"){
    topC.forEach((cl,k)=>{
      const d=document.createElement("div");d.className="chip"+(sel===cl?" on":"");
      d.innerHTML=`<span class="sw" style="background:${PAL[k%PAL.length]}"></span>C${cl} (${D.sizes[cl]})`;
      d.onclick=()=>{sel=(sel===cl?null:cl);buildLegend();draw();};
      lg.appendChild(d);
    });
  }else{
    const g=STOPS.map((s,i)=>`rgb(${s}) ${i*100/(STOPS.length-1)}%`).join(",");
    lg.innerHTML=`<b style="font-size:12px">${colorBy}</b> <span style="font-size:12px">${lo.toFixed(2)}</span>`+
      `<div id="grad" style="background:linear-gradient(90deg,${g})"></div><span style="font-size:12px">${hi.toFixed(2)}</span>`+
      `<span style="font-size:11px;color:#777">(2&ndash;98 percentile; grey = no value)</span>`;
  }
  renderTable();
}
cb.onchange=()=>{colorBy=cb.value;sel=null;if(colorBy!=="Cluster")setRange(colorBy);buildLegend();draw();};
nm.onchange=()=>{nameFrom=nm.value;renderTable();};
byId("clr").onclick=()=>{sel=null;buildLegend();draw();};

// ---- plots ------------------------------------------------------------------------------
const P=[0,1].map(k=>{
  const xs=pts.map(p=>p.xy[k][0]), ys=pts.map(p=>p.xy[k][1]);
  const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
  return pts.map(p=>[(p.xy[k][0]-x0)/(x1-x0||1),(p.xy[k][1]-y0)/(y1-y0||1)]);
});
const cv=[byId("c0"),byId("c1")];
const M=14;
function size(){cv.forEach(c=>{const r=c.getBoundingClientRect(),d=window.devicePixelRatio||1;
  c.width=r.width*d;c.height=r.height*d;});draw();}
function pos(k,i){const c=cv[k],d=window.devicePixelRatio||1,w=c.width/d,h=c.height/d;
  return [M+P[k][i][0]*(w-2*M), M+(1-P[k][i][1])*(h-2*M)];}
function draw(){
  cv.forEach((c,k)=>{
    const g=c.getContext("2d"),d=window.devicePixelRatio||1;
    g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,c.width,c.height);
    const dim=i=>sel!==null&&pts[i].cl!==sel;
    for(let pass=0;pass<2;pass++){           // dimmed first, then active on top
      for(let i=0;i<N;i++){
        if((pass===0)!==dim(i))continue;
        const [x,y]=pos(k,i);
        g.globalAlpha=dim(i)?0.12:0.85;g.fillStyle=colorOf(i);
        g.beginPath();g.arc(x,y,dim(i)?2.5:3.5,0,6.283);g.fill();
      }
    }
    g.globalAlpha=1;
    if(picked>=0){const [x,y]=pos(k,picked);g.strokeStyle="#d62728";g.lineWidth=3;
      g.beginPath();g.arc(x,y,9,0,6.283);g.stroke();}
    if(hover>=0){const [x,y]=pos(k,hover);g.strokeStyle="#000";g.lineWidth=2;
      g.beginPath();g.arc(x,y,8,0,6.283);g.stroke();}
  });
}
const tip=byId("tip");
const esc=s=>String(s).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
function fmt(v){return isNum(v)&&!Number.isInteger(v)?(Math.abs(v)<1e-3||Math.abs(v)>1e6?v.toExponential(3):+v.toFixed(4)):v;}
function tipHtml(i){
  const p=pts[i], nv=nameFrom?p.props[nameFrom]:null;
  const name=(nv!==undefined&&nv!==null&&nv!=="")?nv:p.id;
  let h=`<b>${esc(name)}</b>`+(String(name)!==p.id?` <span class="k">(${esc(p.id)})</span>`:"");
  if(byId("showStruct").checked&&D.svg)h+=`<div class="st">${D.svg[i]}</div>`;
  const rows=[];
  FIELDS.forEach(f=>{
    if(!checked.has(f))return;
    let v=f==="Cluster"?p.cl:f==="Cluster size"?D.sizes[p.cl]:f==="SMILES"?p.smi:p.props[f];
    if(v===undefined||v===null||v==="")return;
    rows.push(`<span class="k">${esc(f)}:</span> ${esc(fmt(v))}`);
  });
  return h+(rows.length?"<br>"+rows.join("<br>"):"");
}
cv.forEach((c,k)=>{
  c.addEventListener("mousemove",e=>{
    const r=c.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top;
    let best=-1,bd=100;
    for(let i=0;i<N;i++){ if(sel!==null&&pts[i].cl!==sel)continue;
      const [x,y]=pos(k,i),dd=(x-mx)**2+(y-my)**2; if(dd<bd){bd=dd;best=i;} }
    if(best!==hover){hover=best;draw();}
    if(best<0){tip.style.display="none";return;}
    tip.innerHTML=tipHtml(best);
    tip.style.display="block";
    const tw=tip.offsetWidth,th=tip.offsetHeight;
    tip.style.left=Math.min(e.clientX+14,window.innerWidth-tw-8)+"px";
    tip.style.top=Math.min(e.clientY+14,window.innerHeight-th-8)+"px";
  });
  c.addEventListener("mouseleave",()=>{hover=-1;tip.style.display="none";draw();});
  c.addEventListener("click",()=>{if(hover>=0){picked=hover;draw();showPose(picked);renderTable();}});
  c.style.cursor="pointer";
});

// ---- 3D binding pose (3Dmol.js) --------------------------------------------------------
let viewer=null, recModel=null, ligModel=null, surfId=null;
const vmsg=byId("vmsg");
function ensureViewer(){
  if(viewer)return true;
  if(typeof $3Dmol==="undefined"){
    vmsg.textContent="3Dmol.js could not be loaded (offline?). Re-generate with --3dmol-js <path to 3Dmol-min.js> to embed it.";
    return false;}
  try{
    viewer=$3Dmol.createViewer(byId("viewer"),{backgroundColor:"white"});
    if(D.receptor){recModel=viewer.addModel(D.receptor.text,D.receptor.fmt);}
  }catch(e){vmsg.style.display="flex";vmsg.textContent="3Dmol error: "+e.message;console.error(e);viewer=null;return false;}
  return true;
}
function vstat(t,bad){const e=byId("vstat");e.textContent=t;e.style.color=bad?"#c0392b":"#777";}
function styleViewer(){
  if(!viewer)return;
  try{
    if(recModel){
      // viewer-level calls: `within` has to see BOTH models (the ligand lives in another one)
      viewer.setStyle({model:recModel}, byId("vRec").checked?{cartoon:{color:"#c9c9d6",opacity:0.85}}:{});
      if(byId("vPocket").checked&&ligModel)
        viewer.addStyle({model:recModel,within:{distance:5,sel:{model:ligModel}},byres:true},
                        {stick:{colorscheme:"whiteCarbon",radius:0.13}});
    }
    if(surfId!==null){viewer.removeSurface(surfId);surfId=null;}
    if(byId("vSurf").checked&&recModel&&ligModel){
      surfId=viewer.addSurface($3Dmol.SurfaceType.VDW,{opacity:0.45,color:"white"},
        {model:recModel,within:{distance:8,sel:{model:ligModel}}});}
  }catch(e){vstat("viewer style error: "+e.message,true);console.error(e);}
  viewer.render();
}
function show2D(i){
  const p=pts[i],nv=nameFrom?p.props[nameFrom]:null;
  const name=(nv!==undefined&&nv!==null&&nv!=="")?nv:p.id;
  byId("sel2d").innerHTML=`<div class="st2">${D.svg?D.svg[i]:""}</div>`+
    `<div><b>${esc(name)}</b>${String(name)!==p.id?` <span class="k">(${esc(p.id)})</span>`:""}<br>`+
    `cluster ${p.cl} (size ${D.sizes[p.cl]})<br><span style="font-family:monospace;font-size:11px;color:#555;word-break:break-all">${esc(p.smi)}</span></div>`;
}
function showPose(i){
  show2D(i);                                // 2D structure on every click (plot or table)
  if(!D.poses)return;                       // generated with --no-poses
  if(!ensureViewer())return;
  vmsg.style.display="none";
  try{
    if(ligModel){viewer.removeModel(ligModel);ligModel=null;}
    ligModel=viewer.addModel(D.poses[i],"sdf");
    ligModel.setStyle({},{stick:{colorscheme:"greenCarbon",radius:0.22}});
  }catch(e){vstat("ligand load error: "+e.message,true);console.error(e);}
  styleViewer();
  try{viewer.zoomTo({model:ligModel});viewer.zoom(0.8);}catch(e){console.error(e);}
  viewer.render();
  const nr=recModel?recModel.selectedAtoms({}).length:0, nl=ligModel?ligModel.selectedAtoms({}).length:0;
  vstat(D.receptor?(nr?`receptor: ${nr} atoms | ligand: ${nl} atoms`
        :"receptor loaded but has 0 atoms - check the --receptor file / --receptor-radius"):
        `ligand: ${nl} atoms (no receptor supplied)`, D.receptor&&!nr);
  const p=pts[i],nv=nameFrom?p.props[nameFrom]:null;
  byId("vname").textContent="— "+((nv!==undefined&&nv!==null&&nv!=="")?nv:p.id)+" (cluster "+p.cl+")";
}
["vRec","vPocket","vSurf"].forEach(id=>byId(id).onchange=styleViewer);
if(!D.poses){vmsg.textContent="No 3D poses embedded.";}
else if(!D.receptor){byId("vRec").checked=false;byId("vRec").disabled=byId("vPocket").disabled=byId("vSurf").disabled=true;
  vmsg.textContent="Click a point to show its pose (no receptor supplied: use --receptor)";}
byId("csv").onclick=()=>{
  const q=s=>'"'+String(s===undefined||s===null?"":s).replace(/"/g,'""')+'"';
  const head=["ligand_id","smiles","cluster","cluster_size","fp_tsne_1","fp_tsne_2","desc_tsne_1","desc_tsne_2",...D.props];
  let t=head.map(q).join(",")+"\n";
  pts.forEach(p=>{t+=[p.id,p.smi,p.cl,D.sizes[p.cl],p.xy[0][0],p.xy[0][1],p.xy[1][0],p.xy[1][1],
    ...D.props.map(k=>p.props[k])].map(q).join(",")+"\n";});
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([t],{type:"text/csv"}));
  a.download="ligand_tsne_clusters.csv";a.click();
};

// ---- sortable ligand table ----------------------------------------------------------------
function cellVal(p,f){return f==="Cluster"?p.cl:f==="Cluster size"?D.sizes[p.cl]:f==="SMILES"?p.smi:
  f==="ID"?p.id:f==="Name"?(nameFrom?p.props[nameFrom]:p.id):p.props[f];}
const isEmpty=v=>v===undefined||v===null||v==="";
function renderTable(){
  if(!ready)return;
  tCols=["ID"].concat(nameFrom?["Name"]:[],["SMILES"],FIELDS.filter(f=>f!=="SMILES"&&checked.has(f)));
  if(tSortKey!==null&&!tCols.includes(tSortKey))tSortKey=null;
  const q=tFilter.trim().toLowerCase();
  const idx=[];
  for(let i=0;i<N;i++){
    if(sel!==null&&pts[i].cl!==sel)continue;
    if(q&&!(pts[i].id.toLowerCase().includes(q)||pts[i].smi.toLowerCase().includes(q)))continue;
    idx.push(i);
  }
  if(tSortKey!==null){
    const k=tSortKey;
    idx.sort((a,b)=>{const x=cellVal(pts[a],k),y=cellVal(pts[b],k),ex=isEmpty(x),ey=isEmpty(y);
      if(ex||ey)return ex&&ey?0:(ex?1:-1);                 // empty values always last
      if(isNum(x)&&isNum(y))return (x-y)*tDir;
      return String(x).localeCompare(String(y),undefined,{numeric:true})*tDir;});
  }
  const pages=Math.max(1,Math.ceil(idx.length/tSize));tPage=Math.min(tPage,pages-1);
  const rows=idx.slice(tPage*tSize,(tPage+1)*tSize);
  let h="<thead><tr>"+tCols.map((c,ci)=>`<th data-ci="${ci}">${esc(c)}${tSortKey===c?(tDir>0?" &#9650;":" &#9660;"):""}</th>`).join("")+"</tr></thead><tbody>";
  rows.forEach(i=>{const p=pts[i];
    h+=`<tr data-i="${i}"${i===picked?' class="pk"':""}>`+tCols.map(c=>{const v=cellVal(p,c),s=isEmpty(v)?"":esc(fmt(v));
      return c==="SMILES"?`<td class="smi" title="${s}">${s}</td>`:`<td${isNum(v)?' class="n"':""}>${s}</td>`;}).join("")+"</tr>";});
  byId("tt").innerHTML=h+"</tbody>";
  byId("tcount").textContent=`(${idx.length} of ${N} ligands${sel!==null?", cluster "+sel:""})`;
  byId("tpage").textContent=`page ${tPage+1} / ${pages}`;
  byId("tprev").disabled=tPage<=0;byId("tnext").disabled=tPage>=pages-1;
}
byId("tt").onclick=e=>{
  const th=e.target.closest("th");
  if(th){const k=tCols[+th.dataset.ci];
    if(tSortKey===k)tDir=-tDir;else{tSortKey=k;tDir=1;}
    tPage=0;renderTable();return;}
  const tr=e.target.closest("tr[data-i]");
  if(tr){picked=+tr.dataset.i;draw();showPose(picked);renderTable();}
};
byId("tfilter").oninput=e=>{tFilter=e.target.value;tPage=0;renderTable();};
byId("tsize").onchange=e=>{tSize=+e.target.value;tPage=0;renderTable();};
byId("tprev").onclick=()=>{tPage=Math.max(0,tPage-1);renderTable();};
byId("tnext").onclick=()=>{tPage++;renderTable();};
ready=true;
window.addEventListener("resize",size);buildLegend();size();
</script></body></html>
"""


VIEWER_CDN = "https://3Dmol.org/build/3Dmol-min.js"


def find_3dmol_js(explicit: Path | None = None) -> str | None:
    """Text of 3Dmol-min.js to inline (so the page works offline), or None -> use the CDN."""
    candidates = [Path(explicit)] if explicit else []
    try:
        import py3Dmol

        root = Path(py3Dmol.__file__).parent
        candidates += sorted(root.rglob("3Dmol*min.js")) + sorted(root.rglob("3Dmol.js"))
    except ImportError:
        pass
    for c in candidates:
        if c.is_file():
            return c.read_text(encoding="utf-8", errors="replace")
    if explicit:
        raise SystemExit(f"--3dmol-js file not found: {explicit}")
    return None


def load_receptor(path: Path, ligand_mols=None, radius: float = 0.0) -> dict:
    """Receptor text for 3Dmol. With ``radius`` > 0 (PDB only), keep only the residues that have
    an atom within that many Angstrom of ANY ligand atom - a much smaller page."""
    fmt = path.suffix.lower().lstrip(".")
    fmt = {"ent": "pdb", "cif": "cif", "mmcif": "cif", "pdbqt": "pdbqt", "mol2": "mol2"}.get(fmt, fmt)
    text = path.read_text(encoding="utf-8", errors="replace")
    if radius and radius > 0 and fmt == "pdb" and ligand_mols:
        import numpy as np
        from scipy.spatial import cKDTree

        xyz = np.vstack([m.GetConformer().GetPositions() for m in ligand_mols if m.GetNumConformers()])
        tree = cKDTree(xyz)
        lines = [l for l in text.splitlines() if l.startswith(("ATOM", "HETATM"))]
        coords = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in lines])
        near = tree.query(coords, distance_upper_bound=radius)[0] < np.inf
        keep = {(l[21], l[22:27]) for l, n in zip(lines, near) if n}  # chain + resseq/icode
        if keep:
            kept = [l for l in lines if (l[21], l[22:27]) in keep]
            print(f"Receptor trimmed to {len(keep)} residue(s) / {len(kept)} atoms "
                  f"within {radius} A of the ligands (of {len(lines)} atoms)")
            text = "\n".join(kept + ["END"]) + "\n"
        else:
            print(f"WARNING: no receptor atom lies within {radius} A of any ligand - the poses "
                  "are probably in a different coordinate frame than this receptor. "
                  "Embedding the WHOLE receptor instead.")
    n_atoms = sum(1 for l in text.splitlines() if l.startswith(("ATOM", "HETATM")))
    if fmt == "pdb" and n_atoms == 0:
        print(f"WARNING: {path} has no ATOM/HETATM records - nothing will be drawn.")
    return {"text": text, "fmt": fmt}


def _clean(v):
    """JSON-safe property value: keep numbers numeric, drop NaN/inf."""
    import math

    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def build_html(ids, smiles, labels, xy_fp, xy_desc, cutoff, props, n_colors=20,
               svgs=None, name_prop=None, poses=None, receptor=None, viewer_js=None,
               default_fields=None) -> str:
    """Assemble the self-contained interactive page (pure Python, no numpy needed).

    ``props`` is one dict per ligand with EVERY property to offer in the page (SDF fields
    plus calculated descriptors); numeric ones become 'Color by' options, all of them
    become selectable hover fields.
    """
    labels = [int(x) for x in labels]
    ncl = max(labels) + 1 if labels else 0
    sizes = [0] * ncl
    for lab in labels:
        sizes[lab] += 1
    top = [c for c in sorted(range(ncl), key=lambda c: -sizes[c]) if sizes[c] > 1][:n_colors]
    prop_names: list[str] = []
    for d in props:
        for k in d:
            if k not in prop_names:
                prop_names.append(k)
    pts = [{"id": ids[i], "smi": smiles[i], "cl": labels[i],
            "props": {k: _clean(v) for k, v in props[i].items()},
            "xy": [[round(float(xy_fp[i][0]), 3), round(float(xy_fp[i][1]), 3)],
                   [round(float(xy_desc[i][0]), 3), round(float(xy_desc[i][1]), 3)]]}
           for i in range(len(ids))]
    data = {"pts": pts, "sizes": sizes, "ncl": ncl, "top": top, "cutoff": cutoff,
            "props": prop_names, "nameProp": name_prop or "",
            "defaultFields": default_fields,
            "svg": svgs if svgs else None,
            "poses": poses if poses else None, "receptor": receptor}
    if viewer_js:
        loader = "<script>" + viewer_js.replace("</script", "<\\/script") + "</script>"
    else:
        loader = f'<script src="{VIEWER_CDN}"></script>'
    blob = json.dumps(data).replace("</", "<\\/")  # never close the <script> early
    # insert the (large, third-party) viewer script LAST so no placeholder inside it can clash
    return (HTML.replace("__DATA__", blob)
                .replace("__PALETTE__", json.dumps(PALETTE))
                .replace("__VIEWER_JS__", loader))


# --------------------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sdf", type=Path, help="Input ligands (.sdf)")
    ap.add_argument("-o", "--output", type=Path, default=None,
                    help="Output HTML (default: <sdf stem>_tsne.html next to the input)")
    ap.add_argument("--cutoff", type=float, default=0.6,
                    help="Butina Tanimoto DISTANCE cutoff (default 0.6 = similarity 0.4; "
                         "lower gives tighter, more numerous clusters)")
    ap.add_argument("--radius", type=int, default=2, help="Morgan radius (2 = ECFP4)")
    ap.add_argument("--bits", type=int, default=2048, help="Fingerprint length")
    ap.add_argument("--perplexity", type=float, default=30.0, help="t-SNE perplexity")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name-prop", default=None,
                    help="SDF property to use as the initial hover name (default: the SDF "
                         "title). Can be changed in the page.")
    ap.add_argument("--receptor", type=Path, default=None,
                    help="Receptor (.pdb/.cif) shown with the ligand when you CLICK a point. The "
                         "poses must be in this receptor's coordinate frame (docked poses).")
    ap.add_argument("--receptor-radius", type=float, default=0.0,
                    help="Keep only receptor residues within this many A of any ligand "
                         "(PDB; 0 = whole receptor). Shrinks the HTML for big proteins.")
    ap.add_argument("--3dmol-js", dest="js3d", type=Path, default=None,
                    help="Path to 3Dmol-min.js to embed (works offline). Default: use the "
                         "copy bundled with py3Dmol if present, else load it from 3dmol.org.")
    ap.add_argument("--no-poses", action="store_true",
                    help="Do not embed the 3D poses (smaller HTML, no pose viewer)")
    ap.add_argument("--no-admet", action="store_true",
                    help="Skip the LogD / LogS predictions (ChemFlow physchem module)")
    ap.add_argument("--admet-device", default="auto", choices=["auto", "cpu", "mps", "cuda"],
                    help="Device for the physchem models (default auto)")
    ap.add_argument("--mc-samples", type=int, default=0,
                    help="MC-dropout samples for LogD/LogS uncertainty (0 = off, faster)")
    ap.add_argument("--no-domain", action="store_true",
                    help="Skip the applicability-domain (OOD) analysis")
    ap.add_argument("--hover-default", choices=["all", "key"], default="all",
                    help="Hover fields ticked at start: all properties (default) or only the "
                         "key LogD/LogS ones. All are always listed and can be toggled in the page.")
    ap.add_argument("--no-structures", action="store_true",
                    help="Do not embed 2D structure drawings (smaller HTML)")
    ap.add_argument("--limit", type=int, default=0,
                    help="Only use the first N molecules (quick test run; 0 = all)")
    ap.add_argument("--colors", type=int, default=20, help="How many largest clusters get a colour")
    args = ap.parse_args(argv)

    import numpy as np
    from rdkit import Chem

    for label, p in (("ligand SDF", args.sdf), ("receptor", args.receptor)):
        if p is not None and not Path(p).is_file():
            raise SystemExit(f"{label} not found: {p}  (cwd: {Path.cwd()}) — give the full path")
    out = args.output or args.sdf.with_name(args.sdf.stem + "_tsne.html")
    ids, mols, props = load_molecules(args.sdf)
    if args.limit and args.limit > 0:
        ids, mols, props = ids[:args.limit], mols[:args.limit], props[:args.limit]
    print(f"Loaded {len(mols)} molecules from {args.sdf}")
    if len(mols) < 5:
        raise SystemExit("need at least 5 molecules for t-SNE")

    fps = fingerprints(mols, args.radius, args.bits)
    dist = distance_matrix(fps)
    labels = butina(dist, args.cutoff)
    sizes = np.bincount(labels)
    print(f"Butina (cutoff {args.cutoff}): {len(sizes)} clusters; largest {sizes.max()}, "
          f"singletons {int((sizes == 1).sum())}")

    print("t-SNE on fingerprints (Tanimoto distance)...")
    xy_fp = tsne(dist, metric="precomputed", perplexity=args.perplexity, seed=args.seed)

    cols, desc = physchem(mols)
    desc = np.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0)
    z = (desc - desc.mean(axis=0)) / np.where(desc.std(axis=0) == 0, 1, desc.std(axis=0))
    print("t-SNE on physicochemical descriptors...")
    xy_desc = tsne(z, metric="euclidean", perplexity=args.perplexity, seed=args.seed)

    smiles = [Chem.MolToSmiles(m) for m in mols]
    svgs = None if args.no_structures else depict(mols)
    poses = None if args.no_poses else [Chem.MolToMolBlock(m) for m in mols]
    receptor = None
    if args.receptor and not poses:
        print("NOTE: --receptor is ignored with --no-poses (the viewer needs the poses).")
    if args.receptor and poses:
        receptor = load_receptor(args.receptor, mols, args.receptor_radius)
        print(f"Receptor: {args.receptor} ({len(receptor['text']) / 1e6:.1f} MB embedded)")
    viewer_js = find_3dmol_js(args.js3d) if poses else None
    if poses and not viewer_js:
        print(f"3Dmol.js not found locally: the page will load it from {VIEWER_CDN} "
              "(needs internet; use --3dmol-js to embed it).")
    admet_cols: list[str] = []
    if not args.no_admet:
        print("Predicting LogD / LogS with the ChemFlow physchem module...")
        try:
            adm = admet_predictions(smiles, device=args.admet_device,
                                    mc_samples=args.mc_samples, domain=not args.no_domain)
        except Exception as exc:  # keep the t-SNE page even if the models can't run
            import traceback

            print(f"\n{'!' * 70}\nWARNING: LogD/LogS prediction FAILED: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            adm = None
            if not args.no_domain:
                print("Retrying without the applicability-domain analysis (--no-domain)...")
                try:
                    adm = admet_predictions(smiles, device=args.admet_device,
                                            mc_samples=args.mc_samples, domain=False)
                    print("OK without domain analysis: LogD/LogS added, 'Domain' columns omitted.")
                except Exception as exc2:
                    print(f"Retry failed too: {type(exc2).__name__}: {exc2}")
            if adm is None:
                print("LogD/LogS will NOT appear in the page.\n" + "!" * 70 + "\n")
        if adm is not None:
            admet_cols = list(adm.columns)
            print(f"Added {len(admet_cols)} LogD/LogS column(s): {', '.join(admet_cols[:6])}"
                  f"{' ...' if len(admet_cols) > 6 else ''}")
            for i, rec in enumerate(adm.to_dict("records")):
                for k, v in rec.items():
                    props[i][k] = v.item() if hasattr(v, "item") else v
    for i, d in enumerate(props):  # calculated descriptors join the SDF fields
        for j, col in enumerate(cols):
            d[col if col not in d else col + "_calc"] = round(float(desc[i, j]), 3)
    # Which hover fields start ticked: every property (default) or only the key LogD/LogS ones.
    # Either way ALL properties are listed in the page and can be toggled there.
    default_fields = None  # None -> everything ticked (bookkeeping s_m_subgroup* stay off)
    if args.hover_default == "key" and admet_cols:
        key_admet = [c for c in admet_cols
                     if c in ("LogD_prediction", "Domain")
                     or c.endswith("_prediction (log10 mol/L)")]
        default_fields = [k for k in props[0]
                          if not k.startswith(("s_m_subgroup", "b_m_subgroup"))
                          and k not in admet_cols] + key_admet
    html = build_html(ids, smiles, labels, xy_fp, xy_desc, args.cutoff, props,
                      args.colors, svgs, args.name_prop, poses, receptor, viewer_js,
                      default_fields)
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
