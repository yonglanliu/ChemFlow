// Scientific slides: sampling vs staged learning in REINVENT4, and the reward terms added.
// Build:  node make_slides.js
const pptxgen = require("pptxgenjs");

const THEME = {
  name: "ChemFlow Scientific",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1A1F24", lt1: "FFFFFF", dk2: "36454F", lt2: "F1F4F6",
    accent1: "065A82",  // staged learning / primary
    accent2: "6B7A86",  // sampling / neutral
    accent3: "B85042",  // the terms we added
    accent4: "2C5F2D",  // improved result
    accent5: "990011",  // failed result
    accent6: "1C7293",
    hlink: "065A82", folHlink: "1C7293",
  },
};
const K = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13.3 x 7.5 — must be set before any addSlide
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "ChemFlow";
pres.title = "Sampling vs staged learning in REINVENT4";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: K.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.55, y: 0.32, w: 12.2, h: 0.72,
        fontSize: 30, bold: true, color: C.text1, align: "left", margin: 0 }, text: " " } },
    { text: { text: "ChemFlow · linker design", options: { x: 0.55, y: 6.95, w: 6.0, h: 0.3,
        fontSize: 10, color: K.accent2, align: "left", margin: 0, isTextBox: true } } },
  ],
  slideNumber: { x: 12.45, y: 6.95, w: 0.4, h: 0.3, fontSize: 10, color: K.accent2 },
});

// ---------- small helpers ----------
const box = (s, { x, y, w, h, fill, line, text, size = 11, bold = false, color = K.dk1,
                  name }) => {
  s.addShape(pres.ShapeType.roundRect, {
    x, y, w, h, rectRadius: 0.05, fill: { color: fill },
    line: line ? { color: line, width: 1 } : { type: "none" },
    objectName: name,
  });
  s.addText(text, { x, y, w, h, fontSize: size, bold, color, align: "center",
    valign: "middle", margin: 0.04, isTextBox: true });
};

const arrow = (s, { x, y, w, color = K.accent2 }) =>
  s.addShape(pres.ShapeType.line, { x, y, w, h: 0, line: { color, width: 1.5,
    endArrowType: "triangle" } });

// =====================================================================
// Slide 1 — the comparison
// =====================================================================
const s1 = pres.addSlide({ masterName: "CONTENT" });
s1.addText("Two ways to use a generative model", { placeholder: "title" });
s1.addText("REINVENT4 offers both; they differ in whether the model itself changes",
  { x: 0.55, y: 1.0, w: 12.2, h: 0.32, fontSize: 14, color: K.dk2, italic: true,
    margin: 0, isTextBox: true });

// Cards wrap the flow diagrams only — if they ran behind the table the right-hand column
// would pick up a stray blue tint on alternating rows.
const colY = 1.55, colH = 2.42;
s1.addShape(pres.ShapeType.roundRect, { x: 0.55, y: colY, w: 5.95, h: colH, rectRadius: 0.06,
  fill: { color: K.lt2 }, line: { type: "none" }, objectName: "samplingCard" });
s1.addShape(pres.ShapeType.roundRect, { x: 6.8, y: colY, w: 5.95, h: colH, rectRadius: 0.06,
  fill: { color: "E8F0F4" }, line: { type: "none" }, objectName: "stagedCard" });

s1.addText("SAMPLING", { x: 0.85, y: colY + 0.2, w: 5.4, h: 0.3, fontSize: 15, bold: true,
  color: K.accent2, charSpacing: 1.5, margin: 0, isTextBox: true });
s1.addText("run_type = sampling", { x: 0.85, y: colY + 0.52, w: 5.4, h: 0.26, fontSize: 11,
  color: K.dk2, fontFace: "Courier New", margin: 0, isTextBox: true });

s1.addText("STAGED LEARNING", { x: 7.1, y: colY + 0.2, w: 5.4, h: 0.3, fontSize: 15, bold: true,
  color: K.accent1, charSpacing: 1.5, margin: 0, isTextBox: true });
s1.addText("run_type = staged_learning", { x: 7.1, y: colY + 0.52, w: 5.4, h: 0.26, fontSize: 11,
  color: K.dk2, fontFace: "Courier New", margin: 0, isTextBox: true });

// --- flow: sampling (one pass) ---
const fy = colY + 0.95;
box(s1, { x: 0.85, y: fy, w: 1.55, h: 0.6, fill: K.lt1, line: K.accent2,
  text: "prior", size: 11, bold: true, name: "s_prior" });
arrow(s1, { x: 2.45, y: fy + 0.3, w: 0.42 });
box(s1, { x: 2.92, y: fy, w: 1.55, h: 0.6, fill: K.lt1, line: K.accent2,
  text: "N molecules", size: 10, name: "s_mols" });
arrow(s1, { x: 4.52, y: fy + 0.3, w: 0.42 });
box(s1, { x: 4.99, y: fy, w: 1.26, h: 0.6, fill: K.lt1, line: K.accent2,
  text: "filter", size: 10, name: "s_filter" });
s1.addText("one pass · the model never changes", { x: 0.85, y: fy + 0.68, w: 5.4, h: 0.26,
  fontSize: 10, color: K.accent2, italic: true, margin: 0, isTextBox: true });

// --- flow: staged learning (loop) ---
box(s1, { x: 7.1, y: fy, w: 1.5, h: 0.6, fill: K.lt1, line: K.accent1,
  text: "agent", size: 11, bold: true, name: "t_agent" });
arrow(s1, { x: 8.65, y: fy + 0.3, w: 0.38, color: K.accent1 });
box(s1, { x: 9.08, y: fy, w: 1.5, h: 0.6, fill: K.lt1, line: K.accent1,
  text: "64 molecules", size: 10, name: "t_mols" });
arrow(s1, { x: 10.63, y: fy + 0.3, w: 0.38, color: K.accent1 });
box(s1, { x: 11.06, y: fy, w: 1.45, h: 0.6, fill: K.accent1, line: K.accent1,
  text: "score", size: 11, bold: true, color: "FFFFFF", name: "t_score" });
// return path
s1.addShape(pres.ShapeType.line, { x: 11.78, y: fy + 0.6, w: 0, h: 0.42,
  line: { color: K.accent1, width: 1.5 } });
s1.addShape(pres.ShapeType.line, { x: 7.85, y: fy + 1.02, w: 3.93, h: 0,
  line: { color: K.accent1, width: 1.5 } });
s1.addShape(pres.ShapeType.line, { x: 7.85, y: fy + 0.6, w: 0, h: 0.42,
  line: { color: K.accent1, width: 1.5, endArrowType: "triangle", beginArrowType: "none" } });
s1.addText("update weights  (DAP loss against the frozen prior)",
  { x: 7.1, y: fy + 1.08, w: 5.4, h: 0.26, fontSize: 10, color: K.accent1, italic: true,
    margin: 0, isTextBox: true });

// --- property rows ---
const rows = [
  ["What changes", "nothing — weights are fixed", "the agent's weights, every step"],
  ["Objective enters", "afterwards, as a filter", "during training, as the score"],
  ["Cost", "minutes", "hours (score × 64 × steps)"],
  ["Yield of a rare target", "whatever the prior happens to give", "the distribution moves onto the target"],
  ["Fails when", "the target is outside the prior", "the score is flat — nothing to climb"],
];
let ry = fy + 1.55;
rows.forEach(([label, left, right], i) => {
  if (i % 2 === 0) {
    s1.addShape(pres.ShapeType.rect, { x: 0.55, y: ry - 0.05, w: 12.2, h: 0.54,
      fill: { color: "FAFBFC" }, line: { type: "none" }, objectName: `band${i}` });
  }
  s1.addText(label, { x: 0.85, y: ry, w: 2.1, h: 0.44, fontSize: 11, bold: true,
    color: K.dk2, valign: "middle", margin: 0, isTextBox: true });
  s1.addText(left, { x: 3.0, y: ry, w: 3.3, h: 0.44, fontSize: 11, color: K.dk1,
    valign: "middle", margin: 0, isTextBox: true });
  s1.addText(right, { x: 7.1, y: ry, w: 5.4, h: 0.44, fontSize: 11, color: K.dk1,
    valign: "middle", margin: 0, isTextBox: true });
  ry += 0.56;
});
s1.addNotes("Sampling and staged learning are the same generator. The only difference is " +
  "whether the score is allowed to change the weights. Filtering can never produce something " +
  "the prior does not already make; training can.");

// =====================================================================
// Slide 2 — the reward
// =====================================================================
const s2 = pres.addSlide({ masterName: "CONTENT" });
s2.addText("Scoring reward for pose-aware linker design", { placeholder: "title" });
s2.addText("Two pose terms were added to REINVENT4 through its ExternalProcess hook; no change to REINVENT4 itself",
  { x: 0.55, y: 1.0, w: 12.2, h: 0.32, fontSize: 14, color: K.dk2, italic: true,
    margin: 0, isTextBox: true });

const terms = [
  { tag: "ADDED", name: "Pose geometry", w: "1.0",
    detail: "Embed the linker alone; superimpose each conformer on four reference points taken " +
            "from the two warhead poses (both attachment atoms and their exit vectors).",
    eq: "score = exp( −½ (RMSD / σ)² )", col: K.accent3 },
  { tag: "ADDED", name: "Pocket clearance", w: "1.0",
    detail: "Move the geometry-fitting conformers into the protein frame and count linker–protein " +
            "heavy-atom contacts below 3.0 Å.",
    eq: "score = exp( −contacts / 3 )", col: K.accent3 },
  { tag: "BUILT-IN", name: "Linker length window", w: "1.0",
    detail: "FragmentEffectiveLength — bonds between the attachment points — through a double " +
            "sigmoid centred on the window implied by the pose gap.",
    eq: "FragmentEffectiveLength + double_sigmoid", col: K.accent1 },
  { tag: "BUILT-IN", name: "Guards: QED · SA · rotatable bonds", w: "0.3",
    detail: "Keep molecules realistic while the pose terms are still near zero. Dropped " +
            "automatically for targets of 12+ bonds — see the caution below.",
    eq: "Qed · SAScore · FragmentNumRotBond", col: K.accent2 },
];

let ty = 1.52;
terms.forEach((t, i) => {
  const h = 1.02;
  s2.addShape(pres.ShapeType.roundRect, { x: 0.55, y: ty, w: 12.2, h, rectRadius: 0.05,
    fill: { color: i < 2 ? "FBF1EF" : K.lt2 }, line: { type: "none" },
    objectName: `term${i}` });
  s2.addText(t.tag, { x: 0.78, y: ty + 0.14, w: 0.95, h: 0.24, fontSize: 8, bold: true,
    color: t.col, charSpacing: 1, margin: 0, isTextBox: true });
  s2.addText(t.name, { x: 0.78, y: ty + 0.38, w: 3.1, h: 0.3, fontSize: 13, bold: true,
    color: K.dk1, margin: 0, isTextBox: true });
  s2.addText(t.eq, { x: 0.78, y: ty + 0.68, w: 3.4, h: 0.26, fontSize: 9,
    color: K.dk2, fontFace: "Courier New", margin: 0, isTextBox: true });
  s2.addText(t.detail, { x: 4.35, y: ty + 0.16, w: 7.3, h: 0.72, fontSize: 11, color: K.dk1,
    valign: "middle", margin: 0, isTextBox: true });
  s2.addText(t.w, { x: 11.75, y: ty + 0.3, w: 0.85, h: 0.42, fontSize: 18, bold: true,
    color: t.col, align: "right", valign: "middle", margin: 0, isTextBox: true });
  ty += h + 0.12;
});
s2.addText("weight", { x: 11.75, y: 1.3, w: 0.85, h: 0.2, fontSize: 9, color: K.accent2,
  align: "right", margin: 0, isTextBox: true });

s2.addShape(pres.ShapeType.roundRect, { x: 0.55, y: 6.0, w: 12.2, h: 0.78, rectRadius: 0.05,
  fill: { color: "FFFFFF" }, line: { color: K.accent5, width: 1 }, objectName: "caution" });
s2.addText([
  { text: "Caution:  ", options: { bold: true, color: K.accent5 } },
  { text: "the guards reward small, simple, rigid molecules — the opposite of a long linker. " +
          "Combined under a geometric mean they also zero the total whenever any term is " +
          "unreachable. Steering therefore uses an arithmetic mean and drops the guards for long targets.",
    options: { color: K.dk1 } },
], { x: 0.78, y: 6.12, w: 11.8, h: 0.56, fontSize: 11, valign: "middle", margin: 0,
     isTextBox: true });
s2.addNotes("The two pose terms run as a subprocess that REINVENT4 launches per step: SMILES in " +
  "on stdin, JSON scores out on stdout. That is a documented plug-in point, so REINVENT4 stays " +
  "a stock dependency with no fork to maintain.");

// =====================================================================
// Slide 3 — the result
// =====================================================================
const s3 = pres.addSlide({ masterName: "CONTENT" });
s3.addText("Case study: a bitopic rapamycin–kinase inhibitor linker", { placeholder: "title" });
s3.addText("Attachment atoms 22.7 Å apart; published analogues (RapaLink-1, RMC-5552) use PEG linkers of ~20–30 bonds",
  { x: 0.55, y: 1.0, w: 12.2, h: 0.32, fontSize: 14, color: K.dk2, italic: true,
    margin: 0, isTextBox: true });

const head = ["Configuration", "Median length", "Longest (bonds)", "Inside the 20–30 bond window"];
const data = [
  ["Sampling from the prior", "7 bonds", "22", "~1 in 64", K.accent2],
  ["Staged learning, guards active", "5 bonds", "11", "0 of 99", K.accent5],
  ["Staged learning, guards dropped", "25 bonds", "36", "456 of 463", K.accent4],
];
const cw = [4.9, 2.2, 1.6, 3.5];
const cx = [0.55, 5.45, 7.65, 9.25];

head.forEach((h, j) => s3.addText(h, { x: cx[j], y: 1.5, w: cw[j], h: 0.34, fontSize: 10,
  bold: true, color: K.accent2, charSpacing: 0.6, align: j === 0 ? "left" : "center",
  margin: j === 0 ? 0.08 : 0, isTextBox: true }));
s3.addShape(pres.ShapeType.line, { x: 0.55, y: 1.86, w: 12.2, h: 0,
  line: { color: "D5DBE0", width: 1 } });

let dy = 1.98;
data.forEach(([cfg, med, mx, win, col], i) => {
  if (i === 2) {
    s3.addShape(pres.ShapeType.roundRect, { x: 0.55, y: dy - 0.06, w: 12.2, h: 0.78,
      rectRadius: 0.05, fill: { color: "EEF4EE" }, line: { type: "none" },
      objectName: "bestRow" });
  }
  s3.addText(cfg, { x: cx[0], y: dy, w: cw[0], h: 0.66, fontSize: 13,
    bold: i === 2, color: K.dk1, valign: "middle", margin: 0.08, isTextBox: true });
  s3.addText(med, { x: cx[1], y: dy, w: cw[1], h: 0.66, fontSize: 17, bold: true, color: col,
    align: "center", valign: "middle", margin: 0, isTextBox: true });
  s3.addText(mx, { x: cx[2], y: dy, w: cw[2], h: 0.66, fontSize: 13, color: K.dk2,
    align: "center", valign: "middle", margin: 0, isTextBox: true });
  s3.addText(win, { x: cx[3], y: dy, w: cw[3], h: 0.66, fontSize: 13, bold: i === 2, color: col,
    align: "center", valign: "middle", margin: 0, isTextBox: true });
  dy += 0.82;
});

s3.addText("Why the middle row went backwards", { x: 0.55, y: 4.72, w: 12.2, h: 0.3,
  fontSize: 15, bold: true, color: K.dk1, margin: 0, isTextBox: true });
s3.addText([
  { text: "With the length and pose terms unreachable, they scored ~0 for every molecule. " +
          "The guards were the only live terms — and all three reward shorter, simpler, more " +
          "rigid linkers. The agent followed the only gradient it had, in the wrong direction.",
    options: {} },
], { x: 0.55, y: 5.05, w: 12.2, h: 0.6, fontSize: 12, color: K.dk1, margin: 0, isTextBox: true });

s3.addShape(pres.ShapeType.roundRect, { x: 0.55, y: 5.78, w: 12.2, h: 0.92, rectRadius: 0.05,
  fill: { color: K.dk2 }, line: { type: "none" }, objectName: "takeaway" });
s3.addText([
  { text: "Takeaway   ", options: { bold: true, color: "9FD4A8" } },
  { text: "A reward term that is near zero everywhere contributes no gradient; a term that " +
          "opposes the objective contributes a harmful one. Check both before adding a term — " +
          "and read the per-component columns, not just the total score.",
    options: { color: "FFFFFF" } },
], { x: 0.85, y: 5.92, w: 11.6, h: 0.64, fontSize: 12, valign: "middle", margin: 0,
     isTextBox: true });
s3.addNotes("6400 molecules were scored in the failing run; mean total score 5.7e-05, with only " +
  "63 of 6400 non-zero. The diagnosis came from the per-component columns of " +
  "staged_learning_1.csv, not from the total.");

pres.writeFile({ fileName: "reinvent4_staged_learning.pptx" }).then(async () => {
  const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");
  await applyTheme("reinvent4_staged_learning.pptx", THEME);
  console.log("written");
});
