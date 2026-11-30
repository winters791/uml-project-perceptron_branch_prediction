// Builds the UML501 deck in the same design as the UCS503 (OPS-System Tracker) deck.
// Every number comes from data.json, which is exported from results/*.csv.
// Usage: node build_presentation.js [out.pptx]
const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require("./apply_theme.js");

const D = require("./data.json");
const OUT = process.argv[2] || "UML501_Perceptron_Branch_Prediction.pptx";
const FIG = path.join(__dirname, "..", "figures");

const THEME = {
  name: "Perceptron Evergreen",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1F2A", lt1: "FFFFFF", dk2: "5A6472", lt2: "EEF3F1",
    accent1: "3B6FB6", // bimodal
    accent2: "2E9D6B", // perceptron (hero)
    accent3: "D9822B", // gshare
    accent4: "7C5CC4", // offline ML
    accent5: "C94444", // fail / limitation
    accent6: "0F3D3E", // evergreen (dominant)
    hlink: "3B6FB6", folHlink: "7C5CC4",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Perceptron Branch Prediction";
pres.author = "Udaypratap Singh, Prateek Malpani";
const C = pres.SchemeColor;
const P = { bimodal: C.accent1, perceptron: C.accent2, gshare: C.accent3, offline: C.accent4 };

const W = 13.333, M = 0.6;
const FOOT = "PERCEPTRON BRANCH PREDICTION  ·  UML501 MACHINE LEARNING  ·  GROUP 3C41";
const pct = (v) => `${v.toFixed(1)}%`;

// ---------- layouts ----------
function motifObjects(y) {
  // four tiny blocks: bimodal, perceptron, gshare, offline ML
  return [C.accent1, C.accent2, C.accent3, C.accent4].map((col, i) => ({
    rect: { x: M + i * 0.2, y, w: 0.14, h: 0.14, fill: { color: col } },
  }));
}

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  objects: [
    ...motifObjects(0.52),
    { text: { text: FOOT, options: { x: M, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: C.text2, margin: 0, charSpacing: 1 } } },
    { placeholder: { options: { name: "kicker", type: "body", x: M + 0.95, y: 0.44, w: 9, h: 0.3, fontSize: 12, bold: true, color: C.accent6, margin: 0, charSpacing: 2 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.82, w: W - 2 * M, h: 0.8, fontSize: 34, bold: true, color: C.text1, fontFace: THEME.headFontFace, margin: 0, valign: "top", align: "left" }, text: "" } },
  ],
  slideNumber: { x: W - M - 0.8, y: 7.0, w: 0.8, h: 0.3, fontSize: 10, color: C.text2, align: "right", margin: 0 },
});

pres.defineSlideMaster({
  title: "DARK",
  background: { color: HEX.accent6 },
  objects: [
    ...motifObjects(0.62),
    { placeholder: { options: { name: "kicker", type: "body", x: M + 0.95, y: 0.54, w: 10, h: 0.3, fontSize: 12, bold: true, color: "A9D8C2", margin: 0, charSpacing: 2 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: M, y: 1.4, w: 8.4, h: 1.2, fontSize: 54, bold: true, color: C.background1, fontFace: THEME.headFontFace, margin: 0, valign: "top", align: "left" }, text: "" } },
  ],
});

// ---------- helpers ----------
let objN = 0;
const nm = (s) => `${s}-${++objN}`;
function txt(slide, text, o) {
  slide.addText(text, { isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top", objectName: nm("text"), ...o });
}
function card(slide, x, y, w, h, fill, extra = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill, ...(extra.transparency != null ? { transparency: extra.transparency } : {}) }, line: extra.line || { type: "none" }, objectName: nm("card") });
}
function chip(slide, x, y, s, fill, label, fontSize = 14, fontColor = C.background1) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: s, h: s, rectRadius: 0.06, fill: { color: fill }, line: { type: "none" }, objectName: nm("chip") });
  if (label != null) txt(slide, String(label), { x, y, w: s, h: s, align: "center", valign: "middle", fontSize, bold: true, color: fontColor });
}
function arrow(slide, x1, y1, x2, y2, color = C.text2) {
  const flipH = x2 < x1, flipV = y2 < y1;
  slide.addShape(pres.shapes.LINE, {
    x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001,
    flipH, flipV, line: { color, width: 1.5, endArrowType: "triangle" }, objectName: nm("arrow"),
  });
}
function content(section, kicker, title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(kicker, { placeholder: "kicker" });
  s.addText(title, { placeholder: "title" });
  return s;
}
const label = (slide, t, x, y, w, color = C.text2) =>
  txt(slide, t, { x, y, w, h: 0.28, fontSize: 11, bold: true, color, charSpacing: 2 });
function stat(slide, x, y, w, big, small, color = C.accent6, bigSize = 40) {
  txt(slide, big, { x, y, w, h: 0.7, fontSize: bigSize, bold: true, color, fontFace: THEME.headFontFace, valign: "bottom" });
  txt(slide, small, { x, y: y + 0.75, w, h: 0.6, fontSize: 12, color: C.text2 });
}
// chart styling shared by every chart, so labels look the same deck-wide
const AXIS = {
  catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: HEX.dk1,
  valGridLine: { color: "E3E7EA", size: 0.75 }, catGridLine: { style: "none" },
  titleColor: HEX.dk1, titleFontSize: 13, legendFontSize: 12, legendColor: HEX.dk1,
  valAxisTitleFontFace: "+mn-lt", catAxisTitleFontFace: "+mn-lt", valAxisTitleColor: HEX.dk2, catAxisTitleColor: HEX.dk2,
  valAxisTitleFontSize: 11, catAxisTitleFontSize: 11,
};
const TRACES = ["int_26", "int_23", "int_0", "int_1", "int_21"]; // easy -> hard
const tage = Object.fromEntries(D.eda.map((r) => [r.trace.replace("_trace", ""), r.tage_mpki]));

// =====================================================================
// 1. TITLE
// =====================================================================
pres.addSection({ title: "Opening" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Opening" });
  s.addText("UML501 MACHINE LEARNING  ·  END-SEMESTER EVALUATION", { placeholder: "kicker" });
  s.addText("Perceptron Branch Prediction", { placeholder: "title" });
  txt(s, "Teaching a CPU to guess its own branches, one perceptron at a time", { x: M, y: 3.25, w: 8, h: 0.5, fontSize: 20, color: "A9D8C2", fontFace: THEME.headFontFace, italic: true });
  txt(s, "A from-scratch perceptron predictor on real CBP2025 program traces, compared with classic hardware predictors and eleven offline machine-learning models.",
    { x: M, y: 3.9, w: 7.6, h: 0.9, fontSize: 16, color: C.background1 });
  txt(s, "Udaypratap Singh  ·  1024030698\nPrateek Malpani  ·  1024030340", { x: M, y: 5.15, w: 8, h: 0.7, fontSize: 16, bold: true, color: C.background1 });
  txt(s, "Group 3C41  ·  BE Third Year, CoE  ·  Submitted to Mrs. Reeta\nThapar Institute of Engineering and Technology, Patiala  ·  November 2026",
    { x: M, y: 6.0, w: 8.4, h: 0.65, fontSize: 12, color: "C9DDD6" });

  // the perceptron: eight +/-1 history inputs -> weighted sum -> prediction
  const hist = [1, -1, 1, 1, -1, 1, -1, 1];
  const ix = 9.35, iy = 1.35, gap = 0.52, s0 = 0.4;
  txt(s, "HISTORY  x", { x: ix - 0.2, y: iy - 0.45, w: 1.6, h: 0.3, fontSize: 11, bold: true, color: "A9D8C2", charSpacing: 2 });
  const sx = 11.45, sy = iy + 3.5 * gap + s0 / 2;
  hist.forEach((v, i) => {
    const y = iy + i * gap;
    chip(s, ix, y, s0, v > 0 ? C.accent2 : C.accent5, v > 0 ? "+1" : "−1", 12);
    arrow(s, ix + s0 + 0.05, y + s0 / 2, sx - 0.38, sy, "A9D8C2");
  });
  s.addShape(pres.shapes.OVAL, { x: sx - 0.38, y: sy - 0.38, w: 0.76, h: 0.76, fill: { color: C.background1 }, line: { type: "none" }, objectName: nm("sum") });
  txt(s, "Σ wx", { x: sx - 0.38, y: sy - 0.38, w: 0.76, h: 0.76, align: "center", valign: "middle", fontSize: 15, bold: true, color: C.accent6 });
  arrow(s, sx + 0.42, sy, sx + 0.85, sy, "A9D8C2");
  txt(s, "y ≥ 0\nTAKEN", { x: sx + 0.88, y: sy - 0.35, w: 0.9, h: 0.7, fontSize: 12, bold: true, color: C.background1, valign: "middle" });
  txt(s, "weights w are 8-bit integers,\nlearned online from every outcome", { x: ix - 0.2, y: iy + 8 * gap + 0.05, w: 3.8, h: 0.6, fontSize: 12, color: "C9DDD6" });
  s.addNotes("Introduce the project: branch prediction treated as an online binary classification problem, solved with the perceptron of Jiménez and Lin (HPCA 2001), re-implemented from scratch and evaluated on CBP2025 int traces.");
}

// =====================================================================
// 2. PROBLEM
// =====================================================================
pres.addSection({ title: "Problem and background" });
{
  const s = content("Problem and background", "02   THE PROBLEM", "The CPU must guess before it knows the answer");
  label(s, "WHY THE PROCESSOR HAS TO GUESS", M, 1.9, 6.5);
  const rows = [
    ["Pipelined like an assembly line", "15–20 instructions are in flight behind the one executing, so the next one must be known early."],
    ["The condition is not ready yet", "At an if or a loop test, the outcome is computed only several cycles later."],
    ["A wrong guess is expensive", "All work on the wrong path is thrown away: about 15–20 cycles lost every time."],
  ];
  rows.forEach(([h, d], i) => {
    const y = 2.35 + i * 1.05;
    chip(s, M, y, 0.42, C.accent6, i + 1, 14);
    txt(s, h, { x: M + 0.65, y: y - 0.02, w: 5.9, h: 0.35, fontSize: 17, bold: true });
    txt(s, d, { x: M + 0.65, y: y + 0.36, w: 5.9, h: 0.6, fontSize: 14, color: C.text2 });
  });

  card(s, 7.45, 1.9, 5.28, 4.75, C.accent6);
  label(s, "SO IT IS A CLASSIFICATION PROBLEM", 7.8, 2.15, 4.6, "A9D8C2");
  const kv = [
    ["Label", "taken (1) or not taken (0)"],
    ["Features", "branch address + outcomes of the last h branches"],
    ["Learning", "online, from every outcome; no training phase"],
    ["Budget", "a few KB of memory, an answer in under a cycle"],
  ];
  kv.forEach(([k, v], i) => {
    const y = 2.65 + i * 0.92;
    txt(s, k, { x: 7.8, y, w: 1.4, h: 0.35, fontSize: 15, bold: true, color: "A9D8C2" });
    txt(s, v, { x: 9.2, y, w: 3.3, h: 0.8, fontSize: 15, color: C.background1 });
  });
  txt(s, "Positive class = taken. Every predictor in this project is a binary classifier scored with a confusion matrix.",
    { x: 7.8, y: 6.0, w: 4.7, h: 0.5, fontSize: 12, italic: true, color: "C9DDD6" });
  s.addNotes("Use the assembly-line analogy. The key reframing: features are the history of recent outcomes, the label is taken/not-taken, and the model must learn online under a tiny memory budget.");
}

// =====================================================================
// 3. LITERATURE
// =====================================================================
{
  const s = content("Problem and background", "03   LITERATURE SURVEY", "From 2-bit counters to neural predictors");
  const lit = [
    ["1981", "Smith", "2-bit counter per branch (bimodal)", "No context", C.accent1],
    ["1991", "Yeh & Patt", "Two-level: history indexes counters", "Table doubles per history bit", C.accent1],
    ["1993", "McFarling", "gshare: address XOR history", "Exponential cost, aliasing", C.accent3],
    ["2001", "Jiménez & Lin", "One perceptron per branch; cost linear in h", "Only linearly separable", C.accent2],
    ["2006", "Seznec", "TAGE / TAGE-SC-L, tagged multi-length tables", "Complex; state of the art", C.accent6],
    ["2020", "BranchNet", "Offline CNNs for hard branches", "Trained offline per program", C.accent4],
  ];
  const cw = 1.87, gap = 0.15, y0 = 2.0;
  lit.forEach(([yr, who, idea, lim, col], i) => {
    const x = M + i * (cw + gap);
    const hero = who === "Jiménez & Lin";
    chip(s, x, y0 + 0.28, 0.28, col, null);
    txt(s, yr, { x: x + 0.38, y: y0 + 0.2, w: 1.4, h: 0.45, fontSize: 20, bold: true, color: col, fontFace: THEME.headFontFace });
    card(s, x, y0 + 0.85, cw, 3.4, hero ? "E3F2EA" : C.background2);
    txt(s, who, { x: x + 0.18, y: y0 + 1.05, w: cw - 0.3, h: 0.4, fontSize: 16, bold: true });
    txt(s, idea, { x: x + 0.18, y: y0 + 1.5, w: cw - 0.3, h: 1.4, fontSize: 14 });
    label(s, "LIMITATION", x + 0.18, y0 + 3.0, cw - 0.3, C.accent5);
    txt(s, lim, { x: x + 0.18, y: y0 + 3.32, w: cw - 0.3, h: 0.9, fontSize: 13, color: C.text2 });
  });
  txt(s, "This project re-implements Jiménez & Lin (green). Their paper reported a 10.1% lower misprediction rate than gshare at 4 KB on SPEC 2000; AMD's Zen cores use a hashed perceptron today.",
    { x: M, y: 6.55, w: W - 2 * M, h: 0.35, fontSize: 12, italic: true, color: C.text2 });
  s.addNotes("Walk left to right. Counters learn bias, two-level and gshare learn patterns but double in size per history bit, the perceptron makes cost linear in history, TAGE is the state of the art, and recent work trains deep models offline for the hardest branches.");
}

// =====================================================================
// 4. GAP AND OBJECTIVES
// =====================================================================
{
  const s = content("Problem and background", "04   RESEARCH GAP AND OBJECTIVES", "What is missing, and what we set out to do");
  label(s, "RESEARCH GAP", M, 1.9, 6.5);
  const gaps = [
    ["No re-evaluation on CBP2025", "The perceptron was tested on SPEC2000 in 2001, not on the 2025 traces."],
    ["Online vs offline rarely compared", "Few compare an 8-bit online perceptron with sklearn on the same data."],
    ["XOR argued, not measured", "How often real hard branches are non-linear is rarely checked."],
    ["Difficulty not used as a variable", "Does the perceptron help more on hard programs?"],
    ["No unsupervised view of branches", "Are there branch 'types' shared across programs?"],
  ];
  gaps.forEach(([h, d], i) => {
    const y = 2.3 + i * 0.86;
    chip(s, M, y + 0.04, 0.34, C.accent5, "?", 13);
    txt(s, h, { x: M + 0.55, y, w: 6.0, h: 0.32, fontSize: 15, bold: true });
    txt(s, d, { x: M + 0.55, y: y + 0.33, w: 6.0, h: 0.45, fontSize: 13, color: C.text2 });
  });

  card(s, 7.45, 1.9, 5.28, 4.75, C.accent6);
  label(s, "OBJECTIVES", 7.8, 2.15, 4.6, "A9D8C2");
  const obj = [
    "Tested parser and simulator for CBP2025 branches",
    "Four predictors from scratch, full metrics",
    "Replicate the budget curve; vary h and θ",
    "Compare with 11 offline models, time-ordered split",
    "Show the XOR limit on synthetic and real branches",
    "Cluster branches; regress misprediction on hardware",
  ];
  obj.forEach((t, i) => {
    const y = 2.6 + i * 0.66;
    chip(s, 7.8, y, 0.36, [C.accent1, C.accent2, C.accent3, C.accent4, C.accent5, C.accent2][i], i + 1, 12);
    txt(s, t, { x: 8.35, y: y - 0.02, w: 4.2, h: 0.5, fontSize: 14, color: C.background1, valign: "middle" });
  });
  s.addNotes("Five gaps, six objectives; each objective maps to one result slide later.");
}

// =====================================================================
// 5. DATA
// =====================================================================
pres.addSection({ title: "Methodology" });
{
  const s = content("Methodology", "05   DATA", "Five int traces, chosen by difficulty");
  s.addChart(pres.charts.BAR, [{ name: "TAGE-SC-L MPKI", labels: TRACES, values: TRACES.map((t) => tage[t]) }], {
    x: M, y: 1.85, w: 6.2, h: 4.2, barDir: "col", chartColors: [HEX.accent6], showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0.0", showLegend: false, showTitle: true, title: "Difficulty: reference TAGE-SC-L mispredictions per 1000 instructions",
    valAxisHidden: true, barGapWidthPct: 60, ...AXIS, valGridLine: { style: "none" }, objectName: nm("chart"),
  });
  txt(s, "Source: CBP2025 reference_results_training_set.csv (values checked).", { x: M, y: 6.15, w: 6.2, h: 0.3, fontSize: 11, color: C.text2 });

  label(s, "FROM 78 GB TO A LAPTOP-SIZED DATASET", 7.3, 1.9, 5.4);
  const funnel = [["78 GB", "full CBP2025 training set"], ["4.7 GB", "int category only, 37 traces"], ["5", "traces from easy (1.24) to hardest (24.77)"], ["20 M", "instructions kept per trace"]];
  funnel.forEach(([big, small], i) => {
    const y = 2.3 + i * 0.62;
    txt(s, big, { x: 7.3, y, w: 1.4, h: 0.5, fontSize: 22, bold: true, color: C.accent6, fontFace: THEME.headFontFace, valign: "middle" });
    txt(s, small, { x: 8.8, y, w: 3.9, h: 0.5, fontSize: 14, color: C.text2, valign: "middle" });
  });
  label(s, "ATTRIBUTES KEPT, AND WHY", 7.3, 4.85, 5.4);
  const attrs = [["pc", "which branch: picks the counter / weight row"], ["taken", "the label, and later the history features"], ["instr_idx", "for MPKI and the warm-up split"]];
  attrs.forEach(([k, v], i) => {
    const y = 5.2 + i * 0.45;
    card(s, 7.3, y, 1.3, 0.36, C.background2);
    txt(s, k, { x: 7.3, y, w: 1.3, h: 0.36, fontSize: 13, bold: true, fontFace: "Courier New", align: "center", valign: "middle", color: C.accent6 });
    txt(s, v, { x: 8.8, y, w: 3.9, h: 0.36, fontSize: 13, color: C.text1, valign: "middle" });
  });
  s.addNotes("Integer programs are the classic hard case. TAGE-SC-L MPKI from the organisers is used as a difficulty score. Everything else in the trace (register values, memory addresses) is dropped because the predictors only see branch-outcome history.");
}

// =====================================================================
// 6. PIPELINE
// =====================================================================
{
  const s = content("Methodology", "06   METHOD", "Six stages, each one a script that feeds the next");
  const steps = [
    ["Parse", "parse_trace.py", "Numba decoder, keeps conditional branches", C.accent6],
    ["Simulate", "sim.py", "predict → compare → update, once per branch", C.accent1],
    ["Sweep", "sweep.py", "1,230 runs over h, N and θ", C.accent3],
    ["Offline ML", "offline.py", "11 models on the 20 hardest branches", C.accent4],
    ["Cluster", "cluster.py", "Ward + DBSCAN on 537 branches", C.accent2],
    ["Regress", "regress.py", "misprediction ~ budget + history", C.accent5],
  ];
  const cw = 1.78, gap = 0.29, y0 = 1.95;
  steps.forEach(([h, f, d, col], i) => {
    const x = M + i * (cw + gap);
    card(s, x, y0, cw, 2.1, C.background2);
    chip(s, x + 0.18, y0 + 0.18, 0.36, col, i + 1, 12);
    txt(s, h, { x: x + 0.18, y: y0 + 0.65, w: cw - 0.3, h: 0.35, fontSize: 16, bold: true });
    txt(s, f, { x: x + 0.18, y: y0 + 1.0, w: cw - 0.3, h: 0.3, fontSize: 11, fontFace: "Courier New", color: C.accent6 });
    txt(s, d, { x: x + 0.18, y: y0 + 1.33, w: cw - 0.3, h: 0.7, fontSize: 12, color: C.text2 });
    if (i < steps.length - 1) arrow(s, x + cw + 0.03, y0 + 1.05, x + cw + gap - 0.03, y0 + 1.05);
  });
  const rules = [
    ["Warm-up", "Only the second half of each trace is scored; the first half is for learning (CBP convention)."],
    ["Metrics", "Confusion matrix, accuracy, precision, recall, F1, specificity, and MPKI = mispredictions per 1000 instructions."],
    ["Time-ordered split", "Offline models train on the first 70% of executions and test on the last 30%. A random split would leak the future."],
  ];
  const rw = (W - 2 * M - 2 * 0.3) / 3;
  rules.forEach(([h, d], i) => {
    const x = M + i * (rw + 0.3);
    card(s, x, 4.45, rw, 2.15, i === 2 ? C.accent6 : "E3F2EA");
    txt(s, h, { x: x + 0.25, y: 4.65, w: rw - 0.5, h: 0.35, fontSize: 17, bold: true, color: i === 2 ? C.background1 : C.text1 });
    txt(s, d, { x: x + 0.25, y: 5.1, w: rw - 0.5, h: 1.4, fontSize: 14, color: i === 2 ? "C9DDD6" : C.text2 });
  });
  s.addNotes("make all rebuilds every stage. The parser is cross-checked against a pure-Python reference and 11 unit tests cover the predictors.");
}

// =====================================================================
// 7. THE PERCEPTRON
// =====================================================================
{
  const s = content("Methodology", "07   THE PERCEPTRON PREDICTOR", "A weighted vote of past branches");
  label(s, "THE ALGORITHM", M, 1.9, 6);
  const eq = [
    ["Index", "i = (pc >> 2) mod N"],
    ["Output", "y = W[i,0] + Σ W[i,j]·x[j]"],
    ["Predict", "taken if y ≥ 0      (x[j] = ±1)"],
    ["Train if", "wrong, or |y| ≤ θ   (θ = ⌊1.93h + 14⌋)"],
    ["Update", "W[i,j] ← clip(W[i,j] + t·x[j])"],
    ["Budget", "N·(h+1)·8 bits, linear in h"],
  ];
  eq.forEach(([k, v], i) => {
    const y = 2.3 + i * 0.66;
    card(s, M, y, 6.3, 0.54, C.background2);
    txt(s, k, { x: M + 0.2, y, w: 1.2, h: 0.54, fontSize: 14, bold: true, color: C.accent6, valign: "middle" });
    txt(s, v, { x: M + 1.45, y, w: 4.75, h: 0.54, fontSize: 14, fontFace: "Courier New", valign: "middle" });
  });

  card(s, 7.3, 1.9, 5.43, 4.75, C.accent6);
  label(s, "WORKED EXAMPLE  (h = 2)", 7.65, 2.15, 4.8, "A9D8C2");
  const row = (y, name, vals, col) => {
    txt(s, name, { x: 7.65, y, w: 1.0, h: 0.5, fontSize: 15, bold: true, color: "A9D8C2", valign: "middle" });
    vals.forEach((v, j) => chip(s, 8.7 + j * 0.65, y, 0.5, col(v), v, 14));
  };
  row(2.65, "W", ["1", "2", "−3"], () => C.accent1);
  row(3.3, "x", ["1", "+1", "−1"], (v) => (v === "−1" ? C.accent5 : C.accent2));
  txt(s, "y = 1 + 2·1 + (−3)(−1) = 6  →  predict TAKEN", { x: 7.65, y: 4.0, w: 4.9, h: 0.4, fontSize: 15, color: C.background1, bold: true });
  txt(s, "Actual: not taken (t = −1). Wrong, so update W ← W + t·x:", { x: 7.65, y: 4.55, w: 4.9, h: 0.6, fontSize: 14, color: "C9DDD6" });
  row(5.2, "W′", ["0", "1", "−2"], () => C.accent2);
  txt(s, "The sum moves toward the correct side.", { x: 7.65, y: 5.95, w: 4.9, h: 0.4, fontSize: 13, italic: true, color: "C9DDD6" });
  s.addNotes("The ±1 encoding lets a not-taken outcome push the sum down. The margin θ keeps training while the perceptron is right but unsure, which builds a margin like in an SVM.");
}

// =====================================================================
// 8. BASELINES
// =====================================================================
pres.addSection({ title: "Results" });
{
  const s = content("Results", "08   BASELINES AT ABOUT 4 KB", "The perceptron wins on all five traces");
  const B = D.baselines;
  s.addChart(pres.charts.BAR, [
    { name: "bimodal", labels: TRACES, values: TRACES.map((t) => B.bimodal[t]) },
    { name: "gshare", labels: TRACES, values: TRACES.map((t) => B.gshare[t]) },
    { name: "perceptron", labels: TRACES, values: TRACES.map((t) => B.perceptron[t]) },
  ], {
    x: M, y: 1.85, w: 7.8, h: 4.75, barDir: "col", chartColors: [HEX.accent1, HEX.accent3, HEX.accent2],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 10,
    showLegend: true, legendPos: "t", showTitle: true, title: "Misprediction rate (%), traces from easy to hard",
    valAxisMinVal: 0, valAxisLabelFormatCode: "0", barGapWidthPct: 45, ...AXIS, objectName: nm("chart"),
  });
  const n = TRACES.filter((t) => B.perceptron[t] < Math.min(B.bimodal[t], B.gshare[t])).length;
  stat(s, 8.85, 1.85, 3.9, `${n} / 5`, "traces where the perceptron beats both bimodal and gshare", C.accent2);
  stat(s, 8.85, 3.45, 3.9, pct(B.always_taken.int_21), "always-taken on int_21: only 30% of its branches are taken", C.accent5);
  card(s, 8.85, 5.0, 3.88, 1.6, C.accent6);
  label(s, "HONEST SURPRISE", 9.1, 5.15, 3.4, "A9D8C2");
  txt(s, `On int_21, gshare (${pct(B.gshare.int_21)}) is worse than bimodal (${pct(B.bimodal.int_21)}). Likely cause, not tested: its hard branches depend on data, not history.`,
    { x: 9.1, y: 5.45, w: 3.4, h: 1.1, fontSize: 12, color: C.background1 });
  s.addNotes("Bimodal and gshare use 4 KB; perceptron N=256, h=16 uses 4.25 KB. As a classifier on int_21 the perceptron reaches precision 0.830, recall 0.775, F1 0.802.");
}

// =====================================================================
// 9. BUDGET
// =====================================================================
{
  const s = content("Results", "09   MISPREDICTION VS HARDWARE BUDGET", "Same accuracy for a fraction of the memory");
  const labels = D.budgets.map((b) => `${b} KB`);
  s.addChart(pres.charts.LINE, [
    { name: "bimodal", labels, values: D.budget.bimodal },
    { name: "gshare", labels, values: D.budget.gshare },
    { name: "perceptron", labels, values: D.budget.perceptron },
  ], {
    x: M, y: 1.85, w: 7.8, h: 4.75, chartColors: [HEX.accent1, HEX.accent3, HEX.accent2], lineSize: 3, lineDataSymbolSize: 7,
    showLegend: true, legendPos: "t", showTitle: true, title: "Best configuration under each budget, mean misprediction (%) over five traces",
    valAxisMinVal: 5, valAxisMaxVal: 11, valAxisLabelFormatCode: "0", catAxisTitle: "hardware budget", showCatAxisTitle: true, ...AXIS, objectName: nm("chart"),
  });
  const at4 = D.budgets.indexOf(4);
  label(s, "AT 4 KB", 8.85, 1.9, 3.9);
  [["perceptron", C.accent2], ["gshare", C.accent3], ["bimodal", C.accent1]].forEach(([k, col], i) => {
    const y = 2.25 + i * 0.62;
    txt(s, pct(D.budget[k][at4]), { x: 8.85, y, w: 1.6, h: 0.55, fontSize: 28, bold: true, color: col, fontFace: THEME.headFontFace, valign: "middle" });
    txt(s, k, { x: 10.5, y, w: 2.2, h: 0.55, fontSize: 15, color: C.text2, valign: "middle" });
  });
  card(s, 8.85, 4.35, 3.88, 2.25, C.accent6);
  txt(s, "0.8 KB ≈ 4 KB", { x: 9.1, y: 4.55, w: 3.4, h: 0.6, fontSize: 28, bold: true, color: C.background1, fontFace: THEME.headFontFace });
  txt(s, `A perceptron in 0.8 KB (${pct(D.budget.perceptron[D.budgets.indexOf(1)])}) matches gshare in 4 KB (${pct(D.budget.gshare[at4])}). Bimodal plateaus: it ignores history.`,
    { x: 9.1, y: 5.25, w: 3.4, h: 1.2, fontSize: 13, color: "C9DDD6" });
  s.addNotes("This replicates the central figure of Jiménez and Lin. The perceptron's cost grows linearly with history length, so at the same budget it can look much further back than gshare.");
}

// =====================================================================
// 10. HISTORY AND THETA
// =====================================================================
{
  const s = content("Results", "10   HISTORY LENGTH AND THE MARGIN θ", "Longer history helps until the table runs out of rows");
  const hl = D.hist16.map(([h]) => `h=${h}`);
  const h4 = Object.fromEntries(D.hist4);
  s.addChart(pres.charts.LINE, [
    { name: "budget ≤ 16 KB", labels: hl, values: D.hist16.map(([, v]) => v) },
    { name: "budget ≤ 4 KB", labels: hl, values: D.hist16.map(([h]) => (h in h4 ? h4[h] : null)) },
  ], {
    x: M, y: 1.85, w: 7.3, h: 4.75, chartColors: [HEX.accent2, HEX.accent6], lineSize: 3, lineDataSymbolSize: 7,
    showLegend: true, legendPos: "t", showTitle: true, title: "Perceptron misprediction (%) vs history length h, θ as in the paper",
    valAxisMinVal: 6, valAxisMaxVal: 8.5, valAxisLabelFormatCode: "0.0", ...AXIS, objectName: nm("chart"),
  });
  const best = D.hist16.reduce((a, b) => (b[1] < a[1] ? b : a));
  stat(s, 8.4, 1.85, 4.3, `h = ${best[0]}`, `best history at 16 KB (${pct(best[1])}); h = 64 is worse again (${pct(D.hist16[D.hist16.length - 1][1])}) because too few rows are left`, C.accent2);
  label(s, "THE MARGIN θ", 8.4, 3.75, 4.3);
  card(s, 8.4, 4.1, 2.05, 2.5, C.background2);
  txt(s, "×0.5 to ×2", { x: 8.6, y: 4.25, w: 1.75, h: 0.45, fontSize: 20, bold: true, color: C.accent6, fontFace: THEME.headFontFace });
  txt(s, "the paper's θ is best, but only by ~0.1 point (6.74% vs 6.85%)", { x: 8.6, y: 4.8, w: 1.75, h: 1.7, fontSize: 12, color: C.text2 });
  card(s, 10.65, 4.1, 2.08, 2.5, C.accent6);
  txt(s, "θ = 0", { x: 10.85, y: 4.25, w: 1.75, h: 0.45, fontSize: 20, bold: true, color: C.background1, fontFace: THEME.headFontFace });
  txt(s, "int_26: 5.1% → 6.8%\nint_21: 11.6% → 13.9%\nno margin, so noise flips it", { x: 10.85, y: 4.8, w: 1.8, h: 1.7, fontSize: 12, color: "C9DDD6" });
  s.addNotes("θ multiplier result at N=512, h=16. The θ=0 numbers were measured at N=256, h=16 (see docs/LEARN.md).");
}

// =====================================================================
// 11. XOR AND WEIGHTS
// =====================================================================
{
  const s = content("Results", "11   LINEAR SEPARABILITY", "XOR defeats the perceptron, but rarely matters");
  label(s, "SYNTHETIC TEST: C = A XOR B", M, 1.9, 6);
  const xr = Object.fromEntries(D.xor.map((r) => [r.predictor, r.acc_on_C]));
  const names = [["gshare_h8", "gshare"], ["bimodal", "bimodal"], ["perceptron_h32", "perceptron h=32"], ["perceptron_h8", "perceptron h=8"]];
  s.addChart(pres.charts.BAR, [{ name: "accuracy on C", labels: names.map((n) => n[1]), values: names.map((n) => xr[n[0]]) }], {
    x: M, y: 2.2, w: 6.1, h: 3.4, barDir: "bar", chartColors: [HEX.accent3, HEX.accent1, HEX.accent2, HEX.accent2],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", showLegend: false, showTitle: false,
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisHidden: true, valGridLine: { style: "none" }, barGapWidthPct: 50, ...AXIS, valGridLine: { style: "none" }, objectName: nm("chart"),
  });
  txt(s, "Accuracy on the XOR branch. 0.50 is a coin flip: no straight line separates (T,T),(N,N) from (T,N),(N,T). gshare simply keeps one counter per pattern.",
    { x: M, y: 5.75, w: 6.1, h: 0.9, fontSize: 13, color: C.text2 });

  label(s, "WHAT THE WEIGHTS LOOK AT  (|W| BY HISTORY POSITION)", 7.1, 1.9, 5.7);
  s.addImage({ path: path.join(FIG, "weight_heatmap.png"), x: 7.1, y: 2.2, w: 5.63, h: 2.82, altText: "Heatmap of absolute perceptron weights by history position for the ten most executed branches of int_0 and int_21", objectName: nm("image") });
  card(s, 7.1, 5.2, 5.63, 1.3, C.accent6);
  txt(s, "4.7 pts", { x: 7.35, y: 5.35, w: 1.7, h: 0.6, fontSize: 26, bold: true, color: C.background1, fontFace: THEME.headFontFace });
  txt(s, "largest gap between best linear and best non-linear model on the 20 hardest real branches; its key bits look additive, not XOR.",
    { x: 9.0, y: 5.35, w: 3.55, h: 1.2, fontSize: 12, color: "C9DDD6" });
  s.addNotes("int_0 weights concentrate on the first few positions; int_21 spreads weight far back. No real XOR-like branch was found.");
}

// =====================================================================
// 12. OFFLINE ML
// =====================================================================
{
  const s = content("Results", "12   OFFLINE MACHINE LEARNING", "Offline ML barely beats the online perceptron");
  const NAMES = { LogisticRegression: "Logistic regression", LinearSVC: "Linear SVC", BernoulliNB: "Bernoulli NB", DecisionTree: "Decision tree", RandomForest: "Random forest" };
  const off = D.offline.map(([m, a, f]) => [NAMES[m] || m, a, f]);
  const colors = off.map(([m]) => (m === "Perceptron (online)" ? HEX.accent2 : m === "Majority class" ? "B7BEC4" : HEX.accent4));
  s.addChart(pres.charts.BAR, [{ name: "F1", labels: off.map((r) => r[0]), values: off.map((r) => r[2]) }], {
    x: M, y: 1.85, w: 7.6, h: 4.8, barDir: "bar", chartColors: colors, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
    showLegend: false, showTitle: true, title: "Mean F1 over the 20 hardest branches (time-ordered test split)",
    valAxisMinVal: 0, valAxisMaxVal: 0.75, valAxisHidden: true, barGapWidthPct: 35, catAxisLabelFontSize: 11, ...AXIS, valGridLine: { style: "none" }, objectName: nm("chart"),
  });
  const get = (m) => off.find((r) => r[0] === m);
  const xg = get("XGBoost"), pe = get("Perceptron (online)");
  stat(s, 8.6, 1.85, 4.1, `${xg[2].toFixed(3)} vs ${pe[2].toFixed(3)}`, "F1: best offline model (XGBoost) vs the online perceptron", C.accent4, 32);
  stat(s, 8.6, 3.35, 4.1, `${xg[1].toFixed(3)} vs ${pe[1].toFixed(3)}`, "accuracy: a gap of only 0.4 points", C.accent2, 32);
  card(s, 8.6, 4.85, 4.13, 1.8, C.accent6);
  label(s, "WHY SO CLOSE", 8.85, 5.0, 3.7, "A9D8C2");
  txt(s, "The online perceptron keeps learning during the test period. These hardest branches depend on data values, so no history-only model gets far.",
    { x: 8.85, y: 5.3, w: 3.7, h: 1.3, fontSize: 12, color: C.background1 });
  s.addNotes("Features: the last 32 global outcomes. TimeSeriesSplit(5) cross-validation and GridSearchCV tuned logistic regression, kNN and the decision tree. Offline models are an upper bound, not hardware designs.");
}

// =====================================================================
// 13. CLUSTERING AND REGRESSION
// =====================================================================
{
  const s = content("Results", "13   CLUSTERING AND REGRESSION", "Branch types are universal; programs differ");
  label(s, "537 STATIC BRANCHES, STANDARDISED BEHAVIOUR FEATURES", M, 1.9, 7);
  const cl = [
    ["456", "Biased / easy", "flip rate 0.03, bimodal miss 2.1%", "Ward", C.accent1],
    ["81", "Switching / hard", "flip rate 0.40; miss 33% → 24% → 21.5%", "Ward", C.accent5],
    ["10", "History-correlated", "bimodal 30.7%, but gshare 1.8%, perceptron 2.0%", "DBSCAN", C.accent2],
  ];
  cl.forEach(([n, h, d, m, col], i) => {
    const y = 2.3 + i * 1.12;
    card(s, M, y, 6.6, 0.98, C.background2);
    txt(s, n, { x: M + 0.2, y, w: 1.1, h: 0.98, fontSize: 30, bold: true, color: col, fontFace: THEME.headFontFace, valign: "middle" });
    txt(s, h, { x: M + 1.4, y: y + 0.12, w: 3.6, h: 0.35, fontSize: 16, bold: true });
    txt(s, d, { x: M + 1.4, y: y + 0.5, w: 4.2, h: 0.4, fontSize: 12, color: C.text2 });
    txt(s, m, { x: M + 5.5, y: y + 0.12, w: 0.95, h: 0.3, fontSize: 11, bold: true, color: col, align: "right" });
  });
  txt(s, "Silhouette: Ward k = 2 → 0.578; DBSCAN (eps 1.62 from the k-distance elbow, 13 noise points) → 0.535. Both Ward clusters contain branches from every trace.",
    { x: M, y: 5.75, w: 6.6, h: 0.85, fontSize: 12, color: C.text2 });

  s.addChart(pres.charts.BAR, [{ name: "held-out R²", labels: ["log2 N + h", "+ squares", "+ TAGE MPKI", "+ trace dummies"], values: D.r2 }], {
    x: 7.55, y: 1.85, w: 5.18, h: 4.75, barDir: "col", chartColors: ["B7BEC4", "B7BEC4", HEX.accent6, HEX.accent6],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", showLegend: false, showTitle: true,
    title: "Regression of perceptron misprediction: held-out R²", valAxisMinVal: 0, valAxisMaxVal: 1.1, valAxisHidden: true,
    catAxisLabelFontSize: 11, barGapWidthPct: 40, ...AXIS, valGridLine: { style: "none" }, objectName: nm("chart"),
  });
  s.addNotes("The trace name was a label, not a feature, so clusters crossing traces is a real finding. Budget and history alone explain almost none of the variance; knowing the program explains almost all of it.");
}

// =====================================================================
// 14. DEPLOYMENT AND LIMITATIONS
// =====================================================================
{
  const s = content("Results", "14   DEPLOYMENT AND LIMITATIONS", "A reproducible simulation, with its limits stated");
  card(s, M, 1.9, 5.9, 4.75, C.accent6);
  label(s, "HOW IT RUNS", M + 0.3, 2.15, 5.3, "A9D8C2");
  txt(s, "Not deployed as a service: a predictor is ultimately hardware inside a CPU. Instead every result can be rebuilt with one command.",
    { x: M + 0.3, y: 2.5, w: 5.3, h: 0.9, fontSize: 14, color: C.background1 });
  const cmds = [["make all", "rebuilds every result and figure"], ["02_results.ipynb", "redraws every figure in about 4 s"], ["pytest tests", "11 predictor tests, all passing"]];
  cmds.forEach(([c, d], i) => {
    const y = 3.6 + i * 0.95;
    card(s, M + 0.3, y, 2.2, 0.45, C.background1, { transparency: 88 });
    txt(s, c, { x: M + 0.3, y, w: 2.2, h: 0.45, fontSize: 13, bold: true, fontFace: "Courier New", align: "center", valign: "middle", color: C.background1 });
    txt(s, d, { x: M + 2.7, y, w: 2.9, h: 0.45, fontSize: 13, color: "C9DDD6", valign: "middle" });
  });

  label(s, "LIMITATIONS", 6.85, 1.9, 5.9);
  const lims = [
    ["Integer workloads only", "5 of 37 int traces; no fp, media or web"],
    ["Truncated traces", "20M instructions, so MPKI is not comparable with TAGE"],
    ["History only", "no path history, data values or indirect branches"],
    ["Small n", "5 traces cannot establish trends statistically"],
    ["Offline ≠ hardware", "forests and MLPs need floats, memory and time"],
  ];
  lims.forEach(([h, d], i) => {
    const y = 2.3 + i * 0.86;
    chip(s, 6.85, y + 0.04, 0.34, C.accent5, "!", 13);
    txt(s, h, { x: 7.4, y, w: 5.3, h: 0.32, fontSize: 15, bold: true });
    txt(s, d, { x: 7.4, y: y + 0.33, w: 5.3, h: 0.45, fontSize: 13, color: C.text2 });
  });
  s.addNotes("The perceptron itself is hardware-realistic: 8-bit integer weights, add-only update, a few KB.");
}

// =====================================================================
// 15. CLOSE
// =====================================================================
pres.addSection({ title: "Close" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Close" });
  s.addText("15   CONCLUSION", { placeholder: "kicker" });
  s.addText("What we found", { placeholder: "title" });
  const at4 = D.budgets.indexOf(4);
  const pe = D.offline.find((r) => r[0] === "Perceptron (online)"), xg = D.offline.find((r) => r[0] === "XGBoost");
  const f = [
    [`Perceptron wins at equal budget: ${pct(D.budget.perceptron[at4])} vs ${pct(D.budget.gshare[at4])} vs ${pct(D.budget.bimodal[at4])} at 4 KB`, C.accent2],
    ["Best history about 24–48 bits; the margin θ matters, its exact value barely", C.accent3],
    ["It cannot learn XOR (0.50), but no real XOR-like branch was found", C.accent1],
    [`Offline ML barely wins (F1 ${xg[2].toFixed(3)} vs ${pe[2].toFixed(3)}): hard branches depend on data`, C.accent4],
    ["Branch types are shared across programs; the program explains most variance", C.accent5],
  ];
  f.forEach(([t, col], i) => {
    const y = 2.65 + i * 0.78;
    chip(s, M, y, 0.4, col, i + 1, 13);
    txt(s, t, { x: M + 0.6, y: y - 0.05, w: 6.9, h: 0.6, fontSize: 15, color: C.background1, valign: "middle" });
  });
  card(s, 8.3, 1.4, 4.43, 3.0, C.background1, { transparency: 90 });
  label(s, "FUTURE WORK", 8.6, 1.65, 3.9, "A9D8C2");
  txt(s, [
    { text: "All 37 int traces, full length, other categories", options: { bullet: true, breakLine: true } },
    { text: "Path and local history; compare with TAGE", options: { bullet: true, breakLine: true } },
    { text: "Data-value features for the hardest branches", options: { bullet: true, breakLine: true } },
    { text: "A small two-layer network where non-linear models win", options: { bullet: true } },
  ], { x: 8.6, y: 2.0, w: 3.9, h: 2.7, fontSize: 14, color: C.background1, paraSpaceAfter: 8 });
  label(s, "PROJECT", 8.3, 5.3, 4.4, "A9D8C2");
  txt(s, "Udaypratap Singh  ·  1024030698\nPrateek Malpani  ·  1024030340", { x: 8.3, y: 5.6, w: 4.4, h: 0.65, fontSize: 14, bold: true, color: C.background1 });
  txt(s, "Group 3C41  ·  Submitted to Mrs. Reeta", { x: 8.3, y: 6.3, w: 4.4, h: 0.3, fontSize: 12, color: "C9DDD6" });
  s.addNotes("Close on the honest findings: the expected ordering failed on one trace, no real XOR branch appeared, and offline models barely beat the online learner. Each is a result in its own right.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
