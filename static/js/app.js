/**
 * VisionLab — Frontend Studio Controller
 * Connects user goals, interactive sliders, noise injection, sequential filter
 * chaining, and live intensity histograms to the Flask + NumPy backend.
 */

const GOAL_CONFIGS = {
  grayscale: {
    hint: "Converts RGB channels using human luminance perception weights.",
    controls: []
  },
  binary: {
    hint: "Pixels brighter than Threshold T become white (255); darker become black (0).",
    controls: [
      { key: "threshold", label: "Threshold (T)", type: "range", min: 10, max: 245, step: 1, default: 128 }
    ]
  },
  brightness: {
    hint: "Positive bias brightens the image; negative bias darkens it.",
    controls: [
      { key: "bias", label: "Brightness Shift", type: "range", min: -130, max: 130, step: 5, default: 45, format: v => (v > 0 ? `+${v}` : `${v}`) }
    ]
  },
  contrast: {
    hint: "Smart Auto inspects tonal spread and picks Stretching or Histogram Equalization.",
    controls: [
      {
        key: "variant",
        label: "Selection Mode",
        type: "select",
        default: "auto",
        options: [
          { value: "auto", label: "Smart Auto (Recommended)" },
          { value: "stretch", label: "Contrast Stretching" },
          { value: "equalize", label: "Histogram Equalization" }
        ]
      }
    ]
  },
  fix_exposure: {
    hint: "Gamma < 1 lifts dark shadows; Gamma > 1 tames washed-out bright images.",
    controls: [
      {
        key: "mode_select",
        label: "Exposure Mode",
        type: "select",
        default: "auto",
        options: [
          { value: "auto", label: "Auto-Detect Exposure (Smart γ)" },
          { value: "manual", label: "Manual Gamma Slider" }
        ]
      },
      { key: "gamma", label: "Gamma (γ)", type: "range", min: 0.2, max: 2.8, step: 0.05, default: 0.60 }
    ]
  },
  denoise: {
    hint: "Smart Auto detects salt & pepper spikes (Median) vs smooth grain (Average).",
    controls: [
      {
        key: "variant",
        label: "Noise Type / Strategy",
        type: "select",
        default: "auto",
        options: [
          { value: "auto", label: "Smart Auto-Detect Noise" },
          { value: "median", label: "Impulse / Salt & Pepper (Median)" },
          { value: "average", label: "Smooth Grain (Average Filter)" }
        ]
      },
      { key: "kernel_size", label: "Filter Window Size", type: "range", min: 3, max: 9, step: 2, default: 3, format: v => `${v} × ${v}` }
    ]
  },
  blur: {
    hint: "Choose gentle frequency-domain smoothing (FFT) or spatial neighborhood blur.",
    controls: [
      {
        key: "variant",
        label: "Smoothing Method",
        type: "select",
        default: "gaussian",
        options: [
          { value: "gaussian", label: "Smooth Natural Blur (Gaussian FFT)" },
          { value: "butterworth", label: "Balanced Roll-off (Butterworth FFT)" },
          { value: "average", label: "Spatial Box Blur (Average Filter)" }
        ]
      },
      { key: "cutoff", label: "FFT Cutoff Radius (D₀)", type: "range", min: 8, max: 120, step: 2, default: 30 },
      { key: "kernel_size", label: "Spatial Kernel Size", type: "range", min: 3, max: 11, step: 2, default: 5, format: v => `${v} × ${v}` }
    ]
  },
  edges: {
    hint: "Highlight object outlines using first-order gradients or second-order zero-crossings.",
    controls: [
      {
        key: "variant",
        label: "Edge Detail Style",
        type: "select",
        default: "sobel",
        options: [
          { value: "sobel", label: "Strong Structural Contours (Sobel)" },
          { value: "laplacian", label: "Fine Omnidirectional Edges (Laplacian)" }
        ]
      }
    ]
  },
  sharpen: {
    hint: "Boosts crisp high-frequency textures via Butterworth High-Pass FFT emphasis.",
    controls: [
      { key: "strength", label: "Sharpen Strength", type: "range", min: 0.4, max: 3.0, step: 0.1, default: 1.3 },
      { key: "cutoff", label: "Frequency Cutoff (D₀)", type: "range", min: 10, max: 90, step: 2, default: 28 },
      { key: "order", label: "Butterworth Order (n)", type: "range", min: 1, max: 5, step: 1, default: 2 }
    ]
  },
  frequency: {
    hint: "Filter 2D Fourier spectrum directly using Ideal or Gaussian masks.",
    controls: [
      {
        key: "variant",
        label: "Frequency Passband",
        type: "select",
        default: "gaussian_lp",
        options: [
          { value: "gaussian_lp", label: "Gaussian Low-Pass (Smooth)" },
          { value: "ideal_lp", label: "Ideal Low-Pass (Sharp Cutoff)" },
          { value: "gaussian_hp", label: "Gaussian High-Pass (Detail Isolation)" },
          { value: "ideal_hp", label: "Ideal High-Pass (High Frequencies)" }
        ]
      },
      { key: "cutoff", label: "Cutoff Frequency (D₀)", type: "range", min: 5, max: 120, step: 2, default: 30 }
    ]
  },
  segment: {
    hint: "Smart Auto uses KNN Color Regions for color photos and Edge + Hole Filling for grayscale.",
    controls: [
      {
        key: "variant",
        label: "Segmentation Approach",
        type: "select",
        default: "auto",
        options: [
          { value: "auto", label: "Smart Auto (Color vs Shape)" },
          { value: "edge_fill", label: "Edge-Based + BFS Hole Filling" },
          { value: "knn", label: "KNN Color Region Segmentation" }
        ]
      },
      { key: "n_segments", label: "Color Regions (KNN)", type: "range", min: 2, max: 7, step: 1, default: 4 },
      { key: "edge_threshold", label: "Boundary Sensitivity", type: "range", min: 20, max: 140, step: 5, default: 55 }
    ]
  }
};

// Application State
const state = {
  baseOriginalImage: null,
  baseOriginalStats: null,
  filename: "",
  workingInputImage: null,
  workingInputStats: null,
  latestResultImage: null,
  latestResultStats: null,
  latestAlgoName: "",
  selectedGoal: "grayscale",
  historyStack: [] // Stores { image, stats, label } steps for filter chaining
};

// DOM References
const el = {
  fileInput: document.getElementById("fileInput"),
  goalDropdown: document.getElementById("goalDropdown"),
  goalGrid: document.getElementById("goalGrid"),
  dynamicControls: document.getElementById("dynamicControls"),
  paramHint: document.getElementById("paramHint"),
  applyBtn: document.getElementById("applyBtn"),
  addSpNoiseBtn: document.getElementById("addSpNoiseBtn"),
  addGaussNoiseBtn: document.getElementById("addGaussNoiseBtn"),
  chainBtn: document.getElementById("chainBtn"),
  undoChainBtn: document.getElementById("undoChainBtn"),
  resetBtn: document.getElementById("resetBtn"),
  downloadBtn: document.getElementById("downloadBtn"),
  pipelineBar: document.getElementById("pipelineBar"),
  pipelineSteps: document.getElementById("pipelineSteps"),
  emptyDropzone: document.getElementById("emptyDropzone"),
  comparisonStage: document.getElementById("comparisonStage"),
  inputCardTitle: document.getElementById("inputCardTitle"),
  origFilename: document.getElementById("origFilename"),
  origModeBadge: document.getElementById("origModeBadge"),
  origDimBadge: document.getElementById("origDimBadge"),
  originalImg: document.getElementById("originalImg"),
  origStatsText: document.getElementById("origStatsText"),
  origHistCanvas: document.getElementById("origHistCanvas"),
  execTimeBadge: document.getElementById("execTimeBadge"),
  resModeBadge: document.getElementById("resModeBadge"),
  resDimBadge: document.getElementById("resDimBadge"),
  resultPlaceholder: document.getElementById("resultPlaceholder"),
  resultImg: document.getElementById("resultImg"),
  loadingOverlay: document.getElementById("loadingOverlay"),
  algoNameText: document.getElementById("algoNameText"),
  resStatsText: document.getElementById("resStatsText"),
  resHistCanvas: document.getElementById("resHistCanvas"),
  toast: document.getElementById("toast")
};

let toastTimer = null;
function showToast(msg) {
  el.toast.textContent = msg;
  el.toast.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.toast.classList.add("hidden"), 3000);
}

// ============================================================================
// Histogram Canvas Renderer
// ============================================================================

function drawHistogram(canvas, bins, colorHex) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  if (!bins || !bins.length) return;

  const barW = w / bins.length;
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, colorHex);
  grad.addColorStop(1, "rgba(15, 23, 42, 0.15)");

  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.moveTo(0, h);
  for (let i = 0; i < bins.length; i++) {
    const barH = Math.max(1, (bins[i] / 100.0) * (h - 6));
    const x = i * barW;
    const y = h - barH;
    ctx.lineTo(x, y);
    ctx.lineTo(x + barW, y);
  }
  ctx.lineTo(w, h);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = colorHex;
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  for (let i = 0; i < bins.length; i++) {
    const barH = Math.max(1, (bins[i] / 100.0) * (h - 6));
    const x = i * barW + barW * 0.5;
    const y = h - barH;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

// ============================================================================
// Goal Selection & Dynamic Parameter Controls
// ============================================================================

function selectGoal(goal) {
  if (!GOAL_CONFIGS[goal]) return;
  state.selectedGoal = goal;
  el.goalDropdown.value = goal;

  document.querySelectorAll(".goal-card").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.goal === goal);
  });

  renderDynamicControls(goal);
}

function renderDynamicControls(goal) {
  const cfg = GOAL_CONFIGS[goal];
  el.paramHint.textContent = cfg.hint;
  el.dynamicControls.innerHTML = "";

  if (!cfg.controls.length) {
    const note = document.createElement("div");
    note.className = "no-params-note";
    note.textContent = "Automatic luminance transform — no manual tuning needed.";
    el.dynamicControls.appendChild(note);
    return;
  }

  cfg.controls.forEach(ctrl => {
    const group = document.createElement("div");
    group.className = "control-group";

    if (ctrl.type === "select") {
      const label = document.createElement("div");
      label.className = "control-label-row";
      label.innerHTML = `<span>${ctrl.label}</span>`;

      const select = document.createElement("select");
      select.className = "select-input";
      select.dataset.paramKey = ctrl.key;
      ctrl.options.forEach(opt => {
        const o = document.createElement("option");
        o.value = opt.value;
        o.textContent = opt.label;
        if (opt.value === ctrl.default) o.selected = true;
        select.appendChild(o);
      });

      group.appendChild(label);
      group.appendChild(select);
    } else if (ctrl.type === "range") {
      const fmt = ctrl.format || (v => v);
      const labelRow = document.createElement("div");
      labelRow.className = "control-label-row";

      const nameSpan = document.createElement("span");
      nameSpan.textContent = ctrl.label;

      const valBadge = document.createElement("span");
      valBadge.className = "control-val";
      valBadge.textContent = fmt(ctrl.default);

      labelRow.appendChild(nameSpan);
      labelRow.appendChild(valBadge);

      const slider = document.createElement("input");
      slider.type = "range";
      slider.min = ctrl.min;
      slider.max = ctrl.max;
      slider.step = ctrl.step;
      slider.value = ctrl.default;
      slider.dataset.paramKey = ctrl.key;

      slider.addEventListener("input", () => {
        valBadge.textContent = fmt(slider.value);
        // If adjusting gamma slider manually, switch exposure dropdown to manual automatically
        if (ctrl.key === "gamma") {
          const modeSel = el.dynamicControls.querySelector('[data-param-key="mode_select"]');
          if (modeSel) modeSel.value = "manual";
        }
      });

      group.appendChild(labelRow);
      group.appendChild(slider);
    }

    el.dynamicControls.appendChild(group);
  });
}

function collectCurrentParams() {
  const params = {};
  el.dynamicControls.querySelectorAll("[data-param-key]").forEach(input => {
    const k = input.dataset.paramKey;
    params[k] = input.type === "range" ? Number(input.value) : input.value;
  });
  if (state.selectedGoal === "fix_exposure") {
    params.auto_gamma = params.mode_select === "auto";
  }
  return params;
}

// ============================================================================
// Image Loading, Processing, Noise & Pipeline Chaining
// ============================================================================

function initializeLoadedImage(dataUrl, stats, filename) {
  state.baseOriginalImage = dataUrl;
  state.baseOriginalStats = stats;
  state.filename = filename || "image.png";
  state.historyStack = [
    { image: dataUrl, stats: stats, label: "Original" }
  ];
  state.latestResultImage = null;
  state.latestResultStats = null;
  state.latestAlgoName = "";

  syncWorkingInputFromHistory();
  clearResultPane();

  el.emptyDropzone.classList.add("hidden");
  el.comparisonStage.classList.remove("hidden");
  el.applyBtn.disabled = false;
  el.addSpNoiseBtn.disabled = false;
  el.addGaussNoiseBtn.disabled = false;
}

function syncWorkingInputFromHistory() {
  const current = state.historyStack[state.historyStack.length - 1];
  state.workingInputImage = current.image;
  state.workingInputStats = current.stats;

  const stepDepth = state.historyStack.length - 1;
  el.inputCardTitle.textContent = stepDepth === 0 ? "Original Image" : `Working Input (Step ${stepDepth})`;
  el.origFilename.textContent = state.filename;
  el.origModeBadge.textContent = current.stats.mode;
  el.origDimBadge.textContent = `${current.stats.width}×${current.stats.height}`;
  el.originalImg.src = current.image;
  el.origStatsText.textContent = `Mean: ${current.stats.mean} | Range: [${current.stats.min}..${current.stats.max}]`;
  drawHistogram(el.origHistCanvas, current.stats.histogram, "#f59e0b");

  el.undoChainBtn.disabled = stepDepth === 0;
  el.resetBtn.disabled = stepDepth === 0 && !state.latestResultImage;

  renderPipelineBreadcrumbs();
}

function renderPipelineBreadcrumbs() {
  if (state.historyStack.length <= 1 && !state.latestAlgoName) {
    el.pipelineBar.classList.add("hidden");
    return;
  }
  el.pipelineBar.classList.remove("hidden");
  el.pipelineSteps.innerHTML = "";

  state.historyStack.forEach((step, idx) => {
    if (idx > 0) {
      const arrow = document.createElement("span");
      arrow.className = "pipe-arrow";
      arrow.textContent = "→";
      el.pipelineSteps.appendChild(arrow);
    }
    const chip = document.createElement("span");
    chip.className = "pipe-chip";
    chip.textContent = step.label;
    el.pipelineSteps.appendChild(chip);
  });

  if (state.latestAlgoName) {
    const arrow = document.createElement("span");
    arrow.className = "pipe-arrow";
    arrow.textContent = "→";
    el.pipelineSteps.appendChild(arrow);

    const previewChip = document.createElement("span");
    previewChip.className = "pipe-chip";
    previewChip.style.borderColor = "#10b981";
    previewChip.textContent = `${state.latestAlgoName} (Result)`;
    el.pipelineSteps.appendChild(previewChip);
  }
}

function clearResultPane() {
  state.latestResultImage = null;
  state.latestResultStats = null;
  state.latestAlgoName = "";
  el.resultImg.classList.add("hidden");
  el.resultPlaceholder.classList.remove("hidden");
  el.execTimeBadge.classList.add("hidden");
  el.resModeBadge.textContent = "—";
  el.resDimBadge.textContent = "—";
  el.algoNameText.textContent = "Waiting for Apply…";
  el.resStatsText.textContent = "Mean: —";
  drawHistogram(el.resHistCanvas, [], "#38bdf8");

  el.chainBtn.disabled = true;
  el.downloadBtn.classList.add("disabled");
  el.downloadBtn.removeAttribute("href");
  renderPipelineBreadcrumbs();
}

async function handleFileUpload(file) {
  if (!file) return;
  const formData = new FormData();
  formData.append("image", file);

  try {
    const res = await fetch("/api/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Upload failed");
    initializeLoadedImage(data.image, data.stats, data.filename);
    showToast(`Loaded "${data.filename}" (${data.stats.mode})`);
  } catch (err) {
    showToast(`Error: ${err.message}`);
  }
}

async function loadSamplePreset(preset) {
  try {
    const res = await fetch(`/api/sample/${preset}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Could not load sample");
    initializeLoadedImage(data.image, data.stats, data.filename);
    showToast(`Loaded sample "${data.filename}"`);
  } catch (err) {
    showToast(`Error: ${err.message}`);
  }
}

async function applySelectedGoal() {
  if (!state.workingInputImage) return;
  el.loadingOverlay.classList.remove("hidden");
  el.applyBtn.disabled = true;

  try {
    const payload = {
      image: state.workingInputImage,
      goal: state.selectedGoal,
      params: collectCurrentParams()
    };

    const res = await fetch("/api/process", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Processing error");

    state.latestResultImage = data.result;
    state.latestResultStats = data.stats;
    state.latestAlgoName = data.meta.algorithm;

    el.resultPlaceholder.classList.add("hidden");
    el.resultImg.src = data.result;
    el.resultImg.classList.remove("hidden");

    el.execTimeBadge.textContent = `${data.meta.elapsed_ms} ms`;
    el.execTimeBadge.classList.remove("hidden");
    el.resModeBadge.textContent = data.stats.mode;
    el.resDimBadge.textContent = `${data.stats.width}×${data.stats.height}`;
    el.algoNameText.textContent = data.meta.algorithm;
    el.resStatsText.textContent = `Mean: ${data.stats.mean} | Range: [${data.stats.min}..${data.stats.max}]`;
    drawHistogram(el.resHistCanvas, data.stats.histogram, "#38bdf8");

    // Enable Download & Sequential Chaining
    const cleanName = state.filename.replace(/\.[^/.]+$/, "");
    el.downloadBtn.href = data.result;
    el.downloadBtn.download = `${cleanName}_${state.selectedGoal}.png`;
    el.downloadBtn.classList.remove("disabled");
    el.chainBtn.disabled = false;
    el.resetBtn.disabled = false;
    renderPipelineBreadcrumbs();
  } catch (err) {
    showToast(`Error: ${err.message}`);
  } finally {
    el.loadingOverlay.classList.add("hidden");
    el.applyBtn.disabled = false;
  }
}

async function injectTestNoise(noiseType) {
  if (!state.workingInputImage) return;
  try {
    const res = await fetch("/api/noise", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image: state.workingInputImage,
        noise_type: noiseType,
        amount: 0.07,
        sigma: 24
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Failed to add noise");

    // Push noisy image onto working input stack so user can immediately test "Remove noise"!
    state.historyStack.push({
      image: data.result,
      stats: data.stats,
      label: data.meta.algorithm
    });
    syncWorkingInputFromHistory();
    clearResultPane();

    // Automatically highlight "Remove noise" goal for smooth workflow
    selectGoal("denoise");
    showToast(`${data.meta.algorithm} — click "Apply Filter" to test noise removal!`);
  } catch (err) {
    showToast(`Error: ${err.message}`);
  }
}

function promoteResultToInput() {
  if (!state.latestResultImage) return;
  state.historyStack.push({
    image: state.latestResultImage,
    stats: state.latestResultStats,
    label: state.latestAlgoName
  });
  syncWorkingInputFromHistory();
  clearResultPane();
  showToast("Result promoted to Working Input — select the next filter to chain!");
}

function undoLastStep() {
  if (state.historyStack.length <= 1) return;
  state.historyStack.pop();
  syncWorkingInputFromHistory();
  clearResultPane();
  showToast("Reverted one pipeline step.");
}

function resetToOriginal() {
  if (!state.baseOriginalImage) return;
  state.historyStack = [
    { image: state.baseOriginalImage, stats: state.baseOriginalStats, label: "Original" }
  ];
  syncWorkingInputFromHistory();
  clearResultPane();
  showToast("Restored original image.");
}

// ============================================================================
// Event Listeners
// ============================================================================

el.fileInput.addEventListener("change", e => {
  if (e.target.files && e.target.files[0]) {
    handleFileUpload(e.target.files[0]);
    e.target.value = "";
  }
});

document.querySelectorAll("[data-sample]").forEach(btn => {
  btn.addEventListener("click", () => loadSamplePreset(btn.dataset.sample));
});

el.goalDropdown.addEventListener("change", e => selectGoal(e.target.value));

el.goalGrid.addEventListener("click", e => {
  const card = e.target.closest(".goal-card");
  if (card) selectGoal(card.dataset.goal);
});

el.applyBtn.addEventListener("click", applySelectedGoal);
el.addSpNoiseBtn.addEventListener("click", () => injectTestNoise("salt_pepper"));
el.addGaussNoiseBtn.addEventListener("click", () => injectTestNoise("gaussian"));
el.chainBtn.addEventListener("click", promoteResultToInput);
el.undoChainBtn.addEventListener("click", undoLastStep);
el.resetBtn.addEventListener("click", resetToOriginal);

// Drag & Drop support across workspace
["dragenter", "dragover"].forEach(evtName => {
  window.addEventListener(evtName, e => {
    e.preventDefault();
    el.emptyDropzone.classList.add("drag-over");
  });
});

["dragleave", "drop"].forEach(evtName => {
  window.addEventListener(evtName, e => {
    e.preventDefault();
    el.emptyDropzone.classList.remove("drag-over");
  });
});

window.addEventListener("drop", e => {
  if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
    handleFileUpload(e.dataTransfer.files[0]);
  }
});

// Initialize default goal controls on page load
selectGoal("grayscale");
