const stateClasses = {
  starting: "is-booting",
  operacional: "is-operational",
  degraded: "is-degraded",
  degradado: "is-degraded",
  offline: "is-offline",
};

const fallbackItems = [
  { id: "capacete", state: "offline", detail: "SEM CONEX\u00c3O" },
  { id: "oculos", state: "offline", detail: "SEM CONEX\u00c3O" },
  { id: "colete", state: "offline", detail: "SEM CONEX\u00c3O" },
  { id: "luva", state: "offline", detail: "SEM CONEX\u00c3O" },
  { id: "botas", state: "offline", detail: "SEM CONEX\u00c3O" },
  { id: "uniforme", state: "offline", detail: "SEM CONEX\u00c3O" },
];

let workerLayoutObserver = null;
let workerLayoutBound = false;

function applyStateClass(node, value) {
  node.classList.remove("is-operational", "is-degraded", "is-offline", "is-booting");
  node.classList.add(stateClasses[value] || "is-offline");
}

function setText(id, value) {
  const node = document.getElementById(id);
  if (node) {
    node.textContent = value;
  }
}

function buildStreamStatus(status) {
  if (!status.camera_online) {
    return "C\u00c2MERA OFFLINE";
  }
  if (!status.inference_online) {
    return "INFER\u00caNCIA DEGRADADA";
  }
  return "C\u00c2MERA ATIVA";
}

function buildTopState(status) {
  const ppeState = status?.ppe_display?.state;
  if (!status.camera_online || ppeState === "offline") {
    return { label: "SEM CONEX\u00c3O", className: "offline" };
  }
  if (!status.inference_online || ppeState === "attention") {
    return { label: "ATEN\u00c7\u00c3O", className: "degraded" };
  }
  if (ppeState === "analysis") {
    return { label: "EM AN\u00c1LISE", className: "degraded" };
  }
  if (ppeState === "ok") {
    return { label: "OPERACIONAL", className: "operacional" };
  }
  if (status.service_state === "operacional") {
    return { label: "OPERACIONAL", className: "operacional" };
  }
  if (status.service_state === "degradado") {
    return { label: "DEGRADADO", className: "degraded" };
  }
  return { label: "OFFLINE", className: "offline" };
}

function buildSummary(status) {
  const display = status?.ppe_display || {};
  const fallbackMessage = display.state === "analysis" ? "Leitura em an\u00e1lise" : "Sem dados";
  return (display.message || fallbackMessage).toUpperCase();
}

function applyItemState(itemId, state, detail) {
  const card = document.querySelector(`[data-ppe-item="${itemId}"]`);
  if (card) {
    card.dataset.state = state;
    const stateNode = card.querySelector(".ppe-state");
    if (stateNode) {
      stateNode.textContent = (detail || state || "-").toUpperCase();
    }
  }

  const shapes = document.querySelectorAll(`[data-ppe-shape="${itemId}"]`);
  for (const shape of shapes) {
    shape.dataset.state = state;
  }

  const labels = document.querySelectorAll(`[data-ppe-label-for="${itemId}"]`);
  for (const label of labels) {
    label.dataset.state = state;
  }
}

// Keep the overlay tied to the rendered image box, not the parent panel size.
function layoutWorkerVisual() {
  const stage = document.querySelector(".worker-stage");
  const visual = document.querySelector(".worker-visual");
  const image = visual?.querySelector("img");
  if (!stage || !visual || !image) {
    return;
  }

  const naturalWidth = image.naturalWidth || 670;
  const naturalHeight = image.naturalHeight || 1080;
  if (!(naturalWidth > 0 && naturalHeight > 0)) {
    return;
  }

  const stageRect = stage.getBoundingClientRect();
  if (!(stageRect.width > 0 && stageRect.height > 0)) {
    return;
  }

  const stageStyle = window.getComputedStyle(stage);
  const availableWidth =
    stage.clientWidth - (parseFloat(stageStyle.paddingLeft) || 0) - (parseFloat(stageStyle.paddingRight) || 0);
  const availableHeight =
    stage.clientHeight - (parseFloat(stageStyle.paddingTop) || 0) - (parseFloat(stageStyle.paddingBottom) || 0);
  if (!(availableWidth > 0 && availableHeight > 0)) {
    return;
  }

  const imageRatio = naturalWidth / naturalHeight;
  let width = availableWidth;
  let height = width / imageRatio;

  if (height > availableHeight) {
    height = availableHeight;
    width = height * imageRatio;
  }

  visual.style.width = `${Math.round(width)}px`;
  visual.style.height = `${Math.round(height)}px`;
}

function setupWorkerLayout() {
  const stage = document.querySelector(".worker-stage");
  const image = document.querySelector(".worker-visual img");
  if (!stage || !image) {
    return;
  }

  const refreshLayout = () => window.requestAnimationFrame(layoutWorkerVisual);

  if (!workerLayoutBound) {
    workerLayoutBound = true;
    if (image.complete) {
      refreshLayout();
    } else {
      image.addEventListener("load", refreshLayout, { once: true });
    }

    if ("ResizeObserver" in window) {
      workerLayoutObserver = new ResizeObserver(refreshLayout);
      workerLayoutObserver.observe(stage);
    } else {
      window.addEventListener("resize", refreshLayout);
    }
  }

  refreshLayout();
}

function renderPpeDisplay(status) {
  const panel = document.getElementById("ppe-panel");
  const display = status.ppe_display || { state: "standby", message: "SEM DADOS" };
  panel.dataset.state = display.state;
  setText("ppe-summary", buildSummary(status));

  const items = status.ppe_items || [];
  for (const item of items) {
    applyItemState(item.id, item.state, item.detail);
  }
}

function renderFallbackView() {
  const stateNode = document.getElementById("service-state");
  stateNode.textContent = "SEM CONEX\u00c3O";
  applyStateClass(stateNode, "offline");
  setText("stream-status", "SEM CONEX\u00c3O");

  const panel = document.getElementById("ppe-panel");
  panel.dataset.state = "standby";
  setText("ppe-summary", "SEM CONEX\u00c3O COM O BACKEND");

  for (const item of fallbackItems) {
    applyItemState(item.id, item.state, item.detail);
  }
}

async function fetchJson(url) {
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`Falha ao consultar ${url}: ${response.status}`);
  }
  return response.json();
}

async function refreshStatus() {
  try {
    const status = await fetchJson("/api/status");
    document.title = status.title;
    setText("page-title", (status.title || "").toUpperCase());
    setText("stream-status", buildStreamStatus(status));
    renderPpeDisplay(status);

    const topState = buildTopState(status);
    const stateNode = document.getElementById("service-state");
    stateNode.textContent = topState.label;
    applyStateClass(stateNode, topState.className);
  } catch (error) {
    renderFallbackView();
  }
}

async function boot() {
  setupWorkerLayout();
  await refreshStatus();
  window.setInterval(refreshStatus, 1000);
}

renderFallbackView();
boot();
