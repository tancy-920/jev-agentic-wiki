"use strict";

const el = id => document.getElementById(id);
const PHOTO_TIMEOUT_MS = 120_000;
const PDF_TIMEOUT_MS = 360_000;
const REQUEST_TIMEOUT_MS = 15_000;
const OCR_ORIGINS = new Set(["windows_ocr", "local_ocr"]);
function tabValue(key, value) {
  try {
    if (value !== undefined) sessionStorage.setItem(key, value);
    else return sessionStorage.getItem(key);
  } catch {
    // The startup link can still authorize this page when tab storage is blocked.
  }
}
const inAgent = location.pathname === "/personal-graph/";
const libraryMode = document.body.dataset.graphEntry === "library";
const draftLibrary = libraryMode && new URLSearchParams(location.search).get("focus") === "drafts";
const privateEntry = document.body.hasAttribute("data-private-entry");
const tokenKey = inAgent ? "wiki-task-token" : "wiki-graph-token";
const fragment = location.hash.slice(1);
function desktopCredential() {
  try { return inAgent ? localStorage.getItem("jev-desktop-workspace-token") : null; } catch { return null; }
}
const token = fragment || tabValue(tokenKey) || desktopCredential();
if (fragment) {
  tabValue(tokenKey, fragment);
  if (tabValue(tokenKey) === fragment) history.replaceState(null, "", location.pathname + location.search);
}
window.addEventListener("hashchange", () => {
  if (location.hash && location.hash.slice(1) !== token) location.reload();
});
let current, preview, selected, photoUrl, graphUrl;
let viewingConfirmed = false, connected = false, busy = false, dirty = false;
let manualRegions = false, marking = false, dragStart, pendingRegion;
let manualPhotoImport = false;
let photoOcr = true;
let conceptLinks = false, linkKinds = {}, evidenceNode;
let canIgnoreOCR = false;
let canDelete = false, pendingRemoval;
let canImportPdf = false, sourcePage, loadedPage, sourceRequest = 0;
let pdfRegionOverride, rowJoin;
let canImportWord = false, wordSourceBlock;
let formulaPreviewTimer;
const wordImageUrls = new Set();
let graphView = window.WikiMindmap ? "mindmap" : "outline";
let mindmap;
const labels = {
  title: "标题 · 版面线索",
  source: "原件结构 · 编号或缩进",
  unclassified: "未归类",
  user: "用户调整"
};

function notice(text, error = false) {
  el("notice").textContent = text;
  el("notice").classList.toggle("error", error);
  el("notice").hidden = !text;
}

function connection(text, error = false) {
  el("connection").textContent = text;
  el("connection").classList.toggle("error", error);
}

async function request(path, {body, file, timeoutMs} = {}) {
  const headers = privateEntry ? {} : {Authorization: `Bearer ${token || ""}`};
  if (body) headers["Content-Type"] = "application/json";
  const timeout = new AbortController();
  const timer = setTimeout(() => timeout.abort(), timeoutMs ?? (file ? PHOTO_TIMEOUT_MS : REQUEST_TIMEOUT_MS));
  let response;
  try {
    response = await fetch(`.${path}`, {
      method: body || file ? "POST" : "GET",
      body: body ? JSON.stringify(body) : file,
      headers,
      cache: "no-store",
      signal: timeout.signal
    });
  } catch (error) {
    if (timeout.signal.aborted) throw new Error(file
      ? "等待本地识别超时。请先从草稿列表检查本次导入结果。"
      : "本地工作台响应超时，请重试。");
    if (error instanceof TypeError) throw new Error("连不上本地工作台。请保持启动窗口运行，再打开启动链接。");
    throw error;
  } finally {
    clearTimeout(timer);
  }
  if (!response.ok) {
    if (response.status === 401) {
      connected = false;
      connection("启动链接缺失或已失效，请打开终端显示的最新链接。", true);
    }
    const result = await response.json().catch(() => ({}));
    const error = new Error(typeof result.detail === "string" ? result.detail : "本地工作台处理失败，请重试。");
    error.status = response.status;
    throw error;
  }
  return response;
}

async function json(path, options) {
  return (await request(path, options)).json();
}

function changePhoto(file) {
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = file ? URL.createObjectURL(file) : null;
  if (photoUrl) el("source").src = photoUrl;
  else el("source").removeAttribute("src");
  el("photo-frame").hidden = !photoUrl;
  el("photo-absent").hidden = Boolean(photoUrl) || ["pdf", "word"].includes(preview?.graph.source_origin);
  el("source-crop").hidden = true;
}

function place(element, x, y, width, height) {
  element.style.left = `${x * 100}%`;
  element.style.top = `${y * 100}%`;
  element.style.width = `${width * 100}%`;
  element.style.height = `${height * 100}%`;
}

function hasPending(state) {
  return state?.has_pending ?? Boolean(state && state.revision !== state.confirmed_revision);
}

function controls() {
  const confirmed = current?.confirmed_revision;
  const sameRevision = Boolean(current) && !hasPending(current);
  const busyEditing = busy || viewingConfirmed || !preview;
  const hasNodes = Boolean(preview?.graph.nodes.length);
  const reviewCount = current?.graph.nodes.filter(node => node.needs_review).length ?? 0;
  const suggestions = current?.graph.nodes.filter(node => node.suggestion).length;
  el("photo").disabled = busy || !connected;
  for (const id of ["pdf-file", "pdf-pages", "pdf-formulas", "pdf-import-button"]) {
    el(id).disabled = busy || !connected || !canImportPdf;
  }
  el("word-file").disabled = el("word-import-button").disabled = busy || !connected || !canImportWord;
  el("manual-import").disabled = busy || !connected;
  el("import-button").disabled = busy || !connected;
  el("open").disabled = busy || !el("saved").value;
  el("open-draft").disabled = busy || !el("drafts").value;
  for (const [button, list] of [["delete-saved", "saved"], ["delete-draft", "drafts"]]) {
    el(button).hidden = !canDelete;
    el(button).disabled = busy || dirty || !connected || !el(list).value;
  }
  el("graph-library-list").querySelectorAll("button").forEach(button => {
    button.hidden = !canDelete;
    button.disabled = busy || !connected;
  });
  el("restore").disabled = busy;
  el("download").hidden = !confirmed;
  el("download").disabled = busy;
  el("download").textContent = confirmed && !sameRevision ? `下载已确认 v${confirmed} PDF` : "下载 PDF";
  el("download-md").hidden = !window.WikiMindmap || !hasNodes;
  el("download-md").disabled = busy || dirty;
  el("download-md").textContent = wordImageNames(preview?.graph).length
    ? "下载 Markdown 和图片" : "下载 Markdown";
  el("mindmap-view").hidden = !window.WikiMindmap;
  el("view").hidden = !confirmed || sameRevision;
  el("view").disabled = busy || dirty;
  el("view").textContent = viewingConfirmed ? "返回草稿" : `查看已确认 v${confirmed}`;
  el("next-review").hidden = viewingConfirmed || sameRevision || !reviewCount;
  el("next-review").disabled = busyEditing || dirty;
  el("next-review").textContent = `跳到待校对（${reviewCount} 条）`;
  el("confirm").hidden = viewingConfirmed || sameRevision;
  el("confirm").disabled = busyEditing || dirty || reviewCount > 0 || !hasNodes;
  el("confirm").textContent = suggestions
    ? `确认并保存（${suggestions} 条建议保留未归类）` : "确认并保存";
  el("add").hidden = viewingConfirmed || !hasNodes;
  el("add").disabled = busyEditing || dirty;
  el("text").disabled = busyEditing;
  el("pdf-content").disabled = busyEditing;
  el("table-editor").disabled = busy;
  el("table-source").disabled = busy;
  el("table-mode").disabled = busyEditing;
  el("pdf-join-row").disabled = busyEditing;
  el("pdf-row-before-source").disabled = el("pdf-row-after-source").disabled = busy;
  el("parent").disabled = busyEditing || el("parent").options.length === 1;
  el("reviewed").disabled = busyEditing;
  el("apply").disabled = busyEditing || !dirty || marking || !el("table-message").hidden;
  el("cancel").disabled = busyEditing || !dirty;
  el("accept").disabled = busyEditing;
  const selectedNode = preview?.graph.nodes.find(node => node.id === selected);
  el("ignore-ocr").hidden = !canIgnoreOCR || viewingConfirmed ||
    !OCR_ORIGINS.has(preview?.graph.source_origin) || !selectedNode?.source || selectedNode.source.manual;
  el("ignore-ocr").disabled = busyEditing || dirty;
  el("ignored-ocr-node").disabled = busyEditing || dirty;
  el("restore-ocr").disabled = busyEditing || dirty || !el("ignored-ocr-node").value;
  const canMark = manualRegions && !viewingConfirmed && !["pdf", "word"].includes(preview?.graph.source_origin)
    && (!selectedNode?.source || selectedNode.source.manual);
  el("mark-source").hidden = !canMark;
  el("mark-source").disabled = busyEditing || !photoUrl;
  el("mark-source-hint").hidden = !canMark;
  el("mark-source-hint").textContent = pendingRegion ? "已框选，应用修改后保存来源。"
    : !photoUrl ? "重新选取原照片后即可框选来源。" : "";
  for (const button of el("nodes").children) button.disabled = busy;
  el("concept-select").disabled = busy || dirty || !hasNodes;
  el("mindmap-branch").disabled = busy || dirty || !hasNodes;
  for (const button of el("concept-map").querySelectorAll("button")) button.disabled = busy || dirty;
  for (const button of el("concept-edges").querySelectorAll("button")) button.disabled = busy || dirty;
  el("save-link").disabled = busyEditing || dirty;
}

async function perform(action) {
  if (busy) return;
  busy = true;
  controls();
  notice("");
  try {
    await action();
  } catch (error) {
    notice(error.message, true);
  } finally {
    busy = false;
    controls();
  }
}

function canLeave() {
  if (!dirty) return true;
  notice("请先应用或取消当前节点的修改。", true);
  return false;
}

function graphLibraryLink(draft = false) {
  const link = el("graph-return-library");
  link.href = draft ? "?view=library&focus=drafts" : "?view=library";
  link.hidden = false;
  return link;
}

if (inAgent) {
  el("agent-navigation").hidden = false;
  const guardNavigation = event => {
    if (!event.target.closest("a")) return;
    if (busy) {
      event.preventDefault();
      notice("请等当前操作完成后再切换页面。");
    } else if (!canLeave()) {
      event.preventDefault();
    }
  };
  el("agent-navigation").addEventListener("click", guardNavigation);
  el("graph-return-library").addEventListener("click", guardNavigation);
  el("graph-library-list").addEventListener("click", guardNavigation);
}

async function refreshLibrary() {
  const [saved, drafts] = await Promise.all([json("/graphs"), json("/graphs/drafts")]);
  for (const [select, items, message] of [
    ["saved", saved, "已确认图谱"], ["drafts", drafts, "待确认草稿"]
  ]) {
    const list = el(select);
    list.replaceChildren(new Option(items.length ? "选择" + message : "暂无" + message, ""),
      ...items.map(item => {
        const option = new Option(item.name, item.id);
        option.dataset.revision = item.revision;
        return option;
      }));
    if (items.some(item => item.id === current?.id)) list.value = current.id;
  }
  if (libraryMode) renderLibraryRows(draftLibrary ? drafts : saved);
}

function renderLibraryRows(items) {
  const status = el("graph-library-status");
  const control = draftLibrary ? "drafts" : "saved";
  const scope = draftLibrary ? "draft" : "graph";
  status.textContent = items.length ? "" : draftLibrary ? "暂无待确认草稿。" : "暂无已确认图谱。";
  status.hidden = !status.textContent;
  el("graph-library-list").replaceChildren(...items.map(item => {
    const row = document.createElement("li");
    const open = document.createElement("a");
    const label = document.createElement("strong");
    const action = document.createElement("span");
    const remove = document.createElement("button");
    open.href = `?${scope}=${encodeURIComponent(item.id)}`;
    label.textContent = item.name;
    action.textContent = draftLibrary ? "继续校对" : "打开";
    open.append(label, action);
    remove.type = "button";
    remove.className = "delete-action";
    remove.textContent = "删除";
    remove.setAttribute("aria-label", `${draftLibrary ? "删除草稿" : "删除图谱"} ${item.name}`);
    remove.hidden = !canDelete;
    remove.onclick = () => {
      el(control).value = item.id;
      askToDelete(control, scope, remove);
    };
    row.append(open, remove);
    return row;
  }));
}

function selectedSource() {
  return preview?.graph.nodes.find(node => node.id === (evidenceNode ?? selected))?.source;
}

function sourceRegion() {
  const source = selectedSource();
  if (pdfRegionOverride && sourcePage === loadedPage) return pdfRegionOverride;
  return pendingRegion || (source?.page && source.page !== loadedPage ? null : source?.region);
}

function wordLocation(source) {
  return source.kind === "table" ? `表格 ${source.ordinal}` : `第 ${source.ordinal} 段`;
}

function wordSources() {
  return preview.graph.nodes.map(node => node.source).filter(source => source?.block)
    .sort((a, b) => a.block - b.block);
}

function wordImageNames(graph) {
  return [...new Set(graph?.nodes.flatMap(node => (node.source?.images || []).map(image => image.filename)))];
}

function clearWordImageUrls() {
  for (const url of wordImageUrls) URL.revokeObjectURL(url);
  wordImageUrls.clear();
}

function wordImagePath(id, filename) {
  return `/graphs/${id}/word-images/${encodeURIComponent(filename)}`;
}

function showWordImages(output, source) {
  for (const [index, ref] of (source.images || []).entries()) {
    const text = ref.alt || `图片 ${index + 1}`;
    const figure = element("figure", "word-source-image");
    figure.append(element("figcaption", "", text));
    output.append(figure);
    request(wordImagePath(current.id, ref.filename)).then(response => response.blob()).then(blob => {
      if (!figure.isConnected) return;
      const image = element("img");
      image.alt = text;
      image.src = URL.createObjectURL(blob);
      wordImageUrls.add(image.src);
      figure.prepend(image);
    }).catch(() => {
      if (figure.isConnected) figure.prepend(element("p", "", "暂时无法显示这张图片。"));
    });
  }
}

function fillWordText(target, text, budget) {
  const renderer = window.WikiFormula;
  if (!renderer) {
    target.textContent = text;
    return;
  }
  for (const part of renderer.formulaParts(text)) {
    if (part.tex === undefined) {
      target.append(part.text);
    } else if (budget.remaining > 0) {
      --budget.remaining;
      const formula = element("span", part.display ? "display-formula" : "inline-formula");
      renderer.renderFormula(formula, part.tex, part.display);
      target.append(formula);
    } else {
      const pair = part.display ? ["\\[", "\\]"] : ["\\(", "\\)"];
      target.append(element("code", "formula-source", pair[0] + part.tex + pair[1]));
    }
  }
}

function refreshFormulaPreview() {
  clearTimeout(formulaPreviewTimer);
  const panel = el("formula-preview");
  const output = el("formula-preview-output");
  const status = el("formula-preview-status");
  const renderer = window.WikiFormula;
  const source = preview?.graph.nodes.find(node => node.id === selected)?.source;
  const available = renderer && !el("pdf-content-field").hidden && source;
  const value = el("pdf-content").value;
  const formulas = !available ? [] : source.kind === "equation" ? [value] :
    renderer.formulaParts(value).filter(part => part.tex !== undefined).map(part => part.tex);
  panel.hidden = formulas.length === 0;
  output.replaceChildren();
  if (panel.hidden) return;

  const messages = [];
  if (source.kind === "equation" && !value.trim()) {
    messages.push("输入 LaTeX 后可预览。");
  } else {
    let unrendered = false;
    for (const tex of formulas.slice(0, 12)) {
      const entry = element("div", "display-formula");
      if (!renderer.renderFormula(entry, tex, true)) unrendered = true;
      output.append(entry);
    }
    if (unrendered) messages.push("暂时无法排版的公式已显示为 LaTeX。");
    if (formulas.length > 12) messages.push("预览显示前 12 条公式。");
  }
  status.textContent = messages.join(" ");
  status.hidden = !messages.length;
}

function tableRows(text) {
  return text.split("\n").map(line => line.split("\t"));
}

function showPdfRowReview(node, saved) {
  rowJoin = window.WikiMindmap?.pdfSplitRow?.(preview.graph.nodes, node, el("pdf-content").value);
  el("pdf-row-review").hidden = !rowJoin;
  const choice = el("pdf-join-row");
  choice.checked = Boolean(saved && rowJoin && node.pdf_join_row === rowJoin.first);
  el("pdf-row-title").textContent = choice.checked ? "核对跨页断行（导出时合并）" : "核对跨页断行";
  if (!rowJoin) return;
  const { previous, next, head, tail, last, first } = rowJoin;
  for (const [side, page, cells, index] of [["before", previous.page, head, last], ["after", next.page, tail, first]]) {
    el(`pdf-row-${side}-label`).textContent = `第 ${page} 页 · 第 ${index + 1} 行`;
    el(`pdf-row-${side}-source`).textContent = `查看第 ${page} 页原表`;
    const list = el(`pdf-row-${side}`);
    list.replaceChildren();
    cells.forEach((text, column) => {
      if (!text.trim()) return;
      const entry = document.createElement("li");
      entry.append(element("span", "", `第 ${column + 1} 列　`), text);
      list.append(entry);
    });
    list.scrollTop = 0;
  }
}

function showTableEditor(byCell) {
  const text = el("pdf-content");
  const rows = tableRows(text.value);
  const columns = Math.max(...rows.map(row => row.length));
  const large = columns > 80 || rows.reduce((total, row) => total + row.length, 0) > 1200;
  const useCells = byCell && !large;
  const scroll = el("table-scroll");
  el("table-summary").textContent = useCells ? `表格内容 · ${rows.length} 行 ${columns} 列` : "表格内容";
  el("table-mode").textContent = useCells ? "编辑行列" : "逐格编辑";
  el("table-mode").hidden = viewingConfirmed;
  el("table-editor").hidden = !useCells;
  el("document-text").hidden = useCells;
  const hint = el("table-layout-hint");
  hint.hidden = useCells;
  hint.textContent = (large ? "表格较大，请在下方编辑。" : "") + "每行对应表格的一行，列之间用制表符分隔。";
  scroll.replaceChildren();
  if (!useCells) return;

  const table = document.createElement("table");
  const heading = table.createTHead().insertRow();
  heading.append(element("th", "", "行"));
  for (let col = 1; col <= columns; col++) {
    const label = element("th", "", `${col} 列`);
    label.scope = "col";
    heading.append(label);
  }
  const body = table.createTBody();
  rows.forEach((cells, index) => {
    const row = body.insertRow();
    const label = element("th", "", String(index + 1));
    label.scope = "row";
    row.append(label);
    cells.forEach((value, column) => {
      const input = document.createElement("textarea");
      input.rows = 1;
      input.value = value;
      input.readOnly = viewingConfirmed;
      input.setAttribute("aria-label", `第 ${index + 1} 行第 ${column + 1} 列`);
      row.insertCell().append(input);
    });
  });
  scroll.append(table);
  scroll.scrollTop = scroll.scrollLeft = 0;
}

function showWordSource(block) {
  const sources = wordSources();
  const source = sources.find(item => item.block === block) || sources[0];
  if (!source) return;
  wordSourceBlock = source.block;
  el("word-source-position").value = source.block;
  const output = el("word-source-preview");
  const budget = { remaining: 24 };
  clearWordImageUrls();
  if (source.kind !== "table") {
    if (source.kind === "image" && source.images?.length) output.replaceChildren();
    else if (source.kind === "equation") {
      const formula = element("div", "display-formula");
      if (window.WikiFormula) window.WikiFormula.renderFormula(formula, source.text, true);
      else formula.append(element("code", "formula-source", source.text));
      output.replaceChildren(formula);
    } else {
      const paragraph = element(source.kind === "heading" ? "strong" : "p");
      fillWordText(paragraph, source.text, budget);
      output.replaceChildren(paragraph);
    }
    showWordImages(output, source);
    return;
  }
  const table = document.createElement("table");
  table.setAttribute("aria-label", wordLocation(source));
  const body = table.createTBody();
  for (const cells of tableRows(source.text)) {
    const row = body.insertRow();
    for (const cell of cells) fillWordText(row.insertCell(), cell, budget);
  }
  output.replaceChildren(table);
  showWordImages(output, source);
}

async function showPdfPage(page, region = null) {
  const id = current.id;
  pdfRegionOverride = region;
  sourcePage = page;
  el("pdf-source-page").value = page;
  if (page === loadedPage && photoUrl) {
    paintRegion(sourceRegion());
    showCrop();
    return;
  }
  const version = ++sourceRequest;
  loadedPage = null;
  changePhoto(null);
  paintRegion(null);
  const status = el("pdf-source-status");
  status.hidden = false;
  status.textContent = `正在打开第 ${page} 页…`;
  try {
    const response = await request(`/graphs/${id}/pages/${page}`);
    const image = await response.blob();
    if (version !== sourceRequest) return;
    loadedPage = page;
    el("source").alt = `PDF 原文第 ${page} 页`;
    changePhoto(image);
    status.hidden = true;
  } catch (error) {
    if (version !== sourceRequest) return;
    status.textContent = `第 ${page} 页暂时无法打开。${error.message}`;
    controls();
  }
}

function paintRegion(region) {
  el("region").hidden = !region;
  if (region) {
    const {clientWidth, clientHeight, offsetLeft, offsetTop} = el("source");
    Object.assign(el("region").style, {
      left: `${offsetLeft + region.left * clientWidth}px`,
      top: `${offsetTop + region.top * clientHeight}px`,
      width: `${(region.right - region.left) * clientWidth}px`,
      height: `${(region.bottom - region.top) * clientHeight}px`,
    });
  }
}

function stopMarking() {
  marking = false;
  dragStart = null;
  el("photo-frame").classList.remove("marking");
  paintRegion(sourceRegion());
  showCrop();
}

function showCrop() {
  const image = el("source");
  const canvas = el("source-crop");
  const region = sourceRegion();
  canvas.hidden = !(photoUrl && image.complete && image.naturalWidth && region);
  if (canvas.hidden) return;
  const x = Math.max(0, region.left * image.naturalWidth - 12);
  const y = Math.max(0, region.top * image.naturalHeight - 12);
  const width = Math.min(image.naturalWidth, region.right * image.naturalWidth + 12) - x;
  const height = Math.min(image.naturalHeight, region.bottom * image.naturalHeight + 12) - y;
  const scale = Math.min(1, 1040 / Math.max(width, height));
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  canvas.getContext("2d").drawImage(image, x, y, width, height, 0, 0, canvas.width, canvas.height);
}

function inspect(nodeId, focus = false) {
  if (nodeId !== selected) el("pdf-row-review").open = false;
  selected = nodeId;
  evidenceNode = null;
  el("relation-evidence").hidden = true;
  pendingRegion = null;
  pdfRegionOverride = null;
  stopMarking();
  dirty = nodeId === null && focus;
  const nodes = preview.graph.nodes;
  const node = nodes.find(item => item.id === nodeId);
  const suggestion = node?.suggestion;
  for (const button of el("nodes").children) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.node) === nodeId));
  }
  const draftedFromSource = preview.graph.source_origin === "source_review";
  const source = node?.source;
  const isTable = source?.kind === "table";
  const page = source?.page;
  const word = preview.graph.source_origin === "word";
  const pdf = preview.graph.pdf_pages?.length;
  const provenance = source?.block ? `Word ${wordLocation(source)}`
    : page ? `PDF 第 ${page} 页`
    : node?.relation === "source" && draftedFromSource ? "根据原图整理的层级" : labels[node?.relation];
  el("provenance").textContent = node
    ? provenance + (node.needs_review ? " · 待校对" : "")
    : pdf || word ? "补录节点" : "补录原照片中遗漏的文字";
  el("transcription").hidden = !source || word || isTable || (page && node.pdf_content == null);
  if (source) el("transcription").textContent = (
    source.manual ? "首次补录：" :
      draftedFromSource ? "原图整理稿：" : "识别原文："
  ) + source.text;
  el("text").value = node?.text || "";
  el("pdf-content-field").hidden = !(page || source?.block);
  const textInput = el("pdf-content");
  el("table-controls").hidden = !isTable;
  el("table-editor").hidden = true;
  el("document-text").hidden = false;
  el("table-layout-hint").hidden = true;
  el("table-message").textContent = "";
  el("table-message").hidden = true;
  if (!isTable) el("table-scroll").replaceChildren();
  if (page || source?.block) {
    const labels = {equation: "公式（LaTeX）", table: "表格行列", figure: "图注"};
    el("pdf-content-label").textContent = labels[source.kind] || (word ? "段落文字" : "PDF 正文");
    textInput.value = node.pdf_content ?? node.word_content ?? source.text;
    textInput.placeholder = source.kind === "equation" && !source.text
      ? "对照原页补录，或直接核对原页" : "";
    if (isTable) showTableEditor(true);
  }
  showPdfRowReview(node, true);
  refreshFormulaPreview();
  if (pdf) showPdfPage(page || sourcePage || preview.graph.pdf_pages[0]);
  if (word) showWordSource(source?.block || wordSourceBlock);
  const byId = new Map(nodes.map(item => [item.id, item]));
  const isDescendant = item => {
    for (let parent = item.parent; parent !== null; parent = byId.get(parent).parent) {
      if (parent === nodeId) return true;
    }
    return false;
  };
  const candidates = nodes.filter(item => node?.relation !== "title" && item.id !== nodeId && !isDescendant(item));
  const orphanLabel = node?.relation === "title" ? "标题" : "保留未归类";
  el("parent").replaceChildren(new Option(orphanLabel, ""),
    ...candidates.map(item => new Option(item.text, item.id)));
  el("parent").value = node?.parent ?? "";
  el("suggestion").hidden = !suggestion || viewingConfirmed;
  if (suggestion) el("suggestion").textContent = "归类建议 · " + suggestion.reason;
  el("accept").hidden = !suggestion || viewingConfirmed || !candidates.some(item => item.id === suggestion.parent);
  el("review-label").hidden = viewingConfirmed || !node?.needs_review;
  el("reviewed").checked = false;
  el("apply").hidden = viewingConfirmed;
  el("cancel").hidden = viewingConfirmed;
  el("concept-select").value = nodeId ?? "";
  drawConcept(node, nodes);
  updateMindmap();
  controls();
  if (focus) el("text").focus();
}

function element(tag, className, content) {
  const result = document.createElement(tag);
  if (className) result.className = className;
  if (content) result.textContent = content;
  return result;
}

function setGraphView(view) {
  graphView = view;
  const active = preview?.graph.nodes.length ? view : null;
  for (const [name, panel] of [["mindmap", "mindmap-stage"], ["concept", "concept-panel"], ["outline", "outline-panel"]]) {
    el(`${name}-view`).setAttribute("aria-pressed", String(active === name));
    el(panel).hidden = active !== name;
  }
  el("node-help").hidden = active !== "outline";
  if (active === "mindmap") updateMindmap(true);
}

function updateMindmap(fit = false) {
  if (graphView !== "mindmap" || !preview?.graph.nodes.length) return;
  mindmap ??= window.WikiMindmap.mount(el("mindmap-svg"),
    id => {
      if (busy || !canLeave()) return;
      inspect(id);
      if (el("mindmap-branch").value) focusMindmapNode(id);
    },
    scale => {
      const percent = scale * 100;
      el("mindmap-scale").value = `${percent < 10 ? percent.toFixed(1) : Math.round(percent)}%`;
    });
  const branch = el("mindmap-branch").value;
  const visible = mindmap.show(preview.graph, el("mindmap-layout").value, fit, branch);
  const total = preview.graph.nodes.length;
  el("mindmap-summary").textContent = branch ? `${visible} / ${total} 个节点` : `${total} 个节点`;
  mindmap.select(selected);
}

function focusMindmapNode(id) {
  if (graphView !== "mindmap" || !mindmap || mindmap.select(id, true)) return;
  el("mindmap-branch").value = "";
  updateMindmap(true);
  mindmap.select(id, true);
}

function focusConcept(id, moveFocus = false) {
  if (!canLeave()) return;
  inspect(id);
  if (moveFocus) el("concept-map").querySelector(".concept-focus")?.focus();
}

function highlightEvidence(node) {
  evidenceNode = node.id;
  const output = el("relation-evidence");
  output.hidden = false;
  output.textContent = "关系依据 · " + node.source.text;
  if (node.source.page || node.source.block) {
    if (node.source.page) showPdfPage(node.source.page);
    else showWordSource(node.source.block);
    el("source-heading").scrollIntoView({block: "start"});
    return;
  }
  paintRegion(sourceRegion());
  showCrop();
  (photoUrl ? output : el("photo-absent")).scrollIntoView({block: "nearest"});
}

function editConcept(link, remove = false) {
  if (!conceptLinks || viewingConfirmed || dirty) return;
  perform(async () => {
    const next = await json(`/graphs/${current.id}/links`, {body: {
      revision: current.revision, link, remove
    }});
    await show(next);
    await refreshLibrary();
    notice(remove ? "关系已移除。" : "关系已写入待确认草稿。");
  });
}

function drawConcept(node, nodes) {
  const map = el("concept-map");
  const details = el("concept-edges");
  const index = el("concept-index");
  const add = el("add-concept");
  add.open = false;
  index.open = false;
  if (!node) {
    map.replaceChildren(element("p", "concept-empty", nodes.length
      ? "保存文字后即可连接其他节点。" : "先从原图补录第一条文字。"));
    index.hidden = add.hidden = true;
    return;
  }
  const byId = new Map(nodes.map(item => [item.id, item]));
  const semantic = (preview.graph.links || []).filter(link => link.source === node.id || link.target === node.id);
  const outline = [];
  if (node.parent !== null) outline.push({source: node.parent, target: node.id});
  for (const child of nodes) {
    if (child.parent === node.id) outline.push({source: node.id, target: child.id});
  }
  const edges = [...semantic, ...outline.filter(link => !semantic.some(edge =>
    (edge.source === link.source && edge.target === link.target) ||
    (edge.source === link.target && edge.target === link.source)))];
  const left = element("div", "concept-lane concept-in");
  const right = element("div", "concept-lane concept-out");
  const hub = element("div", "concept-focus");
  hub.append(element("span", "", node.text));
  hub.title = node.text;
  hub.tabIndex = -1;
  for (const edge of edges) {
    const inbound = edge.target === node.id;
    const neighbor = byId.get(inbound ? edge.source : edge.target);
    const label = linkKinds[edge.kind] || "包含";
    const card = element("button", "concept-neighbor");
    card.type = "button";
    card.title = neighbor.text;
    card.setAttribute("aria-label", inbound ? `${neighbor.text} · ${label} · ${node.text}`
                                           : `${node.text} · ${label} · ${neighbor.text}`);
    card.append(element("span", "", neighbor.text));
    card.addEventListener("click", () => focusConcept(neighbor.id, true));
    const wire = element("div", edge.kind ? "concept-wire" : "concept-wire outline");
    if (edge.kind) {
      const evidence = element("button", "", label);
      evidence.type = "button";
      evidence.setAttribute("aria-label", "查看关系依据 · " + card.getAttribute("aria-label"));
      evidence.addEventListener("click", () => highlightEvidence(byId.get(edge.evidence)));
      wire.append(evidence);
    } else {
      wire.setAttribute("aria-hidden", "true");
      wire.append(element("span", "", label));
    }
    const branch = element("div", "concept-branch");
    branch.append(...(inbound ? [card, wire] : [wire, card]));
    (inbound ? left : right).append(branch);
  }
  map.replaceChildren(left, hub, right);
  index.hidden = !semantic.length;
  details.replaceChildren(...semantic.map(link => {
    const item = element("li");
    item.append(element("span", "", `${byId.get(link.source).text} → ${linkKinds[link.kind]} → ${byId.get(link.target).text}`));
    const evidence = element("button", "", "查看依据");
    evidence.type = "button";
    evidence.addEventListener("click", () => highlightEvidence(byId.get(link.evidence)));
    item.append(evidence);
    if (conceptLinks && !viewingConfirmed) {
      const remove = element("button", "", "移除");
      remove.type = "button";
      remove.addEventListener("click", () => editConcept(link, true));
      item.append(remove);
    }
    return item;
  }));
  const sources = nodes.filter(item => item.source);
  add.hidden = !conceptLinks || viewingConfirmed || nodes.length < 2 || !sources.length;
  if (!add.hidden) {
    el("link-kind").replaceChildren(...Object.entries(linkKinds).map(([key, label]) => new Option(label, key)));
    el("link-target").replaceChildren(...nodes.filter(item => item.id !== node.id).map(item =>
      new Option(item.text, item.id)));
    el("link-evidence").replaceChildren(...sources.map(item => new Option(item.text, item.id)));
    if (node.source) el("link-evidence").value = node.id;
  }
}

async function show(next, confirmed = false) {
  const revision = confirmed ? next.confirmed_revision : next.revision;
  const [value, ignored] = await Promise.all([
    json(`/graphs/${next.id}/preview?revision=${revision}&confirmed=${confirmed}`),
    canIgnoreOCR && !confirmed && OCR_ORIGINS.has(next.graph.source_origin)
      ? json(`/graphs/${next.id}/ignored-ocr?revision=${revision}`) : []
  ]);
  const differentNote = current?.id !== next.id;
  const keep = current?.id === next.id && value.graph.nodes.some(node => node.id === selected);
  current = next;
  viewingConfirmed = confirmed;
  preview = value;
  const pdfPages = value.graph.pdf_pages || [];
  const word = value.graph.source_origin === "word";
  if (differentNote) {
    ++sourceRequest;
    sourcePage = loadedPage = null;
    wordSourceBlock = null;
    clearWordImageUrls();
    el("word-source-preview").replaceChildren();
    changePhoto(null);
  }
  el("pdf-source-status").hidden = true;
  el("pdf-source-controls").hidden = !pdfPages.length;
  el("pdf-source-jump").hidden = !pdfPages.length && !word;
  el("pdf-source-jump").textContent = word ? "查看原文" : "查看原页";
  el("word-source").hidden = !word;
  el("source-heading").textContent = word ? "Word 原文" : pdfPages.length ? "PDF 原页" : "原图";
  if (word) {
    el("word-source-position").replaceChildren(...wordSources().map(source => {
      const names = {equation: "公式", image: source.images?.[0]?.alt || "图片"};
      const excerpt = source.kind === "table" ? "" : " · " + (names[source.kind] ||
        source.text.replace(/\\\([^\n]*?\\\)/g, "〔公式〕").replace(/\s+/g, " ").slice(0, 48));
      return new Option(wordLocation(source) + excerpt, source.block);
    }));
  }
  if (!pdfPages.length) el("source").alt = "原笔记照片";
  el("pdf-source-page").replaceChildren(...pdfPages.map(page => new Option(`第 ${page} 页`, page)));
  tabValue("wiki-graph-active", current.id);
  el("workspace").hidden = false;
  el("ignored-ocr").hidden = !ignored.length;
  el("ignored-ocr-node").replaceChildren(...ignored.map(node => new Option(node.text, node.id)));
  const title = value.graph.nodes.find(node => node.relation === "title");
  const empty = value.graph.nodes.length === 0;
  const name = empty ? "待补录照片" : "笔记图谱";
  el("review-title").textContent = title?.text || name;
  const isDraft = !confirmed && hasPending(next);
  if (inAgent && !libraryMode) graphLibraryLink(isDraft);
  el("revision").textContent = isDraft
    ? `待核对的草稿 v${revision}` : `已确认版本 v${next.confirmed_revision}`;
  const warning = word ? (value.graph.word_partial
    ? "有些公式、图片或其他内容需要对照原 Word 文件。"
    : "请选择节点核对原段落或表格。") : pdfPages.length
    ? value.graph.incomplete_ocr ? "部分扫描文字可能遗漏，请对照 PDF 原页补录。"
      : "请选择节点核对章节、表格和公式。"
    : empty
    ? "还没有文字节点。可框选原图区域并补录，保存后再核对。"
    : value.graph.source_origin === "manual_photo"
      ? "此草稿由你根据原图补录。请对照原图核对是否还有遗漏。"
      : value.graph.incomplete_ocr
    ? "检测到部分笔迹未被识别。请对照原图检查遗漏和公式。"
    : value.graph.source_origin === "source_review"
      ? "此版本根据原图整理。请选择节点核对手写公式和旁注。"
      : isDraft && OCR_ORIGINS.has(value.graph.source_origin)
        ? "确认前请对照原图检查公式、旁注和漏字。发现遗漏可用「补录文字」。"
        : "";
  el("recognition-warning").hidden = !warning;
  el("recognition-warning").textContent = warning;
  el("view-switch").hidden = empty;
  el("concept-select").parentElement.hidden = empty;
  el("concept-key").hidden = empty;
  const branchSelect = el("mindmap-branch");
  const lastBranch = differentNote ? "" : branchSelect.value;
  const parentIds = new Set(value.graph.nodes.map(node => node.parent));
  const branches = value.graph.nodes.filter(node => node.id !== title?.id &&
    (node.parent == null || node.parent === title?.id) && parentIds.has(node.id));
  el("mindmap-branch-control").hidden = !branches.length;
  branchSelect.replaceChildren(new Option("整张图", ""), ...branches.map(node => new Option(node.text, node.id)));
  if (branches.some(node => String(node.id) === lastBranch)) branchSelect.value = lastBranch;
  setGraphView(graphView);
  el("node-help").textContent = confirmed
    ? "选择节点，查看已确认的文字和原图区域。" : "选择节点，在下方校对文字和归属。";
  if (graphUrl) URL.revokeObjectURL(graphUrl);
  const png = Uint8Array.from(atob(value.image), char => char.charCodeAt(0));
  graphUrl = URL.createObjectURL(new Blob([png], {type: "image/png"}));
  el("drawing").src = graphUrl;
  el("nodes").replaceChildren(...value.boxes.map(box => {
    const node = value.graph.nodes.find(item => item.id === box.node);
    const button = document.createElement("button");
    button.type = "button";
    button.className = node.suggestion && isDraft ? "graph-node suggested" : "graph-node";
    button.dataset.node = box.node;
    button.setAttribute("aria-label", node.text);
    place(button, box.x, box.y, box.width, box.height);
    button.addEventListener("click", () => { if (canLeave()) inspect(box.node); });
    return button;
  }));
  el("concept-select").replaceChildren(new Option("选择节点", ""), ...value.graph.nodes.map(node =>
    new Option(node.text, node.id)));
  const degree = new Map();
  for (const link of value.graph.links || []) {
    for (const id of [link.source, link.target]) degree.set(id, (degree.get(id) || 0) + 1);
  }
  const first = [...degree.keys()].sort((a, b) => degree.get(b) - degree.get(a))[0];
  inspect(keep ? selected : first ?? title?.id ?? value.graph.nodes[0]?.id ?? null);
  if (differentNote) {
    el("workspace").scrollIntoView({block: "start"});
    const stage = el("mindmap-stage");
    if (!stage.hidden && stage.getBoundingClientRect().bottom > window.innerHeight) {
      stage.closest(".graph-surface").scrollIntoView({block: "start"});
    }
  }
}

function importSelectedPhoto() {
  const file = el("photo").files[0];
  if (!file || !connected || busy) return;
  if (!canLeave()) {
    el("import-button").hidden = false;
    return;
  }
  perform(async () => {
    const manual = !photoOcr || (manualPhotoImport && el("manual-import").checked);
    try {
      if (file.size > 12 * 1024 * 1024) throw new Error("照片超过 12 MB。");
      el("import-button").hidden = true;
      notice(manual ? `正在打开「${file.name}」…`
        : `正在本机识别「${file.name}」。内容较多的照片可能需要等一两分钟。`);
      const next = await json(manual ? "/graphs/photo?manual=true" : "/graphs/photo", {file});
      tabValue("wiki-graph-active", next.id);
      el("import").reset();
      el("import-button").textContent = "重试识别";
      notice("草稿已写入本地，正在加载预览…");
      await refreshLibrary();
      await show(next);
      changePhoto(file);
      el("drafts").value = next.id;
      notice(!next.graph.nodes.length ? "待补录草稿已生成。" : next.graph.incomplete_ocr
        ? "草稿已生成。检测到识别遗漏，请对照原图核对，或从草稿列表打开原图整理稿。"
        : "草稿已生成。请选择节点核对识别文字和归属。");
    } catch (error) {
      el("import-button").hidden = !el("photo").files.length;
      throw error;
    }
  });
}

el("photo").addEventListener("change", importSelectedPhoto);
el("manual-import").addEventListener("change", event => {
  el("import-button").textContent = event.target.checked ? "打开原图" : "重试识别";
});
el("import").addEventListener("submit", event => {
  event.preventDefault();
  importSelectedPhoto();
});
el("pdf-import").addEventListener("submit", event => {
  event.preventDefault();
  const file = el("pdf-file").files[0];
  if (!file || !connected || !canImportPdf || busy || !canLeave()) return;
  perform(async () => {
    if (file.size > 20 * 1024 * 1024) throw new Error("PDF 超过 20 MB。");
    const options = new URLSearchParams({name: file.name, pages: el("pdf-pages").value.trim(),
                                        formulas: el("pdf-formulas").value.trim()});
    notice(`正在本机读取「${file.name}」。扫描或公式较多时需要多等一会。`);
    const next = await json(`/graphs/pdf?${options}`, {file, timeoutMs: PDF_TIMEOUT_MS});
    tabValue("wiki-graph-active", next.id);
    event.target.reset();
    await refreshLibrary();
    await show(next);
    el("drafts").value = next.id;
    notice("PDF 草稿已生成。点击节点可定位到原页。");
  });
});
el("pdf-source-page").addEventListener("change", event => showPdfPage(Number(event.target.value)));
el("word-source-position").addEventListener("change", event => showWordSource(Number(event.target.value)));
el("word-import").addEventListener("submit", event => {
  event.preventDefault();
  const file = el("word-file").files[0];
  if (!file || !connected || !canImportWord || busy || !canLeave()) return;
  perform(async () => {
    if (file.size > 20 * 1024 * 1024) throw new Error("Word 文件超过 20 MB。");
    const options = new URLSearchParams({name: file.name});
    notice(`正在本机读取「${file.name}」…`);
    const next = await json(`/graphs/word?${options}`, {file, timeoutMs: 35_000});
    tabValue("wiki-graph-active", next.id);
    event.target.reset();
    await refreshLibrary();
    await show(next);
    el("drafts").value = next.id;
    notice("Word 草稿已生成。点击节点可定位到原段落或表格。");
  });
});
el("pdf-source-jump").addEventListener("click", () => el("source-heading").scrollIntoView({block: "start"}));
el("saved").addEventListener("change", controls);
el("drafts").addEventListener("change", controls);
for (const view of ["mindmap", "concept", "outline"]) {
  el(`${view}-view`).addEventListener("click", () => setGraphView(view));
}
el("mindmap-layout").addEventListener("change", () => updateMindmap(true));
el("mindmap-branch").addEventListener("change", event => {
  const branch = Number(event.target.value);
  if (branch) inspect(branch);
  else updateMindmap(true);
});
el("mindmap-fit").addEventListener("click", () => {
  el("mindmap-branch").value = "";
  updateMindmap(true);
  mindmap?.fitAll();
});
el("mindmap-smaller").addEventListener("click", () => mindmap?.zoom(1 / 1.25));
el("mindmap-larger").addEventListener("click", () => mindmap?.zoom(1.25));
el("mindmap-fullscreen").hidden = !document.fullscreenEnabled;
el("mindmap-fullscreen").addEventListener("click", async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await el("mindmap-stage").requestFullscreen();
  } catch {
    notice("浏览器暂时无法打开全屏。", true);
  }
});
document.addEventListener("fullscreenchange", () => {
  el("mindmap-fullscreen").textContent = document.fullscreenElement ? "退出全屏" : "全屏";
});
el("next-review").addEventListener("click", () => {
  const nodes = preview.graph.nodes;
  const start = nodes.findIndex(node => node.id === selected) + 1;
  const next = nodes.slice(start).find(node => node.needs_review) ?? nodes.find(node => node.needs_review);
  if (next) {
    inspect(next.id, true);
    focusMindmapNode(next.id);
  }
});
el("concept-select").addEventListener("change", event => {
  if (event.target.value) focusConcept(Number(event.target.value));
  focusMindmapNode(selected);
});
el("concept-form").addEventListener("submit", event => {
  event.preventDefault();
  editConcept({source: selected, kind: el("link-kind").value, target: Number(el("link-target").value),
               evidence: Number(el("link-evidence").value)});
});
el("source").addEventListener("load", () => {
  paintRegion(sourceRegion());
  showCrop();
});
window.addEventListener("resize", () => paintRegion(sourceRegion()));
async function openSavedGraph(id) {
  const next = await json(`/graphs/${id}`);
  await show(next, hasPending(next));
}

el("open").addEventListener("click", () => {
  if (!canLeave()) return;
  perform(() => openSavedGraph(el("saved").value));
});
el("open-draft").addEventListener("click", () => {
  if (!canLeave()) return;
  perform(async () => show(await json(`/graphs/${el("drafts").value}`)));
});
function askToDelete(list, scope, trigger = null) {
  const option = el(list).selectedOptions[0];
  if (!option?.value || !canLeave()) return;
  perform(async () => {
    const id = option.value;
    const path = `/graphs/${id}`;
    const state = await json(path);
    const shownRevision = scope === "draft" ? state.revision : state.confirmed_revision;
    if (Number(option.dataset.revision) !== shownRevision ||
        (scope === "draft" && !hasPending(state))) {
      await refreshLibrary();
      throw new Error("图谱已更新，请重新选择后再删除。");
    }
    const draft = scope === "draft";
    const effect = draft && state.confirmed_revision
      ? "将丢弃待确认的修改，保留已确认图谱。"
      : !draft && hasPending(state)
        ? "已确认版本和待确认草稿会一并删除，删除后无法恢复。"
        : "删除后无法恢复。";
    el("delete-title").textContent = draft ? "删除草稿" : "删除图谱";
    el("delete-description").textContent = `「${option.textContent}」${effect}`;
    pendingRemoval = {id, list, path, trigger, payload: {
      scope, revision: state.revision, confirmed_revision: state.confirmed_revision,
    }};
    el("delete-dialog").showModal();
  });
}

function clearDeletedGraph() {
  ++sourceRequest;
  current = preview = selected = null;
  sourcePage = loadedPage = wordSourceBlock = null;
  pendingRegion = null;
  viewingConfirmed = false;
  stopMarking();
  changePhoto(null);
  clearWordImageUrls();
  if (graphUrl) URL.revokeObjectURL(graphUrl);
  graphUrl = null;
  el("drawing").removeAttribute("src");
  el("workspace").hidden = true;
  tabValue("wiki-graph-active", "");
}

el("delete-saved").addEventListener("click", () => askToDelete("saved", "graph"));
el("delete-draft").addEventListener("click", () => askToDelete("drafts", "draft"));
el("delete-cancel").addEventListener("click", () => el("delete-dialog").close());
el("delete-dialog").addEventListener("close", () => {
  if (!pendingRemoval) return;
  const {list, trigger} = pendingRemoval;
  pendingRemoval = null;
  const button = trigger || el(list === "saved" ? "delete-saved" : "delete-draft");
  (button.disabled ? el(list) : button).focus();
});
el("delete-confirm").addEventListener("click", () => {
  if (!el("delete-dialog").open || !pendingRemoval) return;
  const {id, list, path, payload} = pendingRemoval;
  pendingRemoval = null;
  el("delete-dialog").close();
  perform(async () => {
    let next;
    try {
      next = await json(path + "/delete", {body: payload});
    } catch (error) {
      if ([404, 409].includes(error.status)) await refreshLibrary();
      throw error;
    }
    if (current?.id === id) {
      if (next) await show(next);
      else clearDeletedGraph();
    }
    await refreshLibrary();
    (libraryMode ? el("graph-library-tabs").querySelector('[aria-current="page"]') : el(list)).focus();
    notice(next ? "草稿已删除，已确认图谱已保留。"
      : payload.scope === "draft" ? "草稿已删除。" : "图谱已删除。");
  });
});
el("restore").addEventListener("change", event => {
  const file = event.target.files[0];
  if (!file) return;
  perform(async () => {
    event.target.value = "";
    if (file.size > 12 * 1024 * 1024) throw new Error("照片超过 12 MB。");
    const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", await file.arrayBuffer()));
    const hex = Array.from(hash, byte => byte.toString(16).padStart(2, "0")).join("");
    if (hex !== current.graph.source_sha256) throw new Error("请选择导入时使用的同一张照片。");
    changePhoto(file);
  });
});
el("view").addEventListener("click", () => perform(async () => {
  const next = await json(`/graphs/${current.id}`);
  await show(next, !viewingConfirmed && hasPending(next));
}));
el("add").addEventListener("click", () => inspect(null, true));
async function updateOCRVisibility(nodeId, restore) {
  if (!nodeId || dirty || viewingConfirmed) return;
  const next = await json(`/graphs/${current.id}/ignored-ocr`, {body: {
    revision: current.revision, node_id: nodeId, restore
  }});
  if (restore) selected = nodeId;
  await show(next);
  await refreshLibrary();
  notice(restore ? "文字已恢复。" : "已从图谱忽略。可以在下方恢复。");
}
el("ignore-ocr").addEventListener("click", () => perform(() => updateOCRVisibility(selected, false)));
el("restore-ocr").addEventListener("click", () => perform(() =>
  updateOCRVisibility(Number(el("ignored-ocr-node").value), true)));
el("mark-source").addEventListener("click", () => {
  if (!photoUrl || !el("source").naturalWidth) {
    notice("原图还在加载，请稍后重试。", true);
    return;
  }
  marking = true;
  evidenceNode = null;
  el("relation-evidence").hidden = true;
  el("photo-frame").classList.add("marking");
  el("photo-frame").scrollIntoView({block: "nearest"});
  controls();
  notice("在原图上从区域的一角拖到另一角。按 Esc 可取消框选。");
});
function imagePoint(event) {
  const rect = el("source").getBoundingClientRect();
  const unit = value => Math.min(1, Math.max(0, value));
  return {x: unit((event.clientX - rect.left) / rect.width),
          y: unit((event.clientY - rect.top) / rect.height), width: rect.width, height: rect.height};
}
function selectionBox(point) {
  return {left: Math.min(dragStart.x, point.x), top: Math.min(dragStart.y, point.y),
          right: Math.max(dragStart.x, point.x), bottom: Math.max(dragStart.y, point.y)};
}
el("source").addEventListener("pointerdown", event => {
  if (!marking || busy || !event.isPrimary || event.button !== 0) return;
  el("source").setPointerCapture(event.pointerId);
  dragStart = imagePoint(event);
});
el("source").addEventListener("pointermove", event => {
  if (marking && dragStart && event.isPrimary) paintRegion(selectionBox(imagePoint(event)));
});
el("source").addEventListener("pointerup", event => {
  if (!marking || !dragStart || !event.isPrimary) return;
  const point = imagePoint(event);
  const box = selectionBox(point);
  if ((box.right - box.left) * point.width < 3 || (box.bottom - box.top) * point.height < 3) {
    dragStart = null;
    paintRegion(sourceRegion());
    notice("框选区域过小，请重新拖动。", true);
    return;
  }
  pendingRegion = box;
  dirty = true;
  stopMarking();
  controls();
  notice("已框选原图区域。填写节点文字并应用修改。");
});
el("source").addEventListener("pointercancel", () => {
  if (!marking) return;
  stopMarking();
  controls();
  notice("已取消本次框选。");
});
window.addEventListener("keydown", event => {
  if (event.key === "Escape" && marking) {
    stopMarking();
    controls();
    notice("已取消本次框选。");
  }
});
el("editor").addEventListener("input", () => { dirty = true; controls(); });
function documentContentChanged() {
  const text = el("pdf-content");
  const tooLong = !el("table-controls").hidden &&
    text.value.length > text.maxLength && Array.from(text.value).length > text.maxLength;
  const status = el("table-message");
  status.textContent = tooLong ? "表格内容超出 12,000 字，请缩短后保存。" : "";
  status.hidden = !tooLong;
  if (current?.graph.source_origin === "pdf") {
    showPdfRowReview(preview.graph.nodes.find(node => node.id === selected), false);
  }
  clearTimeout(formulaPreviewTimer);
  formulaPreviewTimer = setTimeout(refreshFormulaPreview, 140);
}
el("pdf-content").addEventListener("input", documentContentChanged);
for (const [side, key] of [["before", "previous"], ["after", "next"]]) {
  el(`pdf-row-${side}-source`).addEventListener("click", () => {
    const source = rowJoin?.[key];
    if (!source) return;
    showPdfPage(source.page, source.region);
    el("source-heading").scrollIntoView({block: "start"});
  });
}
el("pdf-join-row").addEventListener("change", event => {
  el("pdf-row-title").textContent = event.target.checked ? "核对跨页断行（待保存）" : "核对跨页断行";
});
el("table-source").addEventListener("click", () => {
  const source = preview.graph.nodes.find(node => node.id === selected)?.source;
  if (!source || source.kind !== "table") return;
  if (source.block) showWordSource(source.block);
  else if (source.page) showPdfPage(source.page);
  const crop = el("source-crop");
  const target = source.page && !crop.hidden ? crop : el("source-heading");
  target.scrollIntoView({block: "start"});
});
el("table-mode").addEventListener("click", () => {
  showTableEditor(el("table-editor").hidden);
  if (el("table-editor").hidden) el("pdf-content").focus();
  else el("table-scroll").querySelector("textarea")?.focus();
});
el("table-editor").addEventListener("input", event => {
  const cell = event.target;
  const withoutSeparators = value => value.replace(/[\t\n]+/g, " ");
  const value = withoutSeparators(cell.value);
  if (value !== cell.value) {
    const start = withoutSeparators(cell.value.slice(0, cell.selectionStart)).length;
    const end = withoutSeparators(cell.value.slice(0, cell.selectionEnd)).length;
    cell.value = value;
    cell.setSelectionRange(start, end);
  }
  el("pdf-content").value = Array.from(el("table-scroll").querySelectorAll("tbody tr"), row =>
    Array.from(row.querySelectorAll("textarea"), input => input.value).join("\t")).join("\n");
  documentContentChanged();
});
el("cancel").addEventListener("click", () => inspect(selected ?? preview.graph.nodes[0]?.id ?? null));
el("accept").addEventListener("click", () => {
  const node = preview.graph.nodes.find(item => item.id === selected);
  el("parent").value = node.suggestion.parent;
  dirty = true;
  controls();
  el("apply").focus();
});
el("editor").addEventListener("submit", event => {
  event.preventDefault();
  if (el("apply").disabled) return;
  perform(async () => {
    const next = await json(`/graphs/${current.id}/edit`, {body: {
      revision: current.revision, node_id: selected, text: el("text").value,
      parent: el("parent").value ? Number(el("parent").value) : null,
      reviewed: el("reviewed").checked,
      ...(el("pdf-content-field").hidden ? {} : {
        [current.graph.source_origin === "word" ? "word_content" : "pdf_content"]: el("pdf-content").value
      }),
      ...(rowJoin ? {pdf_join_row: el("pdf-join-row").checked ? rowJoin.first : null} : {}),
      ...(pendingRegion ? {manual_source: {region: pendingRegion, source_sha256: current.graph.source_sha256}} : {})
    }});
    selected ??= next.graph.nodes.at(-1).id;
    await show(next);
    await refreshLibrary();
    notice("草稿已更新。");
  });
});
el("confirm").addEventListener("click", () => perform(async () => {
  if (dirty || viewingConfirmed) return;
  const next = await json(`/graphs/${current.id}/confirm`, {body: {revision: current.revision}});
  await show(next);
  await refreshLibrary();
  notice(`已保存 v${next.confirmed_revision}，可在个人图谱库重新打开或下载 PDF。`);
}));
el("download").addEventListener("click", () => perform(async () => {
  const revision = current.confirmed_revision;
  const pdf = await request(`/graphs/${current.id}/pdf?revision=${revision}`);
  downloadFile(await pdf.blob(), `wiki-graph-v${revision}.pdf`);
}));
el("download-md").addEventListener("click", () => perform(async () => {
  const draft = !viewingConfirmed && hasPending(current);
  const revision = draft ? current.revision : current.confirmed_revision;
  const state = draft ? "-draft" : "";
  const { document: markdown } = window.WikiMindmap.graphMarkdown(preview.graph, linkKinds);
  const base = `wiki-graph-v${revision}${state}`;
  const names = wordImageNames(preview.graph);
  if (!names.length) {
    downloadFile(new Blob([markdown], {type: "text/markdown;charset=utf-8"}), base + ".md");
    return;
  }
  const images = await Promise.all(names.map(async name => {
    const response = await request(wordImagePath(current.id, name));
    return [name, new Uint8Array(await response.arrayBuffer())];
  }));
  const zip = window.WikiMindmap.wordMarkdownZip(markdown, images);
  downloadFile(new Blob([zip], {type: "application/zip"}), base + ".zip");
}));

function downloadFile(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

if (token || privateEntry) {
  const entry = new URLSearchParams(location.search);
  let entryControl;
  perform(async () => {
    try {
      await refreshLibrary();
    } catch (error) {
      connection(error.message, true);
      return;
    }
    connected = true;
    const capabilities = await json("/graphs/capabilities").catch(() => ({}));
    manualRegions = capabilities.manual_source_regions === true;
    manualPhotoImport = capabilities.manual_photo_import === true;
    photoOcr = capabilities.photo_ocr !== false;
    el("manual-import-option").hidden = !manualPhotoImport || !photoOcr;
    conceptLinks = capabilities.concept_links === true;
    canIgnoreOCR = capabilities.ignore_ocr === true;
    canImportPdf = capabilities.pdf_import === true;
    canImportWord = capabilities.word_import === true;
    el("word-import-option").hidden = !canImportWord;
    el("pdf-import-option").hidden = !canImportPdf;
    if (canImportPdf) el("pdf-pages-hint").textContent =
      `每次最多导入 ${capabilities.pdf_page_limit} 页。填写公式页可转写这些页的印刷公式。`;
    linkKinds = capabilities.link_labels || {};
    canDelete = capabilities.delete_graphs === true;
    const focus = entry.get("focus");
    if (libraryMode) {
      connection("");
      entryControl = el("graph-library-tabs").querySelector('[aria-current="page"]');
      return;
    }
    connection(privateEntry ? "已连接私有图谱库"
      : canImportWord ? "已连接本机 · 文件在本地读取"
      : canImportPdf ? "已连接本机 · 照片和 PDF 均在本地读取" : "已连接本地工作台 · 选图后开始离线识别");
    const wantsDraft = entry.has("draft");
    const requested = entry.get(wantsDraft ? "draft" : "graph");
    const format = entry.get("import");
    if (requested !== null) {
      if (inAgent) entryControl = graphLibraryLink(wantsDraft);
      const list = el(wantsDraft ? "drafts" : "saved");
      if (requested && [...list.options].some(option => option.value === requested)) {
        list.value = requested;
        if (wantsDraft) await show(await json(`/graphs/${requested}`));
        else await openSavedGraph(requested);
        entryControl = el("review-title");
      } else {
        notice(wantsDraft ? "这份草稿已更新，请从待确认草稿重新选择。"
          : "找不到这份已确认图谱，请从图谱库重新选择。", true);
        if (!inAgent) entryControl = list;
      }
      return;
    }
    if (format === "photo" || format === "pdf" || format === "word") {
      if (format === "photo") entryControl = el("photo");
      else if (format === "pdf" ? canImportPdf : canImportWord) {
        el(`${format}-import-option`).open = true;
        entryControl = el(`${format}-file`);
      } else {
        notice("当前本机服务未启用此文件格式。", true);
        entryControl = el("photo");
      }
      return;
    }
    if (focus === "library" || focus === "drafts") {
      entryControl = el(focus === "drafts" ? "drafts" : "saved");
      return;
    }
    const active = tabValue("wiki-graph-active");
    if (active) {
      try {
        await show(await json(`/graphs/${active}`));
        for (const list of ["saved", "drafts"]) {
          if ([...el(list).options].some(option => option.value === active)) el(list).value = active;
        }
      } catch (error) {
        if (error.status !== 404) throw error;
        tabValue("wiki-graph-active", "");
      }
    }
  }).then(() => {
    if (!entryControl) return;
    if (entryControl.id === "review-title") entryControl.tabIndex = -1;
    entryControl.focus({preventScroll: true});
    entryControl.scrollIntoView({block: "nearest"});
  });
} else {
  controls();
  connection("此页面缺少本地授权，请打开启动终端显示的完整链接。", true);
}

window.addEventListener("pageshow", event => {
  if (event.persisted && libraryMode && connected) perform(refreshLibrary);
});
