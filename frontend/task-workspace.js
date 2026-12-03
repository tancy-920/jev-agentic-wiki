"use strict";

const el = id => document.getElementById(id);
const labels = {
  queued: "排队中", running: "运行中", waiting_user: "等待修订",
  waiting_approval: "等待审批", blocked: "已暂停", completed: "已完成",
  failed: "任务失败", cancelled: "已取消", interrupted: "上次运行已中断"
};
const errors = Object.assign(Object.create(null), {
  approval_denied: "已拒绝生成草稿。",
  user_cancelled: "已停止此任务。已生成的旧版产物仍可下载。",
  task_source_binding_changed: "来源版本已变化，请启动新任务。",
  agent_local_tool_unavailable: "暂时无法读取本机资料，请稍后重试。",
  task_model_calls_exhausted: "本次演练额度已用完，请启动新任务。",
  task_iterations_exhausted: "本轮步骤额度已用完。",
  task_not_resumable: "任务状态已变化，请查看当前状态。",
  exact_pending_proposal_decision_required: "审批内容已变化，请查看当前提案。",
  select_supported_diagram_goal: "请从工作台选择一个可用的演练题目。",
  diagram_not_accepted: "本次图解未完成核验，未交付产物。",
  acceptance_record_unavailable: "实测记录或图解文件已变化，暂时无法读取。",
  workspace_benchmark_already_started: "该验收已提交，请查看进度或结果。",
  no_public_paper_evidence_for_diagram: "本机没有找到对应的公开论文。可换用已入库的论文标题或 Wiki 术语再试。",
  public_diagram_preview_changed: "题目、原文或计划已变化，请重新查找原文。",
  public_diagram_reprepare_source_unavailable: "原任务的状态已变化，请从任务详情重新打开。",
  public_workspace_authorization_required: "这份计划尚未获得本机授权。",
  public_workspace_run_in_progress: "另一个图解任务正在运行，请等它结束后再试。",
  public_workspace_run_unavailable: "当前工作台正在关闭，请重新打开工作台。",
  project_api_paused_explicit_resume_required: "项目已暂停模型 API。本机预览和历史记录仍可使用。",
  local_task_authorization_required: "访问码缺失或已失效，请打开最新的完整启动链接，或输入访问码。",
  task_not_found: "当前任务不可用，请启动新任务。"
});
const storage = (() => {
  const values = new Map();
  return {
    getItem(key) { try { return window.sessionStorage.getItem(key); } catch { return values.get(key); } },
    setItem(key, value) { values.set(key, value); try { window.sessionStorage.setItem(key, value); } catch {} },
    removeItem(key) { values.delete(key); try { window.sessionStorage.removeItem(key); } catch {} },
  };
})();
const fragment = location.hash.slice(1);
const desktopCredentialKey = "jev-desktop-workspace-token";
const desktopEntry = document.body.hasAttribute("data-desktop-entry");
const privateEntry = document.body.hasAttribute("data-private-entry");
function desktopCredential() {
  try { return desktopEntry ? localStorage.getItem(desktopCredentialKey) : null; } catch { return null; }
}
let token = null, connected = false;
const lastTaskKey = "jev-workspace-last-task";
const lastTask = (() => {
  try { return JSON.parse(localStorage.getItem(lastTaskKey)); }
  catch { return null; }
})();
const session = storage.getItem("wiki-task-session") || lastTask?.session || crypto.randomUUID();
storage.setItem("wiki-task-session", session);
let taskId = storage.getItem("wiki-task-id") || (session === lastTask?.session ? lastTask.taskId : null);
let task, timer, busy = false, generation = 0;
let outputKey = "", previewUrl = null;
const narrow = matchMedia("(max-width: 680px)");
const acceptance = el("acceptance");
const acceptanceStart = el("acceptance-start"), acceptanceStop = el("acceptance-stop");
const acceptancePath = "/acceptance/diagram";
const acceptanceSelection = el("acceptance-selection");
let acceptanceVersion = 0, acceptancePreview = null, acceptanceTimer, acceptanceBusy = false;
const publicDiagram = el("public-diagram"), publicForm = el("public-question-form");
const publicInput = el("public-question-input"), publicConfirm = el("public-diagram-confirm");
const publicStatus = el("public-diagram-status");
const workspaceSections = el("workspace-sections");
const workspaceAgent = el("workspace-agent");
const workbenchOverview = el("workbench-overview");
const overviewGraphCount = el("overview-graph-count");
const workspaceSearch = el("workspace-search");
const focusTool = document.body.dataset.focusTool;
const savedRunLink = document.body.hasAttribute("data-saved-run-link");
const publicRun = el("public-run"), publicRunBundle = el("public-run-bundle");
const publicRunStart = el("public-run-start"), publicRunStop = el("public-run-stop");
const publicRunContinuation = el("public-run-continuation");
const publicRunKey = "jev-public-diagram-bundle";
const publicRunList = el("public-run-list"), publicRunListStatus = el("public-run-list-status");
const publicRunSearch = el("public-run-search"), publicRunFilter = el("public-run-filter");
const publicRunHistory = el("public-run-history");
const publicRunRefresh = el("public-run-refresh");
const publicRunLabels = {
  ready: "可以生成", awaiting_acceptance: "待实测", running: "运行中", stopping: "正在停止",
  delivered: "已交付", failed: "失败", interrupted: "已中断", plan_outdated: "需重新保存", unavailable: "无法读取",
};
const publicRunDate = new Intl.DateTimeFormat("zh-CN", {dateStyle: "medium", timeStyle: "medium"});
const overviewDate = new Intl.DateTimeFormat("zh-CN", {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit"});
let publicRunEntries = [], publicRunListVersion = 0, publicRunListMessage = "";
let overviewGraphVersion = 0;
let publicRunId = "", publicRunPlan = null, publicRunVersion = 0;
let publicRunTimer, publicRunPreview = null, publicRunBusy = false;
let publicVersion = 0, publicReview = null;
const diagramPilot = el("goal").tagName === "SELECT";
const active = state => ["queued", "running"].includes(state);
const assetPath = id => `/tasks/${taskId}/artifacts/${id}?session_id=${session}`;

function showError(message, retry = false) {
  el("error").textContent = message || "";
  el("notice").hidden = !message;
  el("retry").hidden = !retry;
}

function readError(error) {
  showError(error instanceof TypeError || error.name === "TimeoutError"
    ? "暂时无法读取任务。请重试。" : error.message, true);
}

function reauthenticate() {
  connected = false;
  token = null;
  storage.removeItem("wiki-task-token");
  el("connection").hidden = true;
  el("access").hidden = privateEntry;
  el("create").querySelector("button").disabled = true;
  if (publicDiagram) {
    publicDiagram.hidden = true;
    clearPublicReview();
  }
  if (workspaceSections) workspaceSections.hidden = true;
  if (workspaceSearch) workspaceSearch.hidden = true;
  if (workspaceAgent) workspaceAgent.hidden = true;
  overviewGraphVersion++;
  if (publicRun) {
    publicRun.open = false;
    publicRun.hidden = true;
    clearPublicRun();
    publicRunListVersion++;
    publicRunEntries = [];
    publicRunList.replaceChildren();
    publicRunListStatus.textContent = "";
  }
  if (acceptance) {
    acceptance.open = false;
    acceptance.hidden = true;
    clearAcceptance();
  }
  clearTimeout(timer);
}

async function request(path, payload, credential = token) {
  const headers = privateEntry ? {} : {Authorization: `Bearer ${credential || ""}`};
  // A conversation can use three 45-second model requests plus local evidence checks.
  const timeoutMs = path === "/agent/turn" ? 180_000 : 10_000;
  const options = {headers, cache: "no-store", signal: AbortSignal.timeout(timeoutMs)};
  if (payload) {
    headers["Content-Type"] = "application/json";
    Object.assign(options, {method: "POST", body: JSON.stringify(payload)});
  }
  const response = await fetch(path, options);
  if (!response.ok) {
    const {detail} = await response.json().catch(() => ({}));
    if (response.status === 401 && path !== "/tasks/access") reauthenticate();
    const error = new Error(errors[detail] || "本地任务请求失败。请检查工作台是否仍在运行。");
    error.detail = detail;
    throw error;
  }
  return response;
}

function clearPreview() {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  el("preview").replaceChildren();
}

async function downloadAsset(path, filename) {
  try {
    const url = URL.createObjectURL(await (await request(path)).blob());
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (error) { showError(error.message); }
}

function outputs(next) {
  const diagrams = next.artifacts.filter(a => a.media_type === "image/svg+xml");
  const key = JSON.stringify([narrow.matches, diagrams.map(a => [a.artifact_id, a.stale])]);
  if (key === outputKey) return;
  outputKey = key;
  clearPreview();
  el("outputs").hidden = diagrams.length === 0;
  el("downloads").replaceChildren();
  const perRevision = new Map();
  diagrams.forEach(item => {
    const row = document.createElement("li");
    const button = document.createElement("button");
    const index = perRevision.get(item.revision) || 0;
    perRevision.set(item.revision, index + 1);
    const format = index === 0 ? "桌面" : "窄屏";
    button.textContent = `下载${format} SVG（第 ${item.revision} 版${item.stale ? "，旧版" : ""}）`;
    const path = assetPath(item.artifact_id);
    button.onclick = () => downloadAsset(path, `wiki-diagram-r${item.revision}-${index ? "narrow" : "desktop"}.svg`);
    row.append(button);
    el("downloads").append(row);
  });
  const current = diagrams.filter(item => !item.stale);
  const selected = narrow.matches ? current.at(-1) : current[0];
  if (!selected) return;
  request(assetPath(selected.artifact_id)).then(result => result.blob()).then(blob => {
    if (key !== outputKey) return;
    previewUrl = URL.createObjectURL(blob);
    const image = new Image();
    image.alt = next.goal;
    image.src = previewUrl;
    el("preview").append(image);
  }).catch(error => { if (key === outputKey) readError(error); });
}

function clearAcceptance() {
  clearTimeout(acceptanceTimer);
  acceptanceVersion++;
  if (acceptancePreview) URL.revokeObjectURL(acceptancePreview);
  acceptancePreview = null;
  el("acceptance-preview").replaceChildren();
  el("acceptance-downloads").replaceChildren();
  el("acceptance-goal").textContent = "";
  el("acceptance-usage").textContent = "";
}

async function renderDiagramAssets(record, path, query, panel, isCurrent) {
  const paths = record.artifacts.map(id => `${path}/artifacts/${id}${query}`);
  const blob = await (await request(paths[narrow.matches ? 1 : 0])).blob();
  if (!isCurrent()) return null;
  paths.forEach((asset, index) => {
    const suffix = index ? "narrow" : "desktop";
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `下载${index ? "窄屏" : "桌面"} SVG`;
    button.onclick = () => downloadAsset(asset, `verified-diagram-${suffix}.svg`);
    el(`${panel}-downloads`).append(button);
  });
  const url = URL.createObjectURL(blob);
  const image = new Image();
  image.alt = record.goal;
  image.src = url;
  el(`${panel}-preview`).append(image);
  return url;
}

async function loadAcceptance() {
  if (!acceptance?.open || !connected) return;
  clearAcceptance();
  const version = acceptanceVersion;
  const status = el("acceptance-status");
  status.textContent = "正在读取实测记录…";
  try {
    if (acceptanceSelection) {
      const history = await (await request(acceptancePath + "/history")).json();
      if (version !== acceptanceVersion) return;
      const selected = acceptanceSelection.value;
      acceptanceSelection.replaceChildren(new Option("默认样例", ""),
        ...history.map(item => new Option(item.label, item.receipt_id)));
      if (history.some(item => item.receipt_id === selected)) acceptanceSelection.value = selected;
      el("acceptance-history").hidden = history.length === 0;
    }
    const receiptId = acceptanceSelection?.value;
    const query = receiptId ? `?receipt_id=${encodeURIComponent(receiptId)}` : "";
    const record = await (await request(acceptancePath + query)).json();
    if (version !== acceptanceVersion) return;
    if (record.status === "pending") {
      status.textContent = "暂无已登记的实测记录。";
      return;
    }
    el("acceptance-goal").textContent = record.goal;
    const mock = record.mode === "MOCK";
    const mode = mock ? "禁网演练（MOCK）" : record.workspace_run ? "真实验收" : "历史实测";
    if (acceptanceStart) {
      acceptanceStart.hidden = record.status !== "ready";
      acceptanceStart.textContent = mock ? "开始禁网验收" : `开始真实验收（最多 ${record.run_cap} 次）`;
    }
    if (acceptanceStop) acceptanceStop.hidden = record.status !== "running";
    const progress = {ready: "等待启动", running: "正在运行", stopping: "正在停止，等待当前步骤结束",
      interrupted: "验收中断，待核对运行记录"};
    if (record.status in progress) {
      status.textContent = `${mode} · ${progress[record.status]}`;
      if (record.status === "ready") el("acceptance-usage").textContent = mock ? "真实 API 请求 0 次。"
        : "Sub2API · deepseek-v4-flash · 固定题目和公开原文，失败即停。";
      if (record.status === "running" || record.status === "stopping") acceptanceTimer = setTimeout(loadAcceptance, 900);
      return;
    }
    const failures = {transport_timeout: "模型响应超时", output_limit: "模型输出达到上限",
      diagram_candidate_format: "图稿未通过数据格式校验"};
    status.textContent = record.status === "delivered" ? `${mode} · 图解已交付`
      : `${mode} · ${failures[record.failure_category] || "任务中止"}，本次未交付图解`;
    const runLabel = record.saved_candidate_reused ? "本段续测" : "本次实测";
    el("acceptance-usage").textContent = mock ? `模拟请求 ${record.mock_transport_calls} 次 · 真实请求 0 次`
      : `${runLabel}请求 ${record.real_provider_calls} 次 · ` +
      `输入 ${record.input_tokens ?? "未知"} · 输出 ${record.output_tokens ?? "未知"} token`;
    if (!record.artifacts.length) return;
    const url = await renderDiagramAssets(record, acceptancePath, query, "acceptance", () => version === acceptanceVersion);
    if (url) acceptancePreview = url;
  } catch (error) {
    if (version !== acceptanceVersion) return;
    clearAcceptance();
    status.textContent = error.message;
  }
}

async function commandAcceptance(action) {
  if (!connected || acceptanceBusy) return;
  acceptanceBusy = true;
  if (acceptanceStart) acceptanceStart.disabled = true;
  acceptanceStop.disabled = true;
  try {
    await request(`${acceptancePath}/${action}`, {});
  } catch (error) {
    showError(error.message);
  } finally {
    acceptanceBusy = false;
    await loadAcceptance();
    if (acceptanceStart) acceptanceStart.disabled = false;
    acceptanceStop.disabled = false;
  }
}

function clearPublicReview() {
  publicVersion++;
  publicReview = null;
  publicStatus.textContent = "";
  el("public-diagram-review").hidden = true;
  el("public-diagram-plan").hidden = true;
  publicConfirm.hidden = true;
}

function showPublicSources(target, sources) {
  const items = sources.map(source => {
    const item = document.createElement("details");
    const heading = document.createElement("summary");
    const text = document.createElement("p");
    heading.textContent = `${source.title} · ${source.locator}`;
    text.textContent = source.text;
    item.append(heading, text);
    return item;
  });
  target.replaceChildren(...items);
}

function showFlowExample(target, example) {
  const details = document.createElement("details");
  const summary = document.createElement("summary");
  const note = document.createElement("p");
  summary.textContent = "查看算例原文";
  note.textContent = example.text;
  details.append(summary, note);
  for (const source of example.sources) {
    const locator = document.createElement("p");
    const quote = document.createElement("p");
    locator.className = "muted";
    locator.textContent = `${source.title} · ${source.locator}`;
    quote.textContent = source.quote;
    details.append(locator, quote);
  }
  target.replaceChildren(details);
}

async function previewPublicQuestion(event) {
  event.preventDefault();
  if (!connected) return;
  clearPublicReview();
  const version = publicVersion;
  const button = publicForm.querySelector("button");
  button.disabled = true;
  publicStatus.textContent = "正在查找本机原文…";
  try {
    const review = await (await request("/public-diagram/preview", {question: publicInput.value})).json();
    if (version !== publicVersion) return;
    showPublicSources(el("public-diagram-sources"), review.sources);
    publicReview = review;
    publicStatus.textContent = `找到 ${review.sources.length} 篇论文。展开可查看完整摘录。`;
    el("public-diagram-review").hidden = false;
    el("public-diagram-scope").textContent = review.plan_sha256
      ? (review.mock ? "本次为禁网演练（MOCK），API 调用 0 次。"
        : `确认后将题目和这些摘录发送到 Sub2API（deepseek-v4-flash）生成并核验。最多 ${review.run_cap} 次，失败即停。`)
      : (publicRun ? "生成图解时会使用题目和这里显示的公开论文摘录。" : "保存计划只写入本机。");
    publicConfirm.textContent = review.plan_sha256
      ? (review.mock ? "确认开始演练" : "确认发起生成")
      : (publicRun ? "生成图解" : savedRunLink ? "保存图解任务" : "保存验收计划");
    publicConfirm.hidden = review.ready === false;
  } catch (error) {
    if (version === publicVersion) publicStatus.textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

async function confirmPublicQuestion() {
  if (!connected || !publicReview || publicConfirm.disabled) return;
  const review = publicReview, version = publicVersion;
  publicConfirm.disabled = true;
  publicStatus.textContent = review.plan_sha256 ? "正在提交验收…" : "正在保存验收计划…";
  try {
    if (review.plan_sha256) {
      await request(`${acceptancePath}/start`, {plan_sha256: review.plan_sha256});
      acceptance.open = true;
      await loadAcceptance();
      if (version !== publicVersion) return;
      publicStatus.textContent = "验收已提交，可在下方查看进度。";
    } else {
      const plan = await (await request("/public-diagram/prepare", {
        question: review.question, evidence_sha256: review.evidence_sha256,
      })).json();
      if (version !== publicVersion) return;
      if (publicRun) {
        try {
          await startPublicDiagram(plan.bundle_id, plan.plan_sha256);
        } finally {
          showPublicRun(plan.bundle_id);
          loadPublicRunList();
        }
        publicStatus.textContent = "已提交，可在任务详情查看进度。";
      } else if (savedRunLink) {
        location.assign(`/?task=${encodeURIComponent(plan.bundle_id)}`);
      } else {
        el("public-diagram-plan-id").value = plan.bundle_id;
        el("public-diagram-plan").hidden = false;
        publicStatus.textContent = "已保存本机验收计划。API 调用 0 次。";
      }
    }
    publicConfirm.hidden = true;
  } catch (error) {
    if (version === publicVersion) publicStatus.textContent = error.message;
  } finally {
    publicConfirm.disabled = false;
  }
}

function drawPublicRunList() {
  const query = publicRunSearch.value.normalize("NFKC").trim().toLowerCase();
  const filter = publicRunFilter.value;
  const matches = publicRunEntries.filter(entry => (publicRunHistory.checked || !entry.current_bundle_id)
    && (!filter || entry.status === filter)
    && entry.goal.normalize("NFKC").toLowerCase().includes(query));
  const focusedId = publicRunList.contains(document.activeElement) ? document.activeElement.dataset.bundleId : null;
  publicRunList.replaceChildren(...matches.map(entry => publicRunRow(entry)));
  if (focusedId) {
    const row = [...publicRunList.querySelectorAll("button")].find(button => button.dataset.bundleId === focusedId);
    (row || publicRunSearch).focus({preventScroll: true});
  }
  const counts = Object.groupBy(matches, row => row.status);
  const states = Object.entries(publicRunLabels)
    .filter(([status]) => counts[status]?.length)
    .map(([status, label]) => `${label} ${counts[status].length}`);
  publicRunListStatus.textContent = publicRunListMessage || (matches.length
    ? [`${matches.length} 条记录`, ...states].join(" · ")
    : publicRunEntries.length ? "没有符合条件的记录。" : "暂无已保存的图解任务。");
}

function publicRunRow(entry, compact = false) {
  const item = document.createElement("li"), button = document.createElement("button");
  const title = document.createElement("span"), goal = document.createElement("strong");
  const time = document.createElement("time"), state = document.createElement("span");
  button.className = "public-task-row";
  button.type = "button";
  button.dataset.bundleId = entry.bundle_id;
  if (entry.bundle_id === publicRunId) button.setAttribute("aria-current", "true");
  goal.textContent = entry.goal;
  const savedAt = new Date(entry.saved_at * 1000);
  const date = (compact ? overviewDate : publicRunDate).format(savedAt);
  time.dateTime = savedAt.toISOString();
  time.textContent = entry.continuation ? `${date} · 续核` : date;
  state.className = "public-task-state";
  state.dataset.state = entry.status;
  state.textContent = (entry.current_bundle_id ? "历史 · " : "") +
    (publicRunLabels[entry.status] || publicRunLabels.unavailable);
  title.append(goal);
  if (compact) button.append(title, state, time);
  else {
    title.append(time);
    button.append(title, state);
  }
  button.onclick = () => showPublicRun(entry.bundle_id);
  item.append(button);
  return item;
}

function drawRecentRuns() {
  if (!workbenchOverview) return;
  const current = publicRunEntries.filter(row => !row.current_bundle_id);
  const status = el("overview-task-status");
  el("overview-task-count").textContent = publicRunListMessage ? "—" : current.length;
  el("overview-delivered-count").textContent = publicRunListMessage ? "—" : current.filter(row => row.status === "delivered").length;
  status.textContent = publicRunListMessage || (current.length ? "" : "暂无图解任务。提交问题后，已保存的图解会显示在这里。");
  status.hidden = !status.textContent;
  el("overview-tasks").replaceChildren(...current.slice(0, 3).map(entry => publicRunRow(entry, true)));
}

async function loadOverviewGraphs() {
  if (!overviewGraphCount || overviewGraphCount.closest("[hidden]")) return;
  const version = ++overviewGraphVersion;
  const results = await Promise.allSettled(["/graphs", "/graphs/drafts", "/graphs/capabilities"].map(async path =>
    (await request("/personal-graph" + path)).json()));
  if (!connected || version !== overviewGraphVersion) return;
  const [saved, drafts, capabilities] = results.map(result => result.status === "fulfilled" ? result.value : null);
  overviewGraphCount.textContent = saved?.length ?? "—";
  el("overview-draft-count").textContent = drafts?.length ?? "—";
  workbenchOverview.querySelectorAll("[data-import-capability]").forEach(link => {
    link.hidden = capabilities?.[link.dataset.importCapability] !== true;
  });
}

async function loadPublicRunList() {
  if (!connected || (!publicRun.open && !workbenchOverview)) return;
  const version = ++publicRunListVersion;
  publicRunRefresh.disabled = true;
  publicRunListMessage = "正在读取任务列表…";
  publicRunListStatus.textContent = publicRunListMessage;
  try {
    const entries = await (await request("/public-diagram/runs")).json();
    if (version !== publicRunListVersion) return;
    publicRunEntries = entries;
    publicRunListMessage = "";
  } catch {
    if (version !== publicRunListVersion) return;
    publicRunEntries = [];
    publicRunListMessage = "暂时无法读取任务列表，请刷新重试。";
  } finally {
    if (version === publicRunListVersion) {
      publicRunRefresh.disabled = false;
      drawPublicRunList();
      drawRecentRuns();
    }
  }
}

function clearPublicRun() {
  clearTimeout(publicRunTimer);
  publicRunVersion++;
  resetPublicRunView();
}

function resetPublicRunView() {
  publicRunPlan = null;
  if (publicRunPreview) URL.revokeObjectURL(publicRunPreview);
  publicRunPreview = null;
  for (const item of ["goal", "usage", "sources", "preview", "downloads", "reprepared"]) {
    el(`public-run-${item}`).replaceChildren();
  }
  el("public-run-reprepared").hidden = true;
  publicRunStart.hidden = publicRunStop.hidden = true;
  publicRunContinuation.hidden = true;
  publicRunContinuation.onclick = null;
  el("public-run-back").hidden = !workspaceAgent || !publicRunId;
  el("public-run-reprepare").hidden = true;
  el("public-run-reprepare").onclick = null;
}

function showRepreparedTasks(record) {
  const nav = el("public-run-reprepared");
  nav.replaceChildren();
  function taskLink(task, label) {
    const link = document.createElement("a");
    link.href = `/?task=${encodeURIComponent(task.bundle_id)}`;
    link.textContent = label;
    return link;
  }
  if (record.reprepared_from) {
    nav.append(taskLink(record.reprepared_from, "查看原任务"));
  }
  if (record.reprepared_tasks?.length) {
    const label = document.createElement("p");
    label.textContent = "调整后保存的任务";
    const list = document.createElement("ul");
    for (const task of record.reprepared_tasks) {
      const item = document.createElement("li");
      item.append(taskLink(task, task.goal));
      list.append(item);
    }
    nav.append(label, list);
  }
  nav.hidden = !nav.childElementCount;
}

function selectPublicRun(identifier) {
  identifier = identifier.toLowerCase();
  if (identifier !== publicRunId) {
    clearPublicRun();
    el("public-run-status").textContent = "";
  }
  publicRunId = publicRunBundle.value = identifier;
  el("public-run-detail").hidden = !identifier;
  el("public-run-back").hidden = !workspaceAgent || !identifier;
  markPublicRunSelection();
  try { localStorage.setItem(publicRunKey, identifier); } catch {}
  if (publicRun.open) loadPublicRun();
  else publicRun.open = true;
}

function showPublicRun(identifier) {
  selectPublicRun(identifier);
  el("public-run-status").focus({preventScroll: true});
  el("public-run-detail").scrollIntoView({block: "start"});
}

function markPublicRunSelection() {
  for (const row of document.querySelectorAll(".public-task-row")) {
    if (row.dataset.bundleId === publicRunId) row.setAttribute("aria-current", "true");
    else row.removeAttribute("aria-current");
  }
}

async function loadPublicRun() {
  if (!publicRun?.open || !publicRunId || !connected) return;
  clearTimeout(publicRunTimer);
  const version = ++publicRunVersion;
  const path = `/public-diagram/runs/${encodeURIComponent(publicRunId)}`;
  const status = el("public-run-status"), usage = el("public-run-usage");
  if (!status.textContent) status.textContent = "正在读取任务…";
  try {
    const record = await (await request(path)).json();
    if (version !== publicRunVersion) return;
    const listed = publicRunEntries.find(entry => entry.bundle_id === publicRunId);
    if (listed && listed.status !== record.status) {
      listed.status = record.status;
      drawPublicRunList();
    }
    if (record.status === "ready") {
      if (publicRunPlan !== record.plan_sha256) {
        resetPublicRunView();
        showPublicSources(el("public-run-sources"), record.sources);
      }
      showRepreparedTasks(record);
      el("public-run-goal").textContent = record.goal;
      publicRunPlan = record.plan_sha256;
      status.textContent = record.saved_candidate_reused
        ? "可以继续核验。将复用原图稿和已通过的检查。" : "可以生成图解。";
      let timeout = record.saved_candidate_reused ? `整图等待 ${record.timeout_seconds} 秒，反例 60 秒。`
        : `每次等待 ${record.timeout_seconds} 秒。`;
      if (record.source_review_timeout_seconds) {
        timeout = `补做的逐句核验等待 ${record.source_review_timeout_seconds} 秒，其他核验 ${record.timeout_seconds} 秒。`;
      }
      const wholeLimit = record.whole_output_tokens && record.whole_output_tokens !== record.max_output_tokens
        ? `整图输出最多 ${record.whole_output_tokens} token。` : "";
      usage.textContent = `生成时将题目和公开原文发送给 Sub2API（${record.provider}）。最多 ${record.run_cap} 次，每次最多 ${record.max_output_tokens} token。${wholeLimit}${timeout}`;
      publicRunStart.textContent = record.saved_candidate_reused ? "继续核验" : "生成图解";
      publicRunStart.hidden = false;
      return;
    }
    if (record.status === "running" || record.status === "stopping") {
      if (publicRunPlan || publicRunPreview) resetPublicRunView();
      if (el("public-run-reprepared").hidden) showRepreparedTasks(record);
      el("public-run-goal").textContent = record.goal;
      status.textContent = record.status === "stopping" ? "正在停止，等待当前请求结束。"
        : record.saved_candidate_reused ? "正在续核图解。" : "正在生成并核验图解。";
      usage.textContent = `已发起 ${record.calls_started ?? 0} 次，最多 ${record.run_cap} 次。`;
      publicRunStop.hidden = record.status !== "running";
      publicRunTimer = setTimeout(loadPublicRun, 1400);
      return;
    }
    resetPublicRunView();
    el("public-run-goal").textContent = record.goal || "";
    showRepreparedTasks(record);
    const messages = {plan_outdated: "原文或工作台已更新。可以用原题重新准备。",
      awaiting_acceptance: "流程图题目和原文已保存，等待实测。",
      unavailable: record.goal ? "此任务当前无法运行。" : "找不到对应的任务。",
      interrupted: "上次运行已中断。请查看本机回执。",
      delivered: {
        local_originals: "已按论文原文交付本机图解，可以下载。",
        verified_history: "已关联同范围的核验图解，可以下载。",
      }[record.delivery_origin] || (record.mode === "MOCK" ? "离线模拟图解，可以下载草稿。" : "图解已完成核验，可以下载。")};
    const failures = {transport_timeout: "模型响应超时", output_limit: "模型输出达到上限",
      diagram_candidate_format: "图稿未通过数据格式校验",
      diagram_review_budget_insufficient: "图稿已生成，剩余请求不足以完成核验",
      diagram_goal_evidence_insufficient: record.evidence_gap?.verdict === "not_supported"
        ? "现有原文缺少题目所需依据" : "原文核验未通过",
      diagram_goal_evidence_response_invalid: "原文核验返回格式有误"};
    const failure = record.gateway_http_status
      ? `模型网关返回 HTTP ${record.gateway_http_status}`
      : record.output_limit_without_visible_text ? "模型输出达到上限，网关未返回可见正文"
      : failures[record.failure_category];
    status.textContent = messages[record.status] || `${failure || "任务已结束"}。未交付图解。`;
    if (record.status === "awaiting_acceptance") showPublicSources(el("public-run-sources"), record.sources);
    if (record.status === "delivered" && record.example) showFlowExample(el("public-run-sources"), record.example);
    if (record.delivery_origin) {
      const details = document.createElement("details"), label = document.createElement("summary");
      label.textContent = "查看原文和说明";
      details.append(label);
      for (const note of record.delivery_notes) {
        const paragraph = document.createElement("p");
        paragraph.textContent = note;
        details.append(paragraph);
      }
      for (const source of record.delivery_references) {
        const paragraph = document.createElement("p"), link = document.createElement("a");
        link.href = source.url;
        link.textContent = source.title;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        paragraph.append(link);
        details.append(paragraph);
      }
      el("public-run-sources").append(details);
    }
    const evidenceBlocked = record.status === "failed" && record.failure_category === "diagram_goal_evidence_insufficient";
    if (evidenceBlocked) {
      const sources = el("public-run-sources");
      if (record.evidence_gap?.reason) {
        const reason = document.createElement("p");
        reason.textContent = record.evidence_gap.reason;
        sources.append(reason);
      }
      const hint = document.createElement("p");
      hint.className = "muted";
      hint.textContent = "可以在原题里补充论文标题、章节或表号，或缩小题目范围。";
      sources.append(hint);
    }
    if ((evidenceBlocked || record.status === "plan_outdated") && record.goal && workspaceAgent) {
      const reprepare = el("public-run-reprepare");
      reprepare.textContent = evidenceBlocked ? "补充原文线索或调整题目" : "用原题重新准备";
      reprepare.hidden = false;
      reprepare.onclick = () => {
        const bundleId = publicRunId;
        publicRun.open = false;
        workspaceAgent.dispatchEvent(new CustomEvent("agent-reprepare", {detail: {bundleId, goal: record.goal}}));
      };
    }
    if (record.delivery_origin) {
      const earlier = record.previous_failure.original_calls;
      usage.textContent = `本次新增模型请求 0 次。${Number.isInteger(earlier) ? `原失败尝试请求 ${earlier} 次，回执已保留。` : ""}`;
    } else if (Number.isInteger(record.real_provider_calls)) usage.textContent = `实际请求 ${record.real_provider_calls} 次。`;
    if (record.continuation) {
      const link = record.continuation;
      publicRunContinuation.textContent = {
        ready: "查看续核任务", running: "查看续核进度", stopping: "查看续核进度", delivered: "查看续核结果"
      }[link.status] || "查看续核记录";
      publicRunContinuation.onclick = () => {
        showPublicRun(link.bundle_id);
      };
      publicRunContinuation.hidden = false;
    }
    if (record.artifacts.length) {
      const url = await renderDiagramAssets(record, path, "", "public-run", () => version === publicRunVersion);
      if (url) publicRunPreview = url;
    } else if (record.related_diagram) {
      const query = "?receipt_id=" + encodeURIComponent(record.related_diagram.receipt_id);
      const related = await (await request(acceptancePath + query)).json();
      if (version !== publicRunVersion || related.status !== "delivered") return;
      const url = await renderDiagramAssets(related, acceptancePath, query, "public-run",
                                            () => version === publicRunVersion);
      if (url) {
        publicRunPreview = url;
        const label = document.createElement("p");
        label.textContent = "已有核验图解 · 以原始 Transformer 的 Post-LN 为参照";
        el("public-run-preview").prepend(label);
      }
    }
  } catch (error) {
    if (version === publicRunVersion) {
      resetPublicRunView();
      status.textContent = error.message;
    }
  }
}

function startPublicDiagram(bundle, planSha) {
  return request(`/public-diagram/runs/${encodeURIComponent(bundle)}/start`, {plan_sha256: planSha});
}

async function commandPublicRun(action) {
  if (!connected || publicRunBusy || (action === "start" && !publicRunPlan)) return;
  const id = publicRunId;
  publicRunBusy = publicRunStart.disabled = publicRunStop.disabled = true;
  try {
    if (action === "start") await startPublicDiagram(id, publicRunPlan);
    else await request(`/public-diagram/runs/${encodeURIComponent(id)}/stop`, {});
    if (id === publicRunId) await loadPublicRun();
  } catch (error) {
    if (id === publicRunId) el("public-run-status").textContent = error.message;
  } finally {
    publicRunBusy = publicRunStart.disabled = publicRunStop.disabled = false;
  }
}

function draw(next) {
  const changed = task?.revision !== next.revision || task?.task_id !== next.task_id;
  task = next;
  try { localStorage.setItem(lastTaskKey, JSON.stringify({session, taskId: next.task_id})); } catch {}
  el("setup").hidden = true;
  el("task").hidden = false;
  const waiting = next.status === "waiting_approval";
  const proposal = next.pending_approval?.decision === "pending" ? next.pending_approval : null;
  const canContinue = next.source_binding_current && next.metrics.remaining_model_calls > 0;
  const readingDone = next.steps.some(step => step.name === "read_evidence" && step.status === "ok");
  const status = next.rendering ? "正在生成 SVG" : next.status === "running" && readingDone
    ? "正在生成并核验图解" : labels[next.status];
  if (el("status").textContent !== status) el("status").textContent = status;
  el("revision").textContent = `MOCK · 第 ${next.revision} 版`;
  el("current-goal").textContent = next.goal;
  const failure = diagramPilot && next.status === "failed"
    ? "本次未生成可下载的图解。可选择「新任务」重试。" : "任务停止，请查看进度。";
  el("answer").textContent = next.error ? (errors[next.error.code] || failure)
    : (waiting ? "" : next.answer || "");
  el("drift").hidden = next.source_binding_current;
  el("approval").hidden = !(waiting && proposal && canContinue);
  el("proposal").textContent = proposal?.content.proposal || "";
  el("revise").hidden = !(canContinue && ["waiting_user", "completed", "interrupted"].includes(next.status));
  if (changed) el("new-goal").value = next.goal;
  el("resume").hidden = !(canContinue && !diagramPilot && next.status === "interrupted");
  el("cancel").hidden = !(active(next.status) || waiting || next.status === "waiting_user");
  el("new").hidden = !el("cancel").hidden;
  const steps = ["任务已创建"];
  if (readingDone) steps.push("已读取任务原文");
  const diagram = next.steps.find(step => step.name === "build_diagram");
  if (diagram) steps.push(diagram.status === "ok" ? "图解已核验并渲染（MOCK）" : "图解未通过核验");
  if (next.steps.some(step => step.name === "stage_mechanism" && step.status === "ok")) {
    steps.push("图解候选已暂存");
  }
  if (proposal || next.pending_approval) {
    steps.push({pending: "等待审批", approved: "已批准", denied: "已拒绝"}[next.pending_approval.decision]);
  }
  if (next.rendering) steps.push("正在生成 SVG");
  const render = next.steps.find(step => step.name === "render_mechanism");
  if (render) steps.push(render.status === "ok" ? "SVG 已生成" : "SVG 生成失败");
  if (next.status === "cancelled") steps.push("任务已取消");
  el("steps").replaceChildren(...steps.map(value => {
    const row = document.createElement("li");
    row.textContent = value;
    return row;
  }));
  el("budget").textContent = `模拟请求 ${next.metrics.mock_transport_calls} 次 · 真实请求 0 次`;
  outputs(next);
}

function schedule() {
  clearTimeout(timer);
  if (connected && taskId && !busy && (!task || active(task.status) ||
      (task.status === "waiting_approval" && !task.pending_approval))) {
    timer = setTimeout(refresh, 650);
  }
}

async function refresh() {
  if (!connected || !taskId) return;
  const current = generation;
  try {
    const next = await (await request(`/tasks/${taskId}?session_id=${session}`)).json();
    if (current === generation) draw(next);
  } catch (error) {
    if (current === generation) {
      if (error.detail === "task_not_found") {
        el("new").click();
        showError(error.message);
      } else readError(error);
    }
    return;
  }
  schedule();
}

async function command(suffix, values = {}) {
  if (busy) return;
  if (!connected) return showError(errors.local_task_authorization_required);
  busy = true;
  clearTimeout(timer);
  generation++;
  showError();
  const buttons = [...document.querySelectorAll("button")];
  buttons.forEach(button => { button.disabled = true; });
  try {
    const path = suffix === null ? "/tasks" : `/tasks/${taskId}/${suffix}`;
    const next = await (await request(path, {request_id: crypto.randomUUID(), session_id: session, ...values})).json();
    taskId = next.task_id;
    storage.setItem("wiki-task-id", taskId);
    draw(next);
    el("status").tabIndex = -1;
    el("status").focus();
  } catch (error) {
    showError(error.message);
    if (taskId && connected) await refresh();
  } finally {
    busy = false;
    buttons.forEach(button => { button.disabled = false; });
    el("create").querySelector("button").disabled = !connected;
    schedule();
  }
}

function start(event, field, suffix) {
  event.preventDefault();
  const goal = el(field).value.trim();
  if (!goal) return showError("请输入任务目标。");
  command(suffix, {goal});
}
el("create").onsubmit = event => start(event, "goal", null);
el("revise").onsubmit = event => start(event, "new-goal", "reply");
el("resume").onclick = () => command("reply");
el("cancel").onclick = () => command("cancel");
el("retry").onclick = () => {
  clearTimeout(timer);
  outputKey = "";
  showError();
  refresh();
};
for (const [button, approved] of [["approve", true], ["deny", false]]) {
  el(button).onclick = () => command("approvals", {approved, proposal_hash: task.pending_approval.hash});
}
el("new").onclick = () => {
  generation++;
  clearTimeout(timer);
  storage.removeItem("wiki-task-id");
  try {
    const cached = JSON.parse(localStorage.getItem(lastTaskKey));
    if (cached?.taskId === taskId && cached.session === session) localStorage.removeItem(lastTaskKey);
  } catch {}
  task = taskId = null;
  outputKey = "";
  clearPreview();
  showError();
  el("task").hidden = true;
  el("setup").hidden = false;
  el("goal").focus();
};
async function connectWorkspace(credential) {
  if (!credential && !privateEntry) return reauthenticate();
  const button = el("access").querySelector("button");
  button.disabled = true;
  el("connection").hidden = false;
  showError();
  try {
    await request("/tasks/access", undefined, credential);
    if (credential !== storage.getItem("wiki-task-token") && credential !== desktopCredential()) {
      for (const module of ["workbench", "wiki"]) storage.removeItem("jev-agent-turns-" + module);
    }
    token = credential;
    connected = true;
    if (!privateEntry) storage.setItem("wiki-task-token", token);
    if (desktopEntry) {
      try { localStorage.setItem(desktopCredentialKey, token); } catch {}
    }
    if (location.hash) history.replaceState(null, "", location.pathname + location.search);
    el("access-token").value = "";
    el("access").hidden = true;
    el("create").querySelector("button").disabled = false;
    if (workspaceAgent) {
      workspaceAgent.hidden = false;
      workspaceAgent.dispatchEvent(new Event("agent-ready"));
      if (workspaceSections) workspaceSections.hidden = false;
      if (workspaceSearch) workspaceSearch.hidden = false;
      loadOverviewGraphs();
    }
    if (publicRun) {
      const params = new URLSearchParams(location.search);
      const taskFromLink = params.get("task");
      publicRun.hidden = false;
      if (taskFromLink) showPublicRun(taskFromLink);
      else if (params.get("section") === "public-run") openWorkspaceSection("public-run");
      else if (!workspaceAgent) {
        try { publicRunId = localStorage.getItem(publicRunKey) || ""; } catch {}
        if (publicRunId) selectPublicRun(publicRunId);
      }
      if (workbenchOverview && !publicRun.open) loadPublicRunList();
    }
    if (workspaceAgent) return;
    if (acceptance) {
      acceptance.hidden = false;
      if (focusTool === "records") acceptance.open = true;
    }
    if (publicDiagram) publicDiagram.hidden = false;
    if (workspaceSections) workspaceSections.hidden = false;
    if (taskId && (!focusTool || focusTool === "rehearsal")) await refresh();
  } catch (error) {
    reauthenticate();
    showError(error instanceof TypeError || error.name === "TimeoutError"
      ? "无法连接本机工作台，请确认服务还在运行。" : error.message);
  } finally {
    button.disabled = false;
    el("connection").hidden = true;
  }
}
el("access").onsubmit = event => {
  event.preventDefault();
  connectWorkspace(el("access-token").value.trim());
};
window.addEventListener("hashchange", () => {
  if (location.hash) connectWorkspace(location.hash.slice(1));
});
connectWorkspace(fragment || desktopCredential() || storage.getItem("wiki-task-token"));
publicForm?.addEventListener("submit", previewPublicQuestion);
publicInput?.addEventListener("input", clearPublicReview);
publicConfirm?.addEventListener("click", confirmPublicQuestion);
el("public-run-lookup")?.addEventListener("submit", event => {
  event.preventDefault();
  showPublicRun(publicRunBundle.value.trim());
});
function clearPublicRunSelection() {
  publicRunId = "";
  el("public-run-detail").hidden = true;
  markPublicRunSelection();
  clearPublicRun();
  el("public-run-status").textContent = "";
}
publicRunBundle?.addEventListener("input", clearPublicRunSelection);
publicRunStart?.addEventListener("click", () => commandPublicRun("start"));
publicRunStop?.addEventListener("click", () => commandPublicRun("stop"));
if (publicRun) {
  el("public-run-back").onclick = () => {
    publicRun.open = false;
    el("agent-prompt").focus();
  };
  for (const [state, label] of Object.entries(publicRunLabels)) publicRunFilter.add(new Option(label, state));
  publicRunSearch.addEventListener("input", drawPublicRunList);
  publicRunFilter.addEventListener("change", drawPublicRunList);
  publicRunHistory.addEventListener("change", drawPublicRunList);
  publicRunRefresh.addEventListener("click", () => {
    loadPublicRunList();
    loadPublicRun();
  });
}
publicRun?.addEventListener("toggle", () => {
  if (publicRun.open) {
    loadPublicRunList();
    loadPublicRun();
  } else clearPublicRun();
});
el("create-from-question")?.addEventListener("click", () => publicInput.focus());
function openWorkspaceSection(id) {
  const section = el(id === "setup" && el("setup").hidden ? "task" : id);
  if (!section || section.hidden) return;
  if (section.tagName === "DETAILS") section.open = true;
  const target = id === "workspace-agent" ? el("agent-prompt") : section.querySelector("h1, h2, summary");
  if (target.matches("h1, h2")) target.tabIndex = -1;
  target.focus({preventScroll: true});
  section.scrollIntoView({block: "start"});
}
document.querySelectorAll("[data-workspace-section]").forEach(button => {
  button.addEventListener("click", () => {
    if (button.hasAttribute("data-task-filter")) filterPublicRuns({status: button.dataset.taskFilter});
    else openWorkspaceSection(button.dataset.workspaceSection);
  });
});
function filterPublicRuns({status = "", query = ""}) {
  clearPublicRunSelection();
  publicRunFilter.value = status;
  publicRunSearch.value = query;
  publicRunHistory.checked = false;
  openWorkspaceSection("public-run");
  drawPublicRunList();
}
workspaceSearch?.addEventListener("submit", event => {
  event.preventDefault();
  filterPublicRuns({query: el("workspace-search-input").value.trim()});
  publicRunSearch.focus({preventScroll: true});
});
window.addEventListener("pageshow", event => {
  if (!event.persisted || !connected || !workbenchOverview) return;
  if (publicRun) loadPublicRunList();
  loadOverviewGraphs();
});
acceptanceStart?.addEventListener("click", () => commandAcceptance("start"));
acceptanceStop?.addEventListener("click", () => commandAcceptance("stop"));
acceptanceSelection?.addEventListener("change", loadAcceptance);
acceptance?.addEventListener("toggle", () => {
  if (acceptance.open) loadAcceptance();
  else clearAcceptance();
});
narrow.addEventListener("change", () => {
  if (task) outputs(task);
  loadAcceptance();
  if (publicRunPreview) loadPublicRun();
});
