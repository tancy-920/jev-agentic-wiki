"use strict";

(() => {
  const panel = document.getElementById("workspace-agent");
  if (!panel) return;
  const transcript = el("agent-turns"), form = el("agent-compose"), input = el("agent-prompt");
  const status = el("agent-status"), send = el("agent-send"), reset = el("agent-new");
  const module = panel.dataset.module;
  const key = "jev-agent-turns-" + module;
  const stages = {
    prepare: ["准备中", "先把这轮问题接住。"],
    intent: ["理解问题", "先找准你想弄明白的那件事。"],
    retrieve: ["查找资料", "翻翻本机文献，看看哪段能作证。"],
    synthesis: ["整理回答", "把散在原文里的线索串起来。"],
    review: ["核对出处", "给每条结论找回它的出处。"],
    diagram: ["制作图解", "把关键步骤摆到一张图上。"],
    diagram_sources: ["查找制图资料", "先找能撑起这张图的原文。"],
    history: ["查找已有图解", "翻翻之前交付的图解。"],
    reuse: ["读取已核验的回答", "这道题已有可用的答案和出处。"],
  };
  let turns = [], waiting = false, reprepareDraft = null;

  function append(parent, tag, text, className) {
    const item = document.createElement(tag);
    if (text) item.textContent = text;
    if (className) item.className = className;
    parent.append(item);
    return item;
  }

  function button(parent, text, action) {
    const control = append(parent, "button", text);
    control.type = "button";
    control.onclick = async () => {
      control.disabled = true;
      try { await action(); }
      catch (error) { status.textContent = error.message; }
      finally { control.disabled = false; }
    };
    return control;
  }

  function link(parent, text, url) {
    append(parent, "a", text).href = url;
  }

  function remember() {
    storage.setItem(key, JSON.stringify(turns));
    el("agent-start").hidden = turns.length > 0;
    el("agent-examples").hidden = turns.length > 0;
    reset.hidden = turns.length === 0 && !reprepareDraft;
  }

  async function renderAssets(output, record, path, receipt) {
    if (record.status !== "delivered" || !record.artifacts?.length) {
      append(output, "p", "这份记录没有可下载的图解。");
      return;
    }
    const asset = id => `${path}/artifacts/${encodeURIComponent(id)}${receipt}`;
    const index = narrow.matches && record.artifacts.length > 1 ? 1 : 0;
    const blob = await (await request(asset(record.artifacts[index]))).blob();
    const url = URL.createObjectURL(blob);
    const picture = append(output, "img", null, "agent-diagram-preview");
    picture.alt = record.goal || "已核验图解";
    picture.addEventListener("load", () => URL.revokeObjectURL(url), {once: true});
    picture.addEventListener("error", () => URL.revokeObjectURL(url), {once: true});
    picture.src = url;
    const actions = append(output, "div", null, "actions");
    record.artifacts.forEach((id, i) => {
      button(actions, i ? "下载窄屏版" : "下载桌面版",
        () => downloadAsset(asset(id), i ? "jev-diagram-narrow.svg" : "jev-diagram-desktop.svg"));
    });
  }

  function showSavedTask(output, turn) {
    output.replaceChildren();
    append(output, "p", "图解任务已保存。");
    button(output, "查看任务详情", () => showPublicRun(turn.bundle));
  }

  function showFlow(answer, flow) {
    const source = index => new Blob([flow.views[index]], {type: "image/svg+xml"});
    const output = append(answer, "div", null, "agent-tool-result");
    flow.views.forEach((_, index) => {
      const layout = index ? "narrow" : "wide";
      const preview = append(output, "img", null, `agent-diagram-preview agent-flow-${layout}`);
      preview.alt = flow.title;
      const url = URL.createObjectURL(source(index));
      preview.addEventListener("load", () => URL.revokeObjectURL(url), {once: true});
      preview.addEventListener("error", () => URL.revokeObjectURL(url), {once: true});
      preview.src = url;
    });
    const actions = append(output, "div", null, "actions");
    ["下载桌面版 SVG", "下载窄屏版 SVG"].forEach((label, index) => {
      button(actions, label, () => {
        const href = URL.createObjectURL(source(index));
        const anchor = document.createElement("a");
        anchor.href = href;
        anchor.download = index ? "jev-flow-narrow.svg" : "jev-flow-desktop.svg";
        anchor.click();
        setTimeout(() => URL.revokeObjectURL(href), 30_000);
      });
    });
    if (flow.example?.length) {
      append(output, "h2", "用一个问题走一遍");
      const example = append(output, "ol");
      flow.example.forEach(step => append(example, "li", step));
    }
    const accessible = append(output, "details");
    append(accessible, "summary", "查看流程文字");
    flow.description.split("\n").forEach(line => append(accessible, "p", line));
    if (flow.references?.length) {
      const references = append(output, "details");
      append(references, "summary", "图解出处");
      const items = append(references, "ul");
      flow.references.forEach(reference => link(append(items, "li"), reference.title, reference.url));
    }
  }

  function elapsed(seconds) {
    return seconds < 60 ? `${seconds} 秒` : `${Math.floor(seconds / 60)} 分 ${seconds % 60} 秒`;
  }

  function showSourceLinks(answer, sources, label, {open = false, pending = false} = {}) {
    const details = append(answer, "details", null, pending ? "agent-progress-sources" : null);
    details.open = open;
    append(details, "summary", label);
    for (const source of sources) {
      const entry = append(details, "p");
      const reference = append(entry, "a", `[${source.id}] ${source.title} · ${source.locator}`);
      reference.href = source.url;
      if (pending) {
        // Let the user read a paper without leaving the pending turn.
        reference.target = "_blank";
        reference.rel = "noopener noreferrer";
      }
    }
  }

  function showProgress(answer, requestId, started) {
    const activity = append(answer, "div", null, "agent-activity");
    const rail = append(activity, "span", null, "agent-activity-mark");
    rail.setAttribute("aria-hidden", "true");
    for (let index = 0; index < 3; index++) append(rail, "i");
    const copy = append(activity, "div");
    const current = append(copy, "div", null, "agent-activity-current");
    current.setAttribute("role", "status");
    const stageName = append(current, "strong");
    const line = append(current, "span", null, "agent-activity-note");
    const clock = append(activity, "span", "已过 0 秒", "agent-clock");
    clock.setAttribute("aria-hidden", "true");
    const previous = append(answer, "ul", null, "agent-activity-history");
    let active = true, inView = false, phase = "", sourcesShown = false, poll;

    function update(next) {
      const known = next.filter(stage => Object.hasOwn(stages, stage));
      if (!known.length || known.at(-1) === phase) return;
      phase = known.at(-1);
      const [label, note] = stages[phase];
      stageName.textContent = label;
      line.textContent = note;
      previous.replaceChildren();
      known.slice(0, -1).filter(stage => stage !== "prepare").forEach(stage => append(previous, "li", stages[stage][0]));
    }

    function tick() {
      activity.classList.toggle("is-visible", inView && !document.hidden);
      if (!document.hidden) clock.textContent = `已过 ${elapsed(Math.floor((performance.now() - started) / 1000))}`;
    }

    const observer = new IntersectionObserver(([entry]) => { inView = entry.isIntersecting; tick(); });
    observer.observe(activity);
    document.addEventListener("visibilitychange", tick);
    const timer = setInterval(tick, 1000);
    update(["prepare"]);

    async function readStages() {
      if (active && !document.hidden) {
        try {
          const progress = await (await request(`/agent/turn/${requestId}/progress`)).json();
          if (active && Array.isArray(progress.stages)) update(progress.stages);
          if (active && !sourcesShown && progress.sources?.length) {
            showSourceLinks(answer, progress.sources, "先看已找到的公开原文", {pending: true});
            sourcesShown = true;
          }
        } catch { /* The main turn still returns its result and any errors. */ }
      }
      if (active) poll = setTimeout(readStages, 900);
    }
    if (requestId) poll = setTimeout(readStages, 400);
    return () => {
      active = false;
      clearTimeout(poll);
      clearInterval(timer);
      observer.disconnect();
      document.removeEventListener("visibilitychange", tick);
    };
  }

  function render(turn, existingAnswer = null) {
    if (!existingAnswer) {
      const user = append(transcript, "div", null, "agent-user");
      append(user, "span", "你", "agent-sr-only");
      append(user, "p", turn.prompt);
    }
    const answer = existingAnswer || append(transcript, "section", null, "agent-answer");
    const openedSources = answer.querySelector(".agent-progress-sources[open]");
    answer.replaceChildren();
    const heading = append(answer, "div", null, "agent-answer-heading");
    const mark = append(heading, "span", "J", "agent-mark");
    mark.setAttribute("aria-hidden", "true");
    append(heading, "strong", "Jev Agentic Wiki");
    if (Number.isInteger(turn.seconds) && turn.seconds >= 1) {
      append(heading, "span", `用时 ${elapsed(turn.seconds)}`, "agent-clock");
    }
    if (!turn.result) return answer;
    const result = turn.result;
    append(answer, "p", result.text, "agent-answer-text");
    if (result.model_state === "MOCK") append(answer, "p", "模型规划演练（MOCK）", "agent-mock");
    if (result.kind === "grounded_answer") {
      const list = append(answer, "ul", null, "agent-tool-result");
      for (const claim of result.claims) {
        const item = append(list, "li", claim.text + " ");
        claim.sources.forEach(id => {
          const source = result.sources.find(row => row.id === id);
          if (source) link(item, `[${id}] `, source.url);
        });
      }
    }
    if (result.sources?.length) {
      const fallback = result.kind !== "grounded_answer";
      showSourceLinks(answer, result.sources, fallback ? "查看已找到的原文" : "查看回答出处",
                      {open: fallback || Boolean(openedSources)});
    }
    if (result.kind === "wiki") {
      for (const item of result.articles) {
        const article = append(answer, "div", null, "agent-tool-result");
        if (panel.dataset.wikiUrl) {
          const url = new URL(panel.dataset.wikiUrl, location.origin);
          url.searchParams.set("topic", item.id);
          link(article, item.title, url.href);
        } else append(article, "strong", item.title);
        if (item.sections?.length) {
          for (const section of item.sections) {
            append(article, "h3", section.excerpt ? `${section.title}（节选）` : section.title);
            section.text.split(/\n\s*\n/).forEach(paragraph => append(article, "p", paragraph));
          }
        } else append(article, "p", item.text);
      }
    }
    if (result.kind === "flow") showFlow(answer, result.flow);
    if (result.papers?.length) {
      for (const paper of result.papers) {
        const article = append(answer, "div", null, "agent-tool-result");
        link(article, paper.title, paper.url);
        for (const [index, passage] of paper.passages.entries()) {
          const excerpt = append(article, "details");
          excerpt.open = !!paper.detailed && index < 2;
          append(excerpt, "summary", `${passage.section} · 第 ${passage.page} 页`);
          append(excerpt, "p", passage.text);
        }
      }
    } else if (result.kind === "graph") {
      link(answer, "导入文件到个人图谱", "/personal-graph/");
    } else if (result.kind === "history") {
      for (const record of result.records) {
        const item = append(answer, "details", null, "agent-tool-result");
        append(item, "summary", record.label);
        const output = append(item, "div");
        item.addEventListener("toggle", async () => {
          if (!item.open || output.childNodes.length) return;
          output.textContent = "正在读取图解…";
          try {
            const query = "?receipt_id=" + encodeURIComponent(record.receipt_id);
            const saved = await (await request(acceptancePath + query)).json();
            output.replaceChildren();
            await renderAssets(output, saved, acceptancePath, query);
          } catch (error) {
            output.textContent = error.message;
          }
        });
        if (result.show_first) item.open = true;
      }
    } else if (result.kind === "diagram") {
      if (result.review.question !== turn.prompt) append(answer, "p", result.review.question);
      const sources = append(answer, "div", null, "public-sources");
      showPublicSources(sources, result.review.sources);
      const output = append(answer, "div", null, "agent-tool-result");
      if (turn.bundle) showSavedTask(output, turn);
      else button(output, result.review.kind === "flow" ? "保存流程图任务" : "生成图解", async () => {
        const plan = await (await request("/public-diagram/prepare", {
          question: result.review.question, evidence_sha256: result.review.evidence_sha256,
          ...(result.review.kind ? {kind: result.review.kind} : {}),
          ...(turn.repreparedFrom ? {reprepared_from: turn.repreparedFrom} : {}),
        })).json();
        turn.bundle = plan.bundle_id;
        remember();
        showSavedTask(output, turn);
        try {
          if (result.review.kind !== "flow") await startPublicDiagram(plan.bundle_id, plan.plan_sha256);
        } finally {
          showPublicRun(turn.bundle);
        }
      });
    }
    if (result.actions?.length) {
      const tools = append(answer, "details", null, "agent-execution");
      append(tools, "summary", result.model_state ? "本轮规划与执行" : result.kind === "flow" ? "本轮制图过程" : "本轮查找过程");
      const steps = append(tools, "ol");
      result.actions.forEach(action => append(steps, "li", action));
    }
    return answer;
  }

  function restore() {
    try { turns = JSON.parse(storage.getItem(key) || "[]"); }
    catch { turns = []; }
    if (!Array.isArray(turns)) turns = [];
    transcript.replaceChildren();
    turns.forEach(render);
    remember();
  }
  panel.addEventListener("agent-ready", restore);
  panel.addEventListener("agent-reprepare", event => {
    reprepareDraft = event.detail;
    input.value = reprepareDraft.goal;
    status.textContent = "正在调整原任务的题目。";
    reset.hidden = false;
    input.focus();
  });
  if (connected && !panel.hidden) restore();
  reset.addEventListener("click", () => {
    if (waiting) return;
    if (reprepareDraft) input.value = "";
    reprepareDraft = null;
    turns = [];
    transcript.replaceChildren();
    status.textContent = "";
    remember();
    input.focus();
  });
  el("agent-examples").querySelectorAll("button").forEach(example => {
    example.addEventListener("click", () => {
      if (reprepareDraft) {
        reprepareDraft = null;
        status.textContent = "";
        reset.hidden = turns.length === 0;
      }
      input.value = example.textContent;
      input.focus();
    });
  });
  input.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });
  form.addEventListener("submit", async event => {
    event.preventDefault();
    const prompt = input.value.trim();
    if (!prompt || waiting || !connected) return;
    const previous = turns.findLast(turn => turn.result?.question || turn.result?.review?.question);
    const previousQuestion = reprepareDraft?.goal || previous?.result.review?.question || previous?.result.question || null;
    const turn = {prompt};
    if (reprepareDraft) turn.repreparedFrom = reprepareDraft.bundleId;
    reprepareDraft = null;
    waiting = send.disabled = reset.disabled = true;
    turns = [...turns.slice(-11), turn];
    if (transcript.childElementCount >= 24) {
      transcript.firstElementChild.remove();
      transcript.firstElementChild.remove();
    }
    const response = render(turn);
    el("agent-start").hidden = true;
    el("agent-examples").hidden = true;
    input.value = "";
    status.textContent = "";
    const started = performance.now();
    const requestId = panel.dataset.mode === "public" ? crypto.randomUUID() : null;
    const stopProgress = showProgress(response, requestId, started);
    response.scrollIntoView({block: "nearest"});
    try {
      const payload = requestId
        ? {module, prompt, public_input: true, request_id: requestId}
        : {module, prompt, previous_question: previousQuestion};
      turn.result = await (await request("/agent/turn", payload)).json();
    } catch (error) {
      turn.result = {kind: "message", text: error.name === "TimeoutError"
        ? "网页等待结果超时。本机服务可能仍在处理这条问题，请等本轮结束后再提交。"
        : error.message};
    } finally {
      stopProgress();
      turn.seconds = Math.floor((performance.now() - started) / 1000);
      render(turn, response).scrollIntoView({block: "start"});
      remember();
      status.textContent = "";
      waiting = send.disabled = reset.disabled = false;
    }
  });
})();
