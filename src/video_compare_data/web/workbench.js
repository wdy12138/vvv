"use strict";

const validId = /^[0-9a-f]{32}$/;
const queryFile = el("query-file");
const localCover = el("local-cover");
const jobCover = el("job-cover");
const libraryDialog = el("library-dialog");
const viewLinks = document.querySelectorAll("a[data-view]");
let selected = null;
let selectedJobId = null;
let activeId = null;
let queryVersion = 0;
let queryUploading = false;
let processingSeconds = null;

function button(label, onClick, css = "button small") {
  const control = node("button", label, css);
  control.type = "button";
  control.onclick = onClick;
  return control;
}

function upload(payload, onProgress = () => {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/v1/jobs");
    xhr.responseType = "json";
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(event.loaded / event.total * 100);
    };
    xhr.onload = () => {
      const body = xhr.response;
      if (xhr.status === 202 && validId.test(body?.job_id || "")) resolve(body.job_id);
      else reject(new Error(typeof body?.detail === "string" ? body.detail : "上传失败。请检查视频格式、文件大小和网络连接。"));
    };
    xhr.onerror = () => reject(new Error("上传连接已中断。"));
    xhr.send(payload);
  });
}

const artifact = (id, path) => "/v1/jobs/" + id + "/artifacts/" + path.split("/").map(encodeURIComponent).join("/");
const wait = (ms) => new Promise((done) => setTimeout(done, ms));

function stateText(job) {
  if (job.status === "queued") return "等待处理";
  if (job.status === "completed") {
    if (job.kind === "reference") return job.warnings?.[0] || "已经入库";
    return "查重完成";
  }
  if (job.status === "failed") return job.error || "处理失败";
  return { comparing: "正在检索参考库…", indexing: "正在写入参考库…", extracting: "正在提取画面…" }[job.stage] || "正在处理视频…";
}

async function watchJob(id, onState, canceled = () => false) {
  let failures = 0;
  while (!canceled()) {
    let job;
    try {
      job = await request(jobURL(id), {signal: AbortSignal.timeout(10000)});
      failures = 0;
    } catch (error) {
      if (error.status === 404 || ++failures >= 3) throw error;
      await wait(1500);
      continue;
    }
    if (canceled()) return null;
    onState(job);
    if (job.status === "failed") throw new Error(stateText(job));
    if (job.status === "completed") return job;
    await wait(1400);
  }
  return null;
}

function renderLibrary(data) {
  const { items, scope } = data;
  el("scope-total").textContent = scope.episodes;
  el("scope-summary").textContent = scope.episodes ? "可检索已入库的分集" : "先在短剧库入库视频";
  el("visual-count").textContent = scope.visual + " / " + scope.episodes;
  el("visual-progress").max = Math.max(1, scope.episodes);
  el("visual-progress").value = scope.visual;
  el("library-list").textContent = items.length ? "已入库 " + items.length + " 个分集视频" : "";
}

async function loadLibrary() {
  try {
    renderLibrary(await request("/v1/library"));
  } catch {
    el("scope-summary").textContent = "暂时无法读取短剧库";
  }
}

function resultsState(description, empty) {
  el("result-description").textContent = description;
  el("result-empty").hidden = !empty;
  el("result-empty").textContent = empty || "";
}

function hitRanges(hit) {
  const ranges = node("dl", undefined, "hit-ranges");
  for (const [label, range] of [["上传片段", hit.query], ["库内片段", hit.reference]]) {
    const item = node("div");
    item.append(node("dt", label), node("dd", span(range)));
    ranges.append(item);
  }
  return ranges;
}

function elapsedTime(seconds) {
  if (!Number.isFinite(seconds)) return "未记录";
  if (seconds === 0) return "< 1 毫秒";
  if (seconds < 1) return Math.round(seconds * 1000) + " 毫秒";
  return seconds.toFixed(2) + " 秒";
}

function moduleElapsedTime(seconds, status) {
  const elapsed = elapsedTime(seconds);
  switch (status) {
    case "disabled":
    case "disabled_by_policy": return "未启用";
    case "skipped_embedded_subtitle": return "已有字幕，已跳过";
    case "no_audio": return "无可用音轨";
    case "tool_missing": return "识别工具不可用";
    case "configuration_missing":
    case "configuration_invalid": return "配置不可用";
    case "failed": return "失败 · " + elapsed;
    case "partial": return "部分完成 · " + elapsed;
    default: return elapsed;
  }
}

function renderTimings(timing) {
  const summary = el("result-timings");
  const values = el("timing-values");
  values.replaceChildren();
  summary.hidden = !timing && !Number.isFinite(processingSeconds);
  if (summary.hidden) return;

  const extraction = timing?.extraction || {};
  const rows = [
    ["首轮总用时", elapsedTime(processingSeconds), "从服务开始处理到保存首轮查重结果"],
    ["特征抽取", elapsedTime(extraction.total_s), "画面与音频阶段可以并行"],
    ["ASR 语音识别", moduleElapsedTime(extraction.asr_s, timing?.asr_status)],
    ["OCR 总用时", moduleElapsedTime(extraction.ocr_s, timing?.ocr_status)],
    ["画面抽帧", elapsedTime(extraction.visual_extract_s)],
    ["音频提取", elapsedTime(extraction.audio_extract_s)],
    [timing?.recheck ? "重新检索" : "库内比对", elapsedTime(timing?.comparison_s)],
  ];
  for (const [name, seconds] of [
    ["OCR 字幕定位", extraction.ocr_region_detect_s],
    ["OCR 文字识别", extraction.ocr_recognize_s],
    ["背景音乐检测", extraction.bgm_detection_s],
    ["背景音乐分离", extraction.bgm_separation_s],
  ]) {
    if (Number.isFinite(seconds)) rows.push([name, elapsedTime(seconds)]);
  }
  for (const [label, value, description] of rows) {
    const group = node("div");
    if (description) group.title = description;
    group.append(node("dt", label), node("dd", value));
    values.append(group);
  }
}

function renderComparison(report) {
  renderTimings(report.timing);
  const groups = groupComparisonHits(report.hits);
  const summary = report.scope.episodes ? "已检索 " + report.scope.episodes + " 个参考视频" : "本次检索时参考库为空";
  const count = report.hit_count > groups.length ? " · 共 " + report.hit_count + " 条原始证据" : "";
  const empty = report.status === "empty_library" ? "添加参考视频后，可以对本任务重新检索。" : "未发现达到当前阈值的相似片段。";
  const warning = report.warnings?.length ? " · " + report.warnings.join(" ") : "";
  resultsState(summary + " · " + groups.length + " 条待复核片段" + count + warning, groups.length ? "" : empty);
  const link = el("export");
  link.href = jobURL(activeId) + "/comparison";
  link.download = "查重证据-" + activeId + ".json";
  link.hidden = false;
  const cards = groups.map(([{ hit, index }, ...alternatives]) => {
    const card = node("article", undefined, "panel hit");
    const left = node("div");
    const evidence = hit.kinds.map((kind) => kindLabels[kind]);
    const region = reviewRegion(hit);
    if (region) evidence.unshift("子画面 " + region.id);
    left.append(
      node("h3", titleOf(hit.reference_video)),
      node("p", evidence.join(" · "), "hit-meta"),
      hitRanges(hit),
    );
    if (alternatives.length) {
      const details = node("details", undefined, "evidence-note");
      details.append(node("summary", "另有 " + alternatives.length + " 条重叠证据"));
      for (const { hit: alternate, index: alternateIndex } of alternatives) {
        const row = node("div", undefined, "hit-actions");
        row.append(node("span", "证据 " + alternate.score + " 分"),
          button("对照播放", () => showMatch(report, alternateIndex)));
        details.append(hitRanges(alternate), row);
      }
      left.append(details);
    }
    const right = node("div", undefined, "hit-actions");
    right.append(node("span", "证据 " + hit.score + " 分", "score"), button("对照播放", () => showMatch(report, index)));
    card.append(left, right);
    return card;
  });
  el("hits").replaceChildren(...cards);
}

function clearResults() {
  processingSeconds = null;
  renderTimings();
  el("hits").replaceChildren();
  for (const id of ["raw-link", "export", "compare-again"]) el(id).hidden = true;
}

async function openJob(id, updateURL = true) {
  const version = ++queryVersion;
  if (selectedJobId && selectedJobId !== id) {
    selected = null;
    selectedJobId = null;
  }
  const pendingFile = selected;
  if (!pendingFile) {
    resetCover();
    el("file-name").textContent = "拖放待检视频";
    el("file-size").textContent = "支持 MP4、MOV、MKV 等常见格式";
    el("pick").textContent = "选择视频";
    el("run-query").disabled = true;
  }
  activeId = id;
  clearResults();
  if (!id) {
    message(el("task-state"), "等待提交");
    resultsState("提交视频后，疑似重复片段会显示在这里。", "等待视频查重");
    return;
  }
  el("lookup-id").value = id;
  if (updateURL) {
    const url = new URL(location.href);
    url.searchParams.set("job", id);
    if (url.href !== location.href) history.pushState(null, "", url);
    renderView();
  }
  message(el("task-state"), "正在查询任务…");
  resultsState("处理中", "完成后会自动显示检索结果。");
  try {
    const canceled = () => version !== queryVersion;
    const job = await watchJob(id, (state) => message(el("task-state"), stateText(state)), canceled);
    if (!job || canceled()) return;
    el("raw-link").href = "/extraction?job=" + id;
    el("raw-link").hidden = false;
    if (job.kind === "reference") {
      resultsState("该任务已作为参考视频入库。", "可以从参考视频库预览该素材。");
      return;
    }
    if (selected === pendingFile && (!pendingFile || selectedJobId === id)) {
      if (!pendingFile && job.filename) {
        el("file-name").textContent = job.filename;
        el("file-size").textContent = "";
        el("pick").textContent = "更换视频";
      }
      if (localCover.hidden) jobCover.src = jobURL(id) + "/cover";
    }
    processingSeconds = job.processing_s;
    el("compare-again").hidden = false;
    try {
      const report = await request(jobURL(id) + "/comparison");
      if (!canceled()) renderComparison(report);
    } catch (error) {
      if (error.status !== 404) throw error;
      if (!canceled()) resultsState("该任务已有抽取数据。", "点击「重新检索」与当前参考库比对。");
    }
  } catch (error) {
    if (version !== queryVersion) return;
    message(el("task-state"), "任务未完成", true);
    resultsState("无法读取结果", error.message);
  }
}

function displayCover(cover) {
  localCover.hidden = cover !== localCover;
  jobCover.hidden = cover !== jobCover;
  el("upload-mark").hidden = Boolean(cover);
}

function resetCover() {
  displayCover(null);
  jobCover.removeAttribute("src");
  if (localCover.hasAttribute("src")) {
    URL.revokeObjectURL(localCover.src);
    localCover.removeAttribute("src");
    localCover.load();
  }
}

localCover.onloadeddata = () => {
  if (localCover.hasAttribute("src") && localCover.videoWidth) displayCover(localCover);
};
jobCover.onload = () => {
  if (jobCover.naturalWidth && localCover.hidden) displayCover(jobCover);
};

function selectFile(file) {
  if (!file || queryUploading) return;
  resetCover();
  selected = file.size ? file : null;
  selectedJobId = null;
  el("file-name").textContent = file.name;
  el("file-size").textContent = selected ? (file.size / (1024 ** 2)).toFixed(2) + " MiB" : "文件为空，请重新选择";
  el("pick").textContent = "更换视频";
  el("run-query").disabled = !selected;
  if (selected) localCover.src = URL.createObjectURL(selected);
}

el("pick").onclick = () => queryFile.click();
queryFile.onchange = () => { selectFile(queryFile.files[0]); queryFile.value = ""; };
el("drop-zone").ondragover = (event) => { event.preventDefault(); if (!queryUploading) el("drop-zone").classList.add("over"); };
el("drop-zone").ondragleave = (event) => { if (!el("drop-zone").contains(event.relatedTarget)) el("drop-zone").classList.remove("over"); };
el("drop-zone").ondrop = (event) => {
  event.preventDefault();
  el("drop-zone").classList.remove("over");
  selectFile(event.dataTransfer.files[0]);
};
el("query-form").onsubmit = async (event) => {
  event.preventDefault();
  if (!selected || queryUploading) return;
  queryUploading = true;
  el("run-query").disabled = el("pick").disabled = true;
  el("query-error").hidden = true;
  el("query-progress").hidden = false;
  el("query-progress").value = 0;
  const version = ++queryVersion;
  message(el("task-state"), "正在上传视频…");
  const payload = new FormData(el("query-form"));
  payload.set("video", selected);
  try {
    const id = await upload(payload, (value) => { el("query-progress").value = value; });
    if (version === queryVersion) {
      selectedJobId = id;
      openJob(id);
    }
  } catch (error) {
    if (version === queryVersion) {
      message(el("query-error"), error.message, true);
      el("query-error").hidden = false;
      if (activeId) openJob(activeId, false);
      else message(el("task-state"), "请重新提交");
    }
  } finally {
    queryUploading = false;
    el("run-query").disabled = !selected;
    el("pick").disabled = false;
    el("query-progress").hidden = true;
  }
};
el("lookup-form").onsubmit = (event) => {
  event.preventDefault();
  const id = el("lookup-id").value.trim().toLowerCase();
  if (validId.test(id)) openJob(id);
  else {
    message(el("query-error"), "请输入有效的 32 位任务 ID。", true);
    el("query-error").hidden = false;
  }
};
el("lookup-id").oninput = () => { el("query-error").hidden = true; };

el("compare-again").onclick = async () => {
  const id = activeId;
  const control = el("compare-again");
  control.disabled = true;
  message(el("task-state"), "正在重新检索参考库…");
  try {
    const report = await request(jobURL(id) + "/comparison", {method: "POST"});
    if (id === activeId) { renderComparison(report); message(el("task-state"), "查重完成"); }
  } catch (error) {
    if (id === activeId) message(el("task-state"), error.message, true);
  } finally {
    control.disabled = false;
  }
};

document.querySelectorAll("[data-close]").forEach((control) => { control.onclick = () => control.closest("dialog").close(); });

function viewURL(view) {
  const url = new URL(location.href);
  url.hash = view === "library" ? "library" : "";
  return url;
}

function renderView() {
  const activeView = location.hash === "#library" ? "library" : "workbench";
  el("workbench").hidden = activeView !== "workbench";
  el("library-view").hidden = activeView !== "library";
  for (const link of viewLinks) {
    const view = link.dataset.view;
    link.href = viewURL(view);
    if (view === activeView && link.closest("nav")) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  document.dispatchEvent(new Event("catalog:view"));
}

for (const link of viewLinks) {
  link.addEventListener("click", (event) => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.defaultPrevented) return;
    event.preventDefault();
    const url = viewURL(link.dataset.view);
    if (url.href === location.href) return;
    history.pushState(null, "", url);
    renderView();
    window.scrollTo(0, 0);
  });
}

function restore() {
  renderView();
  const param = new URL(location.href).searchParams.get("job");
  const id = validId.test(param || "") ? param : null;
  if (id !== activeId) openJob(id, false);
}
window.addEventListener("popstate", restore);
window.addEventListener("hashchange", restore);
restore();
loadLibrary();
request("/healthz").then((result) => {
  const online = result.status === "ok" && result.tools?.ffmpeg && result.tools?.ffprobe;
  el("health").dataset.state = online ? "online" : "offline";
  el("health").textContent = online ? "服务在线" : "媒体工具异常";
}).catch(() => {
  el("health").dataset.state = "offline";
  el("health").textContent = "服务离线";
});
