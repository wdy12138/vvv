"use strict";

const single = location.pathname.endsWith("/single");
const mode = single ? "single" : "full";
const labels = ["一级", "二级", "三级", "四级", "五级"];
const validId = /^[0-9a-f]{32}$/;
const endpoint = "/v1/assessments";
let files = [];
let uploading = false;
const lastBatchKey = "assessment:last:" + mode;
const batchPicker = el("batch-history");
let batchId;
let watchVersion = 0;
let currentBatch;
let concurrency;

function get(path) {
  return request(path, { signal: AbortSignal.timeout(10000) });
}

function upload(body) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", endpoint);
    xhr.responseType = "json";
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) el("upload-progress").value = event.loaded / event.total * 100;
    };
    xhr.upload.onload = () => { el("form-status").textContent = "正在校验文件…"; };
    xhr.onload = () => {
      if (xhr.status === 202 && validId.test(xhr.response?.id || "")) resolve(xhr.response.id);
      else reject(new Error(typeof xhr.response?.detail === "string" ? xhr.response.detail : "提交失败，请检查上传的文件。"));
    };
    xhr.onerror = () => reject(new Error("上传连接已中断。"));
    xhr.send(body);
  });
}

const pageTitle = single ? "单级考核" : "全量考核";
document.title = pageTitle + " · 视频查重";
el("page-title").textContent = pageTitle;
el("nav-" + mode).setAttribute("aria-current", "page");
el("level-field").hidden = !single;
el("level-column").hidden = !single;
if (!single) el("files").accept = ".mp4,.zip";
el("page-description").textContent = single ? "选择一个等级，提交一条或多条样片。" : "直接提交任意数量的 MP4，所有视频一起查重，无需分级。";
el("input-hint").textContent = "选择文件夹、MP4 或一个 ZIP";

function selectFiles(list) {
  files = [...list].filter((file) => /\.(mp4|zip)$/i.test(file.name) || (single && /^(样本清单|manifest)\.json$/i.test(file.name)));
  const archive = files.length === 1 && /\.zip$/i.test(files[0].name);
  const count = files.filter((file) => /\.mp4$/i.test(file.name)).length;
  const mixedArchive = !archive && files.some((file) => /\.zip$/i.test(file.name));
  el("selection").textContent = archive ? files[0].name : count ? "已选择 " + count + " 条视频" : "拖放待检视频或 ZIP";
  el("form-status").textContent = archive ? "提交后校验 ZIP 中的样片" : count ? "等待提交" : "请选择 MP4 或 ZIP";
  el("form-error").hidden = true;
  if (mixedArchive) submitError("请单独提交一个 ZIP，或直接选择 MP4。");
  el("start-assessment").disabled = uploading || mixedArchive || (!archive && !count);
}

for (const [control, input] of [["pick-folder", "folders"], ["pick-files", "files"]]) {
  el(control).onclick = () => { el(input).click(); };
  el(input).onchange = () => {
    selectFiles(el(input).files);
    el(input).value = "";
  };
}
const drop = el("assessment-drop");
drop.ondragover = (event) => { event.preventDefault(); };
drop.ondrop = (event) => {
  event.preventDefault();
  if (!uploading) selectFiles(event.dataTransfer.files);
};

function submitError(text) {
  el("form-error").textContent = text;
  el("form-error").hidden = false;
}

window.addEventListener("beforeunload", (event) => {
  if (!uploading && !files.length) return;
  event.preventDefault();
  event.returnValue = true;
});

function rememberBatch(id) {
  try { localStorage.setItem(lastBatchKey, id); } catch {}
  const url = new URL(location.href);
  if (url.searchParams.get("batch") !== id) {
    url.searchParams.set("batch", id);
    history.replaceState(null, "", url);
  }
}

function batchOption(batch) {
  const date = new Date(batch.created_at || batch.updated_at).toLocaleString("zh-CN", { hour12: false });
  const status = { queued: "排队中", running: "处理中", completed: "已完成", failed: "中断" };
  const grade = single ? labels[batch.level - 1] + " · " : "";
  return new Option(date + " · " + grade + (batch.count ?? batch.samples.length) + " 条 · " + status[batch.status], batch.id);
}

function openBatch(id) {
  batchId = id;
  currentBatch = undefined;
  batchPicker.value = id;
  for (const key of ["answer-card", "batch-progress", "sample-table", "batch-warning", "batch-empty"]) {
    el(key).hidden = true;
  }
  el("answer-card").removeAttribute("href");
  el("batch-status").textContent = "正在读取考核批次…";
  watch(id, ++watchVersion);
}

batchPicker.onchange = () => {
  const id = batchPicker.value;
  rememberBatch(id);
  openBatch(id);
};

async function restoreBatch() {
  const explicit = new URL(location.href).searchParams.get("batch");
  let saved;
  try { saved = localStorage.getItem(lastBatchKey); } catch {}
  const id = [explicit, saved].find((item) => validId.test(item || ""));
  if (id) openBatch(id);
  try {
    const items = await get(endpoint + "?mode=" + mode);
    if (!items.length) return;
    const containsCurrent = items.some((item) => item.id === batchId);
    batchPicker.replaceChildren(...items.map((item) => batchOption(item.id === currentBatch?.id ? currentBatch : item)));
    if (currentBatch && !containsCurrent) batchPicker.prepend(batchOption(currentBatch));
    el("history-field").hidden = false;
    if (!batchId || (batchId === saved && !explicit && !containsCurrent && !currentBatch)) {
      openBatch(items[0].id);
    } else {
      batchPicker.value = batchId;
    }
  } catch {
    if (!batchId) el("batch-status").textContent = "暂时无法读取历史批次，请刷新重试。";
  }
}

el("assessment-form").onsubmit = async (event) => {
  event.preventDefault();
  if (el("start-assessment").disabled) return;
  const body = new FormData();
  body.append("mode", mode);
  if (single) body.append("level", el("selected-level").value);
  for (const file of files) {
    body.append("files", file);
    body.append("paths", file.webkitRelativePath || file.name);
  }
  uploading = true;
  el("form-error").hidden = true;
  for (const id of ["start-assessment", "pick-folder", "pick-files", "selected-level"]) el(id).disabled = true;
  const progress = el("upload-progress");
  progress.hidden = false;
  progress.value = 0;
  el("form-status").textContent = "正在上传…";
  try {
    const id = await upload(body);
    rememberBatch(id);
    el("form-status").textContent = "考核已提交";
    files = [];
    el("selection").textContent = "拖放待检视频或 ZIP";
    openBatch(id);
  } catch (error) {
    submitError(error.message);
    el("form-status").textContent = "提交失败";
  } finally {
    uploading = false;
    progress.hidden = true;
    for (const id of ["pick-folder", "pick-files", "selected-level"]) el(id).disabled = false;
    el("start-assessment").disabled = !files.length;
  }
};

const sampleState = { queued: "等待处理", extracting: "提取画面", comparing: "正在查重", summarizing: "汇总结果" };
const finished = (item) => item.status === "completed" || item.status === "failed";
const range = (item) => Number(item.start_s).toFixed(2) + "–" + Number(item.end_s).toFixed(2) + " s";

async function reviewSample(sample) {
  const controller = new AbortController();
  evidenceDialog.addEventListener("close", () => controller.abort(), { once: true });
  el("evidence-title").textContent = sample.filename;
  el("evidence-subtitle").textContent = "正在读取查重结果…";
  el("evidence-body").hidden = true;
  evidenceDialog.showModal();
  try {
    const report = await request(jobURL(sample.job_id) + "/comparison", {
      signal: AbortSignal.any([controller.signal, AbortSignal.timeout(15000)]),
    });
    if (controller.signal.aborted || !evidenceDialog.open) return;
    const groups = groupComparisonHits(report.hits);
    if (!groups.length) {
      prepareDialog(sample.filename, "未发现达到当前阈值的相似片段。", true);
      el("reference-label").textContent = "上传样片";
      el("reference-range").textContent = "时长 " + time(sample.duration_s);
      el("reference-video").src = "/v1/media/" + sample.job_id;
      return;
    }
    el("sample-context").hidden = false;
    el("sample-filename").textContent = sample.filename;
    const choice = el("match-choice");
    el("match-picker").hidden = report.hits.length < 2;
    groups.forEach((group, number) => {
      for (const [position, { hit, index }] of group.entries()) {
        const label = "片段 " + (number + 1) + (position ? " · 重叠证据 " + position : "");
        choice.add(new Option(label + " · " + titleOf(hit.reference_video) + " · " +
          span(hit.query) + " · " + hit.score + " 分", String(index)));
      }
    });
    choice.onchange = () => showMatch(report, Number(choice.value));
    showMatch(report, groups[0][0].index);
  } catch (error) {
    if (!controller.signal.aborted) el("evidence-subtitle").textContent = "读取失败，请关闭后重试。" + error.message;
  }
}

function renderSampleRows() {
  const body = el("sample-rows");
  const samples = currentBatch.samples;
  if (body.dataset.batch !== currentBatch.id) {
    body.dataset.batch = currentBatch.id;
    body.replaceChildren();
  }
  samples.forEach((sample, index) => {
    // Polling must not detach the button that will regain focus when the dialog closes.
    const previous = body.rows[index];
    if (previous?.dataset.finished) return;
    const row = node("tr");
    if (finished(sample)) row.dataset.finished = "true";
    const state = sample.status === "failed" ? (sample.error || "处理失败") : sample.status === "completed" ?
      (sample.hit ? "已命中" : "无命中") : sampleState[sample.stage || sample.status] || "处理中";
    row.append(node("td", sample.filename));
    if (single) row.append(node("td", labels[sample.level - 1]));
    row.append(node("td", state));
    const match = node("td", sample.hit ? [sample.hit.title, sample.hit.episode].filter(Boolean).join(" · ") : "—");
    if (sample.warnings?.length) match.append(node("small", sample.warnings.join(" · ")));
    const ranges = node("td", sample.hit ? "样片 " + range(sample.hit.query) : "—");
    if (sample.hit) ranges.append(node("small", "原片 " + range(sample.hit.reference)));
    const preview = node("td");
    if (sample.status === "completed") {
      const review = node("button", "查看结果", "button small");
      review.type = "button";
      review.setAttribute("aria-haspopup", "dialog");
      review.setAttribute("aria-label", "查看结果 " + sample.filename);
      review.onclick = () => reviewSample(sample);
      preview.append(review);
    }
    row.append(match, ranges, preview);
    if (previous) previous.replaceWith(row);
    else body.append(row);
  });
  el("sample-table").hidden = false;
}

function renderBatch(batch) {
  if (currentBatch?.id !== batch.id) rememberBatch(batch.id);
  if (currentBatch?.status !== batch.status) {
    const option = batchOption(batch);
    const existing = batchPicker.querySelector('option[value="' + batch.id + '"]');
    if (existing) existing.replaceWith(option);
    else batchPicker.prepend(option);
    batchPicker.value = batch.id;
    el("history-field").hidden = false;
  }
  if (single && currentBatch?.id !== batch.id) el("selected-level").value = String(batch.level);
  currentBatch = batch;
  const complete = batch.samples.filter(finished).length;
  const failed = batch.samples.filter((sample) => sample.status === "failed").length;
  const matched = batch.samples.filter((sample) => sample.hit).length;
  const stages = { queued: "等待执行", running: batch.active_level ? labels[batch.active_level - 1] + "处理中" : "正在处理",
    completed: "考核完成", failed: "批次中断" };
  const progressText = stages[batch.status] + " · " + complete + " / " + batch.samples.length +
    " 条已处理 · " + matched + " 条命中" + (failed ? " · " + failed + " 条失败" : "");
  if (el("batch-status").textContent !== progressText) el("batch-status").textContent = progressText;
  el("batch-empty").hidden = true;
  const metadataGaps = batch.samples.filter((sample) => sample.hit && !sample.hit.show_id).length;
  const warning = batch.error || [failed ? failed + " 条处理失败，答题卡对应结果留空。" : "",
    metadataGaps ? metadataGaps + " 条命中缺少考核原剧 ID，请复核。" : ""].filter(Boolean).join(" ");
  el("batch-warning").textContent = warning;
  el("batch-warning").hidden = !warning;
  const answer = el("answer-card");
  answer.hidden = batch.status !== "completed";
  if (!answer.hidden) answer.href = endpoint + "/" + batch.id + "/answer-card";
  el("batch-progress").hidden = false;
  el("progress-title").textContent = single ? labels[batch.level - 1] : "全部样片";
  const progress = el("progress-bar");
  progress.max = batch.samples.length;
  progress.value = complete;
  el("progress-detail").textContent = complete + " / " + batch.samples.length +
    (concurrency ? " · " + concurrency + " 路并发" : "");
  renderSampleRows();
}

async function watch(id, version) {
  let failures = 0;
  while (version === watchVersion) {
    try {
      const batch = await get(endpoint + "/" + id);
      if (version !== watchVersion) return;
      if (batch.mode !== mode) {
        el("batch-status").textContent = "此批次属于另一种考核入口。";
        return;
      }
      renderBatch(batch);
      failures = 0;
      if (batch.status === "completed" || batch.status === "failed") return;
    } catch (error) {
      if (version !== watchVersion) return;
      if (error.status === 404) {
        el("batch-status").textContent = "未找到该批次，请选择其他考核批次。";
        return;
      }
      if (++failures >= 3) el("batch-status").textContent = "暂时无法读取批次，正在自动重试…";
    }
    await new Promise((resolve) => setTimeout(resolve, failures >= 3 ? 8000 : 1600));
  }
}

get(endpoint + "/config").then((config) => {
  concurrency = config.concurrency;
  if (currentBatch) renderBatch(currentBatch);
}).catch(() => {});
get("/healthz").then(() => {
  el("health").dataset.state = "online";
  el("health").textContent = "服务在线";
}).catch(() => {
  el("health").dataset.state = "offline";
  el("health").textContent = "服务离线";
});
get("/v1/library").then(({scope}) => {
  el("scope-total").textContent = scope.episodes;
  el("scope-summary").textContent = scope.episodes ? "可检索已入库的分集" : "先在短剧库入库视频";
  el("visual-count").textContent = scope.visual + " / " + scope.episodes;
  const progress = el("visual-progress");
  progress.max = Math.max(1, scope.episodes);
  progress.value = scope.visual;
}).catch(() => { el("scope-summary").textContent = "暂时无法读取短剧库"; });

restoreBatch();
