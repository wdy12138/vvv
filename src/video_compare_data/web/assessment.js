"use strict";

const element = (id) => document.getElementById(id);
const single = location.pathname.endsWith("/single");
const mode = single ? "single" : "full";
const labels = ["一级", "二级", "三级", "四级", "五级"];
const validId = /^[0-9a-f]{32}$/;
const endpoint = "/v1/assessments";
let files = [];
let uploading = false;
let batchId = new URL(location.href).searchParams.get("batch");
let currentBatch;
let displayedLevel;
let workers = {1: 8, 2: 8, 3: 8, 4: 4, 5: 1};

function node(tag, text) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  return element;
}

async function get(path) {
  const response = await fetch(path, { cache: "no-store", signal: AbortSignal.timeout(10000) });
  if (!response.ok) throw new Error((await response.json().catch(() => null))?.detail || "服务未能响应请求。");
  return response.json();
}

function upload(body) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", endpoint);
    xhr.responseType = "json";
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) element("upload-progress").value = event.loaded / event.total * 100;
    };
    xhr.upload.onload = () => { element("form-status").textContent = "正在校验文件和等级…"; };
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
element("page-title").textContent = pageTitle;
element("nav-" + mode).setAttribute("aria-current", "page");
element("level-field").hidden = !single;
element("page-description").textContent = single ? "选择一个等级，提交该级的 50 条样片。" : "提交 1–5 级共 250 条样片，按级依次查重。";
element("input-hint").textContent = single ? "选择文件夹、多个 MP4 或一个 ZIP" : "选择分级或平铺文件夹，也可提交一个 ZIP";

function selectFiles(list) {
  files = [...list].filter((file) => /\.(mp4|zip)$/i.test(file.name) || /^(样本清单|manifest)\.json$/i.test(file.name));
  const archive = files.length === 1 && /\.zip$/i.test(files[0].name);
  const count = files.filter((file) => /\.mp4$/i.test(file.name)).length;
  const expected = single ? 50 : 250;
  element("selection").textContent = archive ? files[0].name : count ? "已选择 " + count + " 条视频" : "拖放待检视频或 ZIP";
  element("form-status").textContent = archive ? "提交后校验 ZIP 中的样片" : count ? count + " / " + expected + " 条" : "等待提交";
  element("form-error").hidden = true;
  element("start-assessment").disabled = uploading || (!archive && (count !== expected || files.some((file) => /\.zip$/i.test(file.name))));
}

for (const [control, input] of [["pick-folder", "folders"], ["pick-files", "files"]]) {
  element(control).onclick = () => { element(input).click(); };
  element(input).onchange = () => {
    selectFiles(element(input).files);
    element(input).value = "";
  };
}
const drop = element("assessment-drop");
drop.ondragover = (event) => { event.preventDefault(); };
drop.ondrop = (event) => {
  event.preventDefault();
  if (!uploading) selectFiles(event.dataTransfer.files);
};

function submitError(text) {
  element("form-error").textContent = text;
  element("form-error").hidden = false;
}

element("assessment-form").onsubmit = async (event) => {
  event.preventDefault();
  if (element("start-assessment").disabled) return;
  const body = new FormData();
  body.append("mode", mode);
  if (single) body.append("level", element("selected-level").value);
  for (const file of files) {
    body.append("files", file);
    body.append("paths", file.webkitRelativePath || file.name);
  }
  uploading = true;
  element("form-error").hidden = true;
  for (const id of ["start-assessment", "pick-folder", "pick-files", "selected-level"]) element(id).disabled = true;
  const progress = element("upload-progress");
  progress.hidden = false;
  progress.value = 0;
  element("form-status").textContent = "正在上传…";
  try {
    batchId = await upload(body);
    const url = new URL(location.href);
    url.searchParams.set("batch", batchId);
    history.replaceState(null, "", url);
    displayedLevel = single ? Number(element("selected-level").value) : 1;
    element("form-status").textContent = "考核已提交";
    element("answer-card").hidden = true;
    element("grade-progress").replaceChildren();
    element("sample-table").hidden = true;
    element("batch-warning").hidden = true;
    element("batch-status").textContent = "考核已排队。";
    files = [];
    element("selection").textContent = "拖放待检视频或 ZIP";
    watch(batchId);
  } catch (error) {
    submitError(error.message);
    element("form-status").textContent = "提交失败";
  } finally {
    uploading = false;
    progress.hidden = true;
    for (const id of ["pick-folder", "pick-files", "selected-level"]) element(id).disabled = false;
    element("start-assessment").disabled = !files.length;
  }
};

const sampleState = { queued: "等待处理", extracting: "提取画面", comparing: "正在查重", summarizing: "汇总结果" };
const finished = (item) => item.status === "completed" || item.status === "failed";
const range = (item) => Number(item.start_s).toFixed(2) + "–" + Number(item.end_s).toFixed(2) + " s";

function renderGradeRows() {
  const rows = currentBatch.samples.filter((sample) => sample.level === displayedLevel).map((sample) => {
    const row = node("tr");
    const state = sample.status === "failed" ? (sample.error || "处理失败") : sample.status === "completed" ?
      (sample.hit ? "已命中" : "无命中") : sampleState[sample.stage || sample.status] || "处理中";
    row.append(node("td", sample.filename), node("td", labels[sample.level - 1]), node("td", state));
    const match = node("td", sample.hit ? [sample.hit.title, sample.hit.episode].filter(Boolean).join(" · ") : "—");
    if (sample.warnings?.length) match.append(node("small", sample.warnings.join(" · ")));
    const ranges = node("td", sample.hit ? "样片 " + range(sample.hit.query) : "—");
    if (sample.hit) ranges.append(node("small", "原片 " + range(sample.hit.reference)));
    const preview = node("td");
    if (sample.status === "completed") {
      const link = node("a", "查看结果");
      link.href = "/?job=" + sample.job_id;
      preview.append(link);
    }
    row.append(match, ranges, preview);
    return row;
  });
  element("sample-rows").replaceChildren(...rows);
  element("sample-table").hidden = false;
}

function renderBatch(batch) {
  if (single && currentBatch?.id !== batch.id) element("selected-level").value = String(batch.level);
  currentBatch = batch;
  displayedLevel ||= batch.level || batch.active_level || 1;
  const complete = batch.samples.filter(finished).length;
  const failed = batch.samples.filter((sample) => sample.status === "failed").length;
  const matched = batch.samples.filter((sample) => sample.hit).length;
  const stages = { queued: "等待执行", running: batch.active_level ? labels[batch.active_level - 1] + "处理中" : "正在处理",
    completed: "考核完成", failed: "批次中断" };
  const progressText = stages[batch.status] + " · " + complete + " / " + batch.samples.length +
    " 条已处理 · " + matched + " 条命中" + (failed ? " · " + failed + " 条失败" : "");
  if (element("batch-status").textContent !== progressText) element("batch-status").textContent = progressText;
  element("batch-empty").hidden = true;
  const metadataGaps = batch.samples.filter((sample) => sample.hit && !(sample.hit.show_id && sample.hit.relative_path)).length;
  const warning = batch.error || [failed ? failed + " 条处理失败，答题卡对应结果留空。" : "",
    metadataGaps ? metadataGaps + " 条命中缺少考核原剧 ID 或原片相对路径，请复核。" : ""].filter(Boolean).join(" ");
  element("batch-warning").textContent = warning;
  element("batch-warning").hidden = !warning;
  const answer = element("answer-card");
  answer.hidden = batch.status !== "completed";
  if (!answer.hidden) answer.href = endpoint + "/" + batch.id + "/answer-card";
  const grades = element("grade-progress");
  for (const level of new Set(batch.samples.map((sample) => sample.level))) {
    const group = batch.samples.filter((sample) => sample.level === level);
    let control = grades.querySelector('[data-level="' + level + '"]');
    if (!control) {
      control = node("button");
      control.type = "button";
      control.className = "assessment-grade";
      control.dataset.level = level;
      control.append(node("strong", labels[level - 1]), node("progress"), node("small"));
      control.onclick = () => {
        displayedLevel = level;
        renderBatch(currentBatch);
      };
      grades.append(control);
    }
    const progress = control.querySelector("progress");
    progress.setAttribute("aria-label", labels[level - 1] + "进度");
    progress.max = group.length;
    progress.value = group.filter(finished).length;
    control.querySelector("small").textContent = progress.value + " / " + group.length + " · " + (workers[level] === 1 ? "串行" : workers[level] + " 条并发");
    control.setAttribute("aria-pressed", String(level === displayedLevel));
  }
  renderGradeRows();
}

async function watch(id) {
  let failures = 0;
  while (id === batchId) {
    try {
      const batch = await get(endpoint + "/" + id);
      if (id !== batchId) return;
      if (batch.mode !== mode) {
        element("batch-status").textContent = "此批次属于另一种考核入口。";
        return;
      }
      failures = 0;
      renderBatch(batch);
      if (batch.status === "completed" || batch.status === "failed") return;
    } catch (error) {
      if (++failures >= 3) {
        element("batch-status").textContent = "暂时无法读取批次。刷新页面可再次查看。";
        return;
      }
    }
    await new Promise((resolve) => setTimeout(resolve, 1600));
  }
}

get(endpoint + "/config").then((config) => {
  workers = config.workers;
  if (currentBatch) renderBatch(currentBatch);
}).catch(() => {});
get("/healthz").then(() => {
  element("health").dataset.state = "online";
  element("health").textContent = "服务在线";
}).catch(() => {
  element("health").dataset.state = "offline";
  element("health").textContent = "服务离线";
});
get("/v1/library").then(({scope}) => {
  element("scope-total").textContent = scope.episodes;
  element("scope-summary").textContent = scope.episodes ? "可检索已入库的分集" : "先在短剧库入库视频";
  element("visual-count").textContent = scope.visual + " / " + scope.episodes;
  const progress = element("visual-progress");
  progress.max = Math.max(1, scope.episodes);
  progress.value = scope.visual;
}).catch(() => { element("scope-summary").textContent = "暂时无法读取短剧库"; });

if (validId.test(batchId || "")) watch(batchId);
