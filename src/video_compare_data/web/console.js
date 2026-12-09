"use strict";

const byId = (id) => document.getElementById(id);
const fileInput = byId("video-file");
const uploadButton = byId("upload-button");
const uploadProgress = byId("upload-progress");
const dropZone = byId("drop-zone");
const jobInput = byId("lookup-id");
const sourceFilter = byId("source-filter");
const tabs = [...document.querySelectorAll("#result-tabs button")];
const jobIdPattern = /^[0-9a-f]{32}$/;
const pageSize = 20;
const sourceNames = { embedded_subtitle: "内嵌字幕", asr: "语音转写", ocr: "画面识字" };
const statusCopy = {
  idle: ["等待提交", "上传视频后，这里会显示检测进度。"],
  uploading: ["正在上传", "视频正在上传，请保持页面打开。"],
  loading: ["查询任务", "正在获取任务状态。"],
  queued: ["排队中", "视频已上传，等待检测。"],
  running: ["检测中", "服务正在提取媒体数据、画面和文字，页面会自动刷新状态。"],
  completed: ["已完成", "检测结果可在下方查看。"],
  failed: ["失败", "任务未完成。"]
};

let selectedFile = null;
let uploading = false;
let pollTimer;
let jobVersion = 0;
let activeJob = null;
let manifest = null;
let currentView = "timeline";
let page = 0;

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  if (className) node.className = className;
  return node;
}

function badge(node, state, label) {
  node.dataset.state = state;
  if (node.textContent !== label) node.textContent = label;
}

function report(state, detail) {
  const [label, fallback] = statusCopy[state] || statusCopy.loading;
  badge(byId("job-state"), state, label);
  const node = byId("task-detail");
  if (node.textContent !== (detail || fallback)) node.textContent = detail || fallback;
}

function uploadNotice(message = "") {
  byId("notice").textContent = message;
  byId("notice").hidden = !message;
}

function fileSize(size) {
  if (size < 1024) return size + " B";
  if (size < 1024 ** 2) return (size / 1024).toFixed(1) + " KiB";
  if (size < 1024 ** 3) return (size / 1024 ** 2).toFixed(1) + " MiB";
  return (size / 1024 ** 3).toFixed(2) + " GiB";
}

function timecode(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  const ms = Math.max(0, Math.round(value * 1000));
  const parts = [Math.floor(ms / 3600000), Math.floor(ms / 60000) % 60, Math.floor(ms / 1000) % 60];
  return parts.map((part) => String(part).padStart(2, "0")).join(":") + "." + String(ms % 1000).padStart(3, "0");
}

function acceptFile(file) {
  if (!file || uploading) return;
  selectedFile = file.size ? file : null;
  uploadNotice(selectedFile ? "" : "这个文件为空，请选择有效的视频。");
  byId("file-name").textContent = file.name;
  byId("file-detail").textContent = fileSize(file.size);
  byId("pick-file").textContent = "更换视频";
  uploadButton.disabled = !selectedFile;
}

function upload(file) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", "/v1/jobs");
    request.responseType = "json";
    request.upload.onprogress = (event) => {
      if (event.lengthComputable) uploadProgress.value = (event.loaded / event.total) * 100;
    };
    request.onload = () => {
      if (request.status === 202 && jobIdPattern.test(request.response?.job_id || "")) {
        resolve(request.response.job_id);
      } else {
        const detail = request.response?.detail;
        const fallback = request.status === 413 ? "视频超过服务允许的大小。" : "上传失败（HTTP " + request.status + "）。";
        reject(new Error(typeof detail === "string" ? detail : fallback));
      }
    };
    request.onerror = () => reject(new Error("网络连接中断，无法上传视频。"));
    const payload = new FormData();
    payload.append("video", file);
    request.send(payload);
  });
}

async function readJSON(path, signal = AbortSignal.timeout(15000)) {
  const response = await fetch(path, { cache: "no-store", signal });
  if (!response.ok) {
    const error = new Error("请求失败（HTTP " + response.status + "）。");
    error.status = response.status;
    throw error;
  }
  return response.json();
}

function clearResults() {
  manifest = null;
  byId("results-content").hidden = true;
  byId("results-empty").hidden = false;
  byId("result-file").hidden = true;
  byId("manifest-link").hidden = true;
  byId("result-items").replaceChildren();
}

function stopPolling() {
  window.clearTimeout(pollTimer);
  jobVersion += 1;
}

function openJob(id, updateURL = true) {
  stopPolling();
  clearResults();
  activeJob = id;
  byId("comparison-home").href = id ? "/?job=" + id : "/";
  if (!id) {
    byId("job-meta").hidden = true;
    report("idle");
    return;
  }
  jobInput.value = id;
  byId("job-id").textContent = id;
  byId("job-meta").hidden = false;
  report("loading");
  if (updateURL) {
    const url = new URL(window.location.href);
    url.searchParams.set("job", id);
    if (url.href !== window.location.href) history.pushState(null, "", url);
  }
  pollJob(id, jobVersion);
}

async function pollJob(id, version, failures = 0) {
  try {
    const base = "/v1/jobs/" + id;
    const job = await readJSON(base);
    if (job.status === "completed") {
      const result = await readJSON(base + "/manifest");
      if (version !== jobVersion) return;
      showManifest(result, id);
      report("completed");
      return;
    }
    if (version !== jobVersion) return;
    report(job.status, job.status === "failed" ? job.error : undefined);
    if (job.status === "running" || job.status === "queued") {
      pollTimer = window.setTimeout(() => pollJob(id, version), 1800);
    }
  } catch (error) {
    if (version !== jobVersion) return;
    if (error.status === 404) {
      report("failed", "找不到这个任务，请检查任务 ID。");
    } else if (failures < 2) {
      report("loading", "连接暂时中断，正在重试。");
      pollTimer = window.setTimeout(() => pollJob(id, version, failures + 1), 2600);
    } else {
      report("failed", "暂时无法读取任务，请点击「查询」重试。");
    }
  }
}

function showManifest(result, id) {
  manifest = result;
  page = 0;
  sourceFilter.value = "";
  currentView = "timeline";

  const video = result.media?.video_streams?.[0];
  const metrics = [
    ["视频时长", timecode(result.media?.duration_s)],
    ["画面尺寸", video?.width && video?.height ? video.width + " × " + video.height : "—"],
    ["画面采样", result.visual?.frame_count ?? "—"],
    ["文字片段", result.text_timeline?.length ?? "—"]
  ];
  byId("metrics").replaceChildren(...metrics.map(([label, value]) => {
    const metric = element("div", undefined, "metric");
    metric.append(element("dt", label), element("dd", value));
    return metric;
  }));

  const warnings = result.warnings || [];
  byId("warnings").hidden = !warnings.length;
  byId("warnings").open = false;
  byId("warning-title").textContent = "处理警告 · " + warnings.length;
  byId("warning-list").replaceChildren(...warnings.map((warning) => element("li", warning)));
  byId("result-file").textContent = result.source?.filename || "视频检测任务";
  byId("result-file").hidden = false;
  const exportLink = byId("manifest-link");
  exportLink.href = "/v1/jobs/" + id + "/manifest";
  exportLink.download = "video-detection-" + id + ".json";
  exportLink.hidden = false;
  byId("results-empty").hidden = true;
  byId("results-content").hidden = false;
  renderResults();
}

function makeTable(headers, rows) {
  const wrapper = element("div", undefined, "table-frame");
  const table = element("table");
  const head = table.createTHead().insertRow();
  for (const name of headers) {
    const heading = element("th", name);
    heading.scope = "col";
    head.append(heading);
  }
  const body = table.createTBody();
  for (const row of rows) {
    body.insertRow().append(...row.map(([value, css]) => element("td", value, css)));
  }
  wrapper.append(table);
  return wrapper;
}

function textTable(items, isTimeline) {
  const headers = ["时间范围", "来源", "文字"];
  if (!isTimeline) headers.push("字符指纹");
  return makeTable(headers, items.map((item) => {
    const range = timecode(item.start_s) + " – " + timecode(item.end_s);
    const sources = isTimeline ? [item.source] : (item.sources || []);
    const row = [
      [range, "mono time"],
      [sources.map((source) => sourceNames[source] || source).join("、") || "—"],
      [item.text || "—", "text-cell"]
    ];
    if (!isTimeline) row.push([item.char_simhash64 || "—", "mono"]);
    return row;
  }));
}

function frameGrid(items) {
  const grid = element("div", undefined, "frame-grid");
  for (const frame of items) {
    const figure = element("figure");
    const timestamp = timecode(frame.timestamp_s);
    if (frame.path) {
      const link = element("a");
      const path = frame.path.split("/").map(encodeURIComponent).join("/");
      link.href = "/v1/jobs/" + activeJob + "/artifacts/" + path;
      link.target = "_blank";
      link.rel = "noopener";
      const image = element("img");
      image.src = link.href;
      image.alt = timestamp + " 的抽样画面";
      image.loading = "lazy";
      link.append(image);
      figure.append(link);
    }
    const caption = element("figcaption");
    caption.append(element("strong", timestamp), element("span", frame.dhash64 || "—", "mono"));
    figure.append(caption);
    grid.append(figure);
  }
  return grid;
}

function renderResults() {
  const isTimeline = currentView === "timeline";
  const isFrames = currentView === "frames";
  byId("source-label").hidden = !isTimeline;
  for (const tab of tabs) tab.setAttribute("aria-pressed", String(tab.dataset.view === currentView));
  let items = isTimeline ? manifest.text_timeline : isFrames ? manifest.visual?.frames : manifest.text_windows?.windows;
  items = items || [];
  if (isTimeline && sourceFilter.value) items = items.filter((item) => item.source === sourceFilter.value);
  const pages = Math.ceil(items.length / pageSize);
  const visible = items.slice(page * pageSize, (page + 1) * pageSize);
  const content = !visible.length
    ? element("p", "没有符合条件的数据。", "empty")
    : isFrames ? frameGrid(visible) : textTable(visible, isTimeline);
  byId("result-items").replaceChildren(content);
  byId("pagination").hidden = pages <= 1;
  byId("page-index").textContent = "第 " + (page + 1) + " / " + pages + " 页";
  byId("previous-page").disabled = page === 0;
  byId("next-page").disabled = page + 1 >= pages;
}

byId("pick-file").onclick = () => fileInput.click();
fileInput.onchange = () => {
  acceptFile(fileInput.files[0]);
  fileInput.value = "";
};
dropZone.ondragover = (event) => {
  event.preventDefault();
  if (!uploading) dropZone.classList.add("is-over");
};
dropZone.ondragleave = (event) => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove("is-over");
};
dropZone.ondrop = (event) => {
  event.preventDefault();
  dropZone.classList.remove("is-over");
  acceptFile(event.dataTransfer.files[0]);
};
byId("upload-form").onsubmit = async (event) => {
  event.preventDefault();
  if (uploading || !selectedFile) return;
  stopPolling();
  const version = jobVersion;
  uploading = true;
  uploadButton.disabled = true;
  byId("pick-file").disabled = true;
  byId("lookup-form").querySelector("button").disabled = true;
  uploadProgress.hidden = false;
  uploadProgress.removeAttribute("value");
  uploadNotice();
  report("uploading");
  try {
    const id = await upload(selectedFile);
    if (version === jobVersion) openJob(id);
  } catch (error) {
    uploadNotice(error.message);
    if (version === jobVersion) {
      if (activeJob) openJob(activeJob, false);
      else report("idle");
    }
  } finally {
    uploading = false;
    uploadButton.disabled = !selectedFile;
    byId("pick-file").disabled = false;
    byId("lookup-form").querySelector("button").disabled = false;
    uploadProgress.hidden = true;
  }
};
byId("lookup-form").onsubmit = (event) => {
  event.preventDefault();
  const id = jobInput.value.trim().toLowerCase();
  if (!uploading && jobIdPattern.test(id)) openJob(id);
};
for (const tab of tabs) {
  tab.onclick = () => {
    currentView = tab.dataset.view;
    page = 0;
    renderResults();
  };
}
sourceFilter.onchange = () => { page = 0; renderResults(); };
byId("previous-page").onclick = () => { page -= 1; renderResults(); };
byId("next-page").onclick = () => { page += 1; renderResults(); };

function restoreURL() {
  const id = (new URL(window.location.href).searchParams.get("job") || "").toLowerCase();
  openJob(jobIdPattern.test(id) ? id : null, false);
}
window.addEventListener("popstate", restoreURL);
restoreURL();
readJSON("/healthz").then((health) => {
  if (health.status !== "ok" || !health.tools?.ffmpeg || !health.tools?.ffprobe) {
    badge(byId("service-health"), "offline", "服务配置异常");
  } else {
    badge(byId("service-health"), "online", "服务在线");
  }
}).catch(() => badge(byId("service-health"), "offline", "服务离线"));
