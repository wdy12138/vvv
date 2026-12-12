"use strict";

const el = (id) => document.getElementById(id);
const kindLabels = { identical: "文件重复", visual: "画面相似", mirror: "镜像画面", sscd: "画面特征相似", isc21: "ISC21 画面特征相似", text: "对白或字幕相似" };
function node(tag, text, css) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (css) item.className = css;
  return item;
}

function message(target, text, isError = false) {
  target.textContent = text;
  target.classList.toggle("error", isError);
}

async function request(path, options = {}) {
  const response = await fetch(path, { cache: "no-store", ...options });
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    const error = new Error(typeof payload?.detail === "string" ? payload.detail : "请求失败（HTTP " + response.status + "）");
    error.status = response.status;
    throw error;
  }
  return response.json();
}

function time(value) {
  const seconds = Math.max(0, Math.round((value || 0) * 10));
  const minutes = Math.floor(seconds / 600);
  return minutes + ":" + String(Math.floor(seconds / 10) % 60).padStart(2, "0") + "." + seconds % 10;
}

const span = (range) => time(range.start_s) + "–" + time(range.end_s);
const titleOf = (item) => [item.title, item.episode].filter(Boolean).join(" · ");
const jobURL = (id) => "/v1/jobs/" + id;

function reviewRegion(hit) {
  const r = hit.query_region;
  // Older reports can describe the same full frame with or without a region.
  if (r && r.x === 0 && r.y === 0 && r.frame_width && r.frame_height &&
      ((r.width === r.frame_width && r.height === r.frame_height) ||
       (r.width === r.frame_width - r.frame_width % 2 && r.height === r.frame_height - r.frame_height % 2))) {
    return undefined;
  }
  return r;
}

function groupComparisonHits(hits) {
  const groups = [];
  const ranked = hits.map((hit, index) => ({ hit, index, region: reviewRegion(hit) }));
  function overlap(a, b) {
    const shorter = Math.min(a.end_s - a.start_s, b.end_s - b.start_s);
    return shorter > 0 ? (Math.min(a.end_s, b.end_s) - Math.max(a.start_s, b.start_s)) / shorter : 0;
  }
  const primary = [];
  // A complete match can rank behind several disjoint parts. Only fold parts
  // supported by that match itself, never by a chain of overlapping fragments.
  for (const entry of [...ranked].sort((a, b) => b.hit.score - a.hit.score ||
      b.hit.preview.duration_s - a.hit.preview.duration_s)) {
    const { hit } = entry;
    const parent = primary.find(({ hit: other, region }) =>
      !region && !entry.region && Boolean(hit.query_region) !== Boolean(other.query_region) &&
      hit.reference_video.id === other.reference_video.id &&
      ["query", "reference"].every((side) => overlap(hit[side], other[side]) > 0.8)
    );
    if (parent) entry.parent = parent;
    else primary.push(entry);
  }
  for (const entry of ranked.filter((item) => !item.parent)) {
    const { hit } = entry;
    const group = groups.find((entries) => entries.every(({ hit: other, region }) =>
      hit.reference_video.id === other.reference_video.id &&
      entry.region?.id === region?.id &&
      Boolean(hit.query_region) === Boolean(other.query_region) &&
      ["query", "reference"].every((side) => overlap(hit[side], other[side]) >= 0.3)
    ));
    if (group) group.push(entry);
    else groups.push([entry]);
  }
  for (const entry of ranked) {
    if (entry.parent) groups.find((group) => group.includes(entry.parent)).push(entry);
  }
  return groups;
}

document.body.insertAdjacentHTML("beforeend", `
  <dialog id="evidence-dialog" class="evidence-dialog" aria-labelledby="evidence-title">
    <header class="dialog-head"><div><h2 id="evidence-title">片段对照</h2><p id="evidence-subtitle"></p></div><button id="close-evidence" class="button icon-button" type="button" aria-label="关闭" title="关闭"><span class="studio-icon icon-close" aria-hidden="true"></span></button></header>
    <div class="dialog-body" id="evidence-body">
      <div id="sample-context" hidden>
        <strong id="sample-filename"></strong>
        <label id="match-picker" hidden>切换片段<select id="match-choice"></select></label>
      </div>
      <div class="video-pair">
        <section id="query-preview"><h3>上传片段</h3><p id="query-range"></p><video id="query-video" controls playsinline preload="metadata"></video></section>
        <section><h3 id="reference-label">库内片段</h3><p id="reference-range"></p><video id="reference-video" controls playsinline preload="metadata" muted></video></section>
      </div>
      <div class="player-actions" id="pair-actions">
        <button class="button primary" id="replay" type="button">从头对照播放</button>
        <button class="button" id="pause" type="button">播放两侧</button>
        <span id="play-status" aria-live="polite"></span>
      </div>
      <section class="evidence" id="evidence-section">
        <h3>命中依据</h3>
        <div id="evidence-notes"></div>
      </section>
    </div>
  </dialog>`);
const evidenceDialog = el("evidence-dialog");
const players = [el("query-video"), el("reference-video")];
const pairToggle = el("pause");
let paired = false;
let pairPlayAttempt = 0;
let mediaRanges = [];
let referenceStreamVersion = 0;
let referenceHls = null;
let referenceStreamFallback = null;

function prepareDialog(title, subtitle, single) {
  if (el("library-dialog")?.open) el("library-dialog").close();
  releaseMedia();
  el("evidence-body").hidden = false;
  el("evidence-title").textContent = title;
  el("evidence-subtitle").textContent = subtitle;
  el("query-preview").hidden = single;
  el("query-preview").parentElement.classList.toggle("single", single);
  el("pair-actions").hidden = single;
  el("evidence-section").hidden = single;
  el("play-status").textContent = "";
  el("reference-label").textContent = single ? "参考视频" : "库内片段";
  el("reference-video").muted = !single;
}

function stopReferenceStream() {
  referenceStreamVersion++;
  referenceStreamFallback = null;
  referenceHls?.destroy();
  referenceHls = null;
}

async function setReferenceMedia(videoId, fileUrl, start = -1) {
  const version = referenceStreamVersion;
  const player = players[1];
  const useFile = () => {
    if (version !== referenceStreamVersion) return;
    if (paired) pausePair();
    stopReferenceStream();
    player.src = fileUrl;
  };
  try {
    const {hls_url: url} = await request("/v1/library/" + encodeURIComponent(videoId) + "/stream");
    if (version !== referenceStreamVersion) return;
    if (url && window.Hls?.isSupported()) {
      const stream = new window.Hls({startPosition: start});
      referenceHls = stream;
      referenceStreamFallback = useFile;
      stream.on(window.Hls.Events.ERROR, (_, details) => { if (details.fatal) useFile(); });
      stream.attachMedia(player);
      stream.loadSource(url);
    } else if (url && player.canPlayType("application/vnd.apple.mpegurl")) {
      referenceStreamFallback = useFile;
      player.src = url;
    } else {
      useFile();
    }
  } catch {
    useFile();
  }
}

function showReference(item) {
  prepareDialog(titleOf(item), "库内参考视频", true);
  el("reference-range").textContent = "时长 " + time(item.duration_s);
  if (!evidenceDialog.open) evidenceDialog.showModal();
  setReferenceMedia(item.id, "/v1/library/" + item.id + "/media");
}

function showMatch(report, index) {
  const hit = report.hits[index];
  const kinds = hit.kinds.map((kind) => kindLabels[kind]).join(" · ");
  const rate = hit.reference_rate || 1;
  const direct = Boolean(hit.query.media_url && hit.reference.media_url);
  const duration = direct ? Math.min(hit.query.end_s - hit.query.start_s,
    (hit.reference.end_s - hit.reference.start_s) / rate) : hit.preview.duration_s;
  prepareDialog(titleOf(hit.reference_video), kinds + " · 证据 " + hit.score + " 分 · 对照 " + duration.toFixed(2) + " 秒", false);
  const region = reviewRegion(hit);
  el("query-range").textContent = (region ? "子画面 " + region.id : "原始命中") + " " + span(hit.query);
  el("reference-range").textContent = "原始命中 " + span(hit.reference);
  const base = jobURL(report.job_id) + "/matches/" + index + "/";
  const revision = "?revision=" + encodeURIComponent(report.revision || "");
  mediaRanges = ["query", "reference"].map((side, index) => {
    const fallback = base + side + ".mp4" + revision;
    if (!direct) {
      players[index].src = fallback;
      return {start: 0, end: duration, rate: 1};
    }
    const sideRate = index ? rate : 1;
    const start = hit[side].start_s;
    const end = Math.min(hit[side].end_s, start + duration * sideRate);
    const fileUrl = hit[side].media_url + "#t=" + start + "," + end;
    if (side === "reference") setReferenceMedia(hit.reference_video.id, fileUrl, start);
    else players[index].src = fileUrl;
    return {start, end, rate: sideRate, fallback, fallbackDuration: hit.preview.duration_s};
  });
  const notes = [];
  if (hit.kinds.includes("identical")) notes.push(node("p", "上传文件与库内文件的 SHA-256 一致。"));
  if (hit.reference_rate && hit.reference_rate !== 1) {
    notes.push(node("p", "库内片段按 " + hit.reference_rate + " 倍速对齐播放。"));
  }
  if (hit.anchor_count) {
    const label = hit.anchor_count + " 组按时间对齐的画面";
    const details = node("details", undefined, "evidence-note");
    details.append(node("summary", label));
    for (const anchor of hit.anchors) {
      const evidence = anchor.geometry_inliers ? "几何一致特征点 " + anchor.geometry_inliers :
        (anchor.metric === "cosine_distance" ? "余弦距离 " : "指纹距离 ") + anchor.distance;
      details.append(node("p", "上传 " + time(anchor.query_s) + " · 库内 " + time(anchor.reference_s) + " · " + evidence));
    }
    notes.push(details);
  }
  for (const pair of hit.pairs) {
    const entry = node("article", undefined, "evidence-note");
    const retrieval = pair.retrieval || {};
    const methods = [];
    if (Number.isFinite(retrieval.fts5)) methods.push("FTS5 字面匹配");
    if (Number.isFinite(retrieval.mysql_ngram)) methods.push("MySQL ngram 字面匹配");
    if (Number.isFinite(retrieval.bge)) {
      const backend = report.bge_vector_store === "milvus" ? "（Milvus）" : "";
      methods.push("BGE 语义匹配" + backend + " · " + retrieval.bge.toFixed(3));
    }
    if (methods.length) entry.append(node("p", methods.join(" · ")));
    const textSource = {embedded_subtitle: "字幕", asr: "对白", ocr: "画面文字"};
    for (const [label, part] of [["上传", pair.query], ["库内", pair.reference]]) {
      const source = textSource[part.source];
      entry.append(
        node("time", label + " " + span(part) + (source ? " · " + source : "")),
        node("div", part.text),
      );
    }
    notes.push(entry);
  }
  notes.push(node("p", "分值衡量证据强度，需结合原片和权属人工复核。"));
  el("evidence-notes").replaceChildren(...notes);
  if (!evidenceDialog.open) evidenceDialog.showModal();
}

function pairIsPlaying() {
  return players.some((player) => !player.paused && !player.ended);
}

function updatePairToggle() {
  pairToggle.textContent = pairIsPlaying() ? "暂停两侧" : "播放两侧";
}

async function playPair(restart = false) {
  if (mediaRanges.length !== players.length) return;
  const attempt = ++pairPlayAttempt;
  const atEnd = players.some((player, index) => player.ended || player.currentTime >= mediaRanges[index].end - .04);
  const offset = restart || atEnd ? 0 : Math.max(0, players[0].currentTime - mediaRanges[0].start);
  paired = true;
  for (const [index, player] of players.entries()) {
    const {start, end, rate} = mediaRanges[index];
    const target = Math.min(end, start + offset * rate);
    if (restart || atEnd || Math.abs(player.currentTime - target) > .04) player.currentTime = target;
    player.playbackRate = rate;
  }
  const pending = players.map((player) => player.play());
  updatePairToggle();
  const started = await Promise.allSettled(pending);
  if (attempt !== pairPlayAttempt || !evidenceDialog.open) return;
  if (started.some((result) => result.status === "rejected")) {
    pausePair();
    message(el("play-status"), "片段仍在准备，请稍后重试。");
  } else {
    message(el("play-status"), "");
  }
}

function pausePair() {
  pairPlayAttempt++;
  paired = false;
  players.forEach((player) => player.pause());
  updatePairToggle();
}

el("replay").onclick = () => playPair(true);
pairToggle.onclick = () => pairIsPlaying() ? pausePair() : playPair();
for (const [index, player] of players.entries()) {
  player.onloadedmetadata = () => {
    const range = mediaRanges[index];
    player.playbackRate = range?.rate || 1;
    if (range && range.start > 0 && player.currentTime < range.start) player.currentTime = range.start;
  };
  player.onseeking = () => {
    const range = mediaRanges[index];
    if (!range) return;
    if (player.currentTime < range.start) player.currentTime = range.start;
    else if (player.currentTime > range.end + .04) player.currentTime = range.end;
  };
  player.ontimeupdate = () => {
    const range = mediaRanges[index];
    if (!range || player.paused) return;
    if (player.currentTime >= range.end - .04) {
      if (paired) pausePair();
      else player.pause();
      return;
    }
    if (index === 0 && paired && !players[1].paused) {
      const reference = mediaRanges[1];
      const target = Math.min(reference.end, reference.start + Math.max(0, player.currentTime - range.start) * reference.rate);
      if (Math.abs(target - players[1].currentTime) > .4) players[1].currentTime = target;
    }
  };
  player.onplay = updatePairToggle;
  player.onpause = () => {
    const range = mediaRanges[index];
    if (paired && range && player.currentTime >= range.end - .1) pausePair();
    else updatePairToggle();
  };
  player.onended = updatePairToggle;
  player.onerror = () => {
    if (!evidenceDialog.open || !player.hasAttribute("src")) return;
    if (index === 1 && referenceStreamFallback) {
      referenceStreamFallback();
      return;
    }
    const range = mediaRanges[index];
    if (range?.fallback) {
      pausePair();
      mediaRanges[index] = {start: 0, end: range.fallbackDuration, rate: 1};
      player.src = range.fallback;
      message(el("play-status"), "已切换到兼容预览");
    } else {
      message(el("evidence-subtitle"), "片段暂时无法播放，请关闭后重试。");
    }
  };
}
function releaseMedia() {
  pausePair();
  stopReferenceStream();
  mediaRanges = [];
  for (const player of players) {
    if (player.hasAttribute("src")) {
      player.removeAttribute("src");
      player.load();
    }
  }
}

el("close-evidence").onclick = () => evidenceDialog.close();
evidenceDialog.addEventListener("close", () => {
  releaseMedia();
  el("sample-context").hidden = true;
  el("match-choice").onchange = null;
  el("match-choice").replaceChildren();
});
