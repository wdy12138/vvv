"use strict";

const catalogForm = el("catalog-search-form");
const catalogInput = el("catalog-query");
const catalogEdit = el("catalog-edit-dialog");
const catalogDetail = el("catalog-detail");
const ingestForm = el("library-form");
const ingestStatus = el("library-status");
const ingestSubmit = ingestForm.querySelector('[type="submit"]');
const ingestQuery = el("ingest-query");
const catalogHistoryKey = "short-drama-searches";
const catalogNumber = new Intl.NumberFormat("zh-CN");
const catalogDate = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai", dateStyle: "medium", timeStyle: "medium",
});
const catalogBasic = {
  actors: "演员", completion_status: "完结状态", current_episodes: "当前集数", description: "简介",
};
const completionLabels = { ongoing: "连载中", completed: "已完结" };
let catalogVersion = 0;
let catalogCurrent = null;
let catalogEditing = null;
let ingestSeries = null;
let ingestSearchVersion = 0;

function createCatalogFields(parent, values = {}) {
  parent.classList.add("catalog-field-grid");
  parent.replaceChildren();
  for (const [key, title] of Object.entries(catalogBasic)) {
    const wide = ["actors", "description"].includes(key);
    const label = node("label", title, wide ? "catalog-field-wide" : undefined);
    const input = node(key === "description" ? "textarea" : key === "completion_status" ? "select" : "input");
    input.name = "meta_" + key;
    input.maxLength = key === "description" ? 5000 : 300;
    if (key === "current_episodes") {
      input.type = "number";
      input.min = 0;
      input.max = 100000;
      input.placeholder = "留空时显示已入库集数";
    }
    if (key === "completion_status") {
      for (const [value, text] of Object.entries({ "": "未标注", ...completionLabels })) {
        const option = node("option", text);
        option.value = value;
        input.append(option);
      }
    }
    if (key === "actors") input.placeholder = "多位演员用逗号分隔";
    const value = values[key];
    input.value = catalogFieldValue(value);
    label.append(input);
    parent.append(label);
  }
}

function catalogFieldValue(value) {
  return Array.isArray(value) ? value.join("、") : String(value ?? "");
}

function seriesDates(item) {
  const dates = node("dl", undefined, "series-dates");
  for (const [key, label] of [["created_at", "首次入库时间"], ["updated_at", "更新时间"]]) {
    const group = node("div");
    const value = node("dd");
    const date = item[key] ? new Date(item[key]) : null;
    if (date && Number.isFinite(date.getTime())) {
      const time = node("time", catalogDate.format(date));
      time.dateTime = item[key];
      value.append(time);
    } else {
      value.textContent = "未记录";
    }
    group.append(node("dt", label), value);
    dates.append(group);
  }
  return dates;
}

function catalogIconButton(label, iconClass, action) {
  const control = button("", action, "button icon-button");
  control.setAttribute("aria-label", label);
  control.title = label;
  const icon = node("span", undefined, "studio-icon " + iconClass);
  icon.setAttribute("aria-hidden", "true");
  control.append(icon);
  return control;
}

function catalogBack(action) {
  return catalogIconButton("返回短剧列表", "icon-back", action);
}

function currentEpisodes(item) {
  const declared = item.metadata.current_episodes;
  return declared == null ? "已入库 " + item.indexed_episodes + " 集" : "当前 " + declared + " 集";
}

function readCatalogHistory() {
  try {
    const saved = JSON.parse(localStorage.getItem(catalogHistoryKey));
    return Array.isArray(saved) ? saved.filter((item) => typeof item === "string").slice(0, 10) : [];
  } catch {
    return [];
  }
}

function saveCatalogSearch(query) {
  const current = readCatalogHistory().filter((item) => item.toLowerCase() !== query.toLowerCase());
  try {
    localStorage.setItem(catalogHistoryKey, JSON.stringify([query, ...current].slice(0, 10)));
  } catch {
    // Searching remains available if local browser storage is disabled.
  }
}

function renderCatalogHistory() {
  const previous = readCatalogHistory();
  const terms = previous.length ? previous : ["宠妃", "重生 复仇", "穿越", "废土", "修仙"];
  el("catalog-suggestions").replaceChildren(
    node("span", previous.length ? "历史搜索" : "试试搜索"),
    ...terms.map((term, index) => {
      const search = button(term, () => submitCatalogQuery(term), "catalog-chip");
      if (!previous.length) return search;
      const row = node("span", undefined, "catalog-history-item");
      const remove = catalogIconButton("删除搜索记录：" + term, "icon-close",
        (event) => removeCatalogSearch(term, index, event.detail === 0));
      remove.classList.add("catalog-history-remove");
      row.append(search, remove);
      return row;
    }),
  );
}

function removeCatalogSearch(term, index, moveFocus) {
  const state = el("catalog-history-status");
  const remaining = readCatalogHistory().filter((value) => value !== term);
  try {
    if (remaining.length) localStorage.setItem(catalogHistoryKey, JSON.stringify(remaining));
    else localStorage.removeItem(catalogHistoryKey);
  } catch {
    message(state, "搜索记录删除失败", true);
    return;
  }
  const suggestions = el("catalog-suggestions");
  const scrollLeft = suggestions.scrollLeft;
  renderCatalogHistory();
  suggestions.scrollLeft = scrollLeft;
  if (moveFocus) {
    const controls = suggestions.querySelectorAll(".catalog-history-remove");
    const next = controls[Math.min(index, controls.length - 1)] ?? catalogInput;
    next.focus();
  }
  message(state, "已删除搜索记录：" + term);
}

function catalogURL(changes) {
  const url = new URL(location.href);
  url.hash = "library";
  for (const [key, value] of Object.entries(changes)) {
    if (value) url.searchParams.set(key, value);
    else url.searchParams.delete(key);
  }
  return url;
}

function navigateCatalog(changes) {
  const url = catalogURL(changes);
  if (url.href !== location.href) {
    history.replaceState({ ...history.state, catalogScroll: window.scrollY }, "");
    history.pushState(changes.series ? { catalogFromList: true } : null, "", url);
  }
  window.scrollTo(0, 0);
  openCatalog();
}

function submitCatalogQuery(value) {
  const query = value.trim().replace(/\s+/g, " ");
  if (!query) return;
  saveCatalogSearch(query);
  const changes = { q: query, page: null, series: null };
  if (catalogURL(changes).href === location.href) renderCatalogHistory();
  else navigateCatalog(changes);
}

function highlight(target, value, query) {
  const terms = query.toLowerCase().split(/\s+/).filter(Boolean).sort((a, b) => b.length - a.length);
  const lower = value.toLowerCase();
  let cursor = 0;
  while (cursor < value.length && terms.length) {
    let best = null;
    for (const term of terms) {
      const index = lower.indexOf(term, cursor);
      if (index >= 0 && (!best || index < best.index)) best = { index, length: term.length };
    }
    if (!best) break;
    target.append(value.slice(cursor, best.index), node("mark", value.slice(best.index, best.index + best.length)));
    cursor = best.index + best.length;
  }
  target.append(value.slice(cursor));
}

function coverOf(item, css = "catalog-cover") {
  const frame = node("div", undefined, css);
  const fallback = node("span", "暂无封面");
  frame.append(fallback);
  if (item.cover) {
    const image = node("img");
    image.src = item.cover.job_id
      ? artifact(item.cover.job_id, item.cover.path)
      : "/v1/series/" + item.id + "/cover?v=" + encodeURIComponent(item.cover.path);
    image.alt = item.title + "封面";
    image.loading = "lazy";
    image.addEventListener("load", () => { fallback.hidden = true; }, { once: true });
    image.addEventListener("error", () => image.remove(), { once: true });
    frame.append(image);
  }
  return frame;
}

function catalogLabel(value, query = "", warm = false) {
  const tag = node("span", undefined, warm ? "catalog-label warm" : "catalog-label");
  highlight(tag, value, query);
  return tag;
}

function seriesCard(item, query) {
  const link = node("a", undefined, "panel series-card");
  link.href = catalogURL({ series: item.id });
  link.onclick = (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    navigateCatalog({ series: item.id });
  };
  const body = node("div", undefined, "series-card-body");
  const heading = node("h3");
  heading.title = item.title;
  highlight(heading, item.title, query);
  const tags = node("div", undefined, "catalog-labels");
  for (const label of (item.metadata.actors || []).slice(0, 2)) {
    tags.append(catalogLabel(label, query));
  }
  const state = completionLabels[item.metadata.completion_status];
  const info = node("div", undefined, "series-card-status");
  info.append(node("p", currentEpisodes(item)));
  if (state) info.append(catalogLabel(state, "", item.metadata.completion_status === "completed"));
  body.append(heading, tags, info);
  link.append(coverOf(item), body);
  return link;
}

function renderCatalogPage(payload, query) {
  el("catalog-total").textContent = catalogNumber.format(payload.stats.series);
  el("catalog-yesterday").textContent = "+" + catalogNumber.format(payload.stats.yesterday);
  el("catalog-count").textContent = query
    ? "共检索到 " + catalogNumber.format(payload.total) + " 条关于「" + query + "」的相关短剧"
    : "共 " + catalogNumber.format(payload.total) + " 部短剧";
  const grid = el("library-grid");
  grid.replaceChildren(...payload.items.map((item) => seriesCard(item, query)));
  const status = el("catalog-state");
  status.hidden = payload.items.length > 0;
  status.textContent = query ? "暂未找到匹配的剧集" : "短剧库为空，入库后可在这里搜索和播放。";
  const pagination = el("catalog-pagination");
  pagination.hidden = payload.pages <= 1;
  pagination.replaceChildren();
  if (payload.pages <= 1) return;
  const { page, page_size: size, pages, total } = payload;
  const label = node("span", "第 " + ((page - 1) * size + 1) + " 至 " + Math.min(page * size, total) + " 条，共 " + total + " 条结果");
  const controls = node("div", undefined, "catalog-page-buttons");
  const makePage = (number, text) => button(text, () => navigateCatalog({ page: number, series: null }));
  const prev = makePage(page - 1, "上一页");
  prev.disabled = page === 1;
  controls.append(prev);
  const indexes = [...new Set([1, page - 1, page, page + 1, pages])].filter((value) => value >= 1 && value <= pages).sort((a, b) => a - b);
  for (const [index, number] of indexes.entries()) {
    if (index > 0 && number - indexes[index - 1] > 1) controls.append(node("span", "…"));
    const go = makePage(number, number);
    if (number === page) go.setAttribute("aria-current", "page");
    controls.append(go);
  }
  const next = makePage(page + 1, "下一页");
  next.disabled = page === pages;
  controls.append(next);
  pagination.append(label, controls);
}

function openCatalogEditor(item) {
  catalogEditing = item.id;
  const form = el("catalog-edit-form");
  form.reset();
  form.elements.title.value = item.title;
  createCatalogFields(el("edit-fields"), item.metadata);
  message(el("catalog-edit-status"), "");
  catalogEdit.showModal();
}

function episodesSection(item) {
  const section = node("section", undefined, "panel detail-panel");
  const head = node("header", undefined, "section-head");
  const labels = node("div");
  labels.append(node("h2", "剧集视频"), node("p", "点击播放，多选后可下载"));
  const actions = node("div", undefined, "actions");
  const selected = new Set();
  const tiles = node("div", undefined, "episode-grid");
  let multi = false;
  const originalDownload = node("a", "下载", "button");
  originalDownload.setAttribute("aria-disabled", "true");
  const selectionCount = node("span", "", "selection-count");
  selectionCount.setAttribute("aria-live", "polite");
  const selectAll = button("全选", () => {
    const remove = selected.size === item.episodes.length;
    selected.clear();
    if (!remove) for (const episode of item.episodes) selected.add(episode.id);
    renderEpisodes();
  });
  selectAll.hidden = true;
  const toggle = button("多选", () => {
    multi = !multi;
    selected.clear();
    renderEpisodes();
  }, "button");
  actions.append(selectionCount, toggle, selectAll, originalDownload);
  head.append(labels, actions);
  section.append(head, tiles);

  function updateSelection() {
    selectionCount.textContent = multi ? "已选 " + selected.size + " 集" : "";
    selectAll.textContent = selected.size === item.episodes.length ? "取消全选" : "全选";
    originalDownload.setAttribute("aria-disabled", String(!selected.size));
    if (selected.size) {
      originalDownload.href = "/v1/series/" + item.id + "/download?episodes=" + encodeURIComponent([...selected].join(","));
      originalDownload.download = "";
    } else {
      originalDownload.removeAttribute("href");
    }
  }

  function renderEpisodes() {
    selectAll.hidden = !multi || !item.episodes.length;
    toggle.disabled = !item.episodes.length;
    toggle.textContent = multi ? "取消多选" : "多选";
    tiles.replaceChildren(...item.episodes.map((episode, index) => {
      const label = episode.episode || "第 " + (index + 1) + " 集";
      if (!multi) return button(label, () => showReference({ ...episode, episode: label, title: item.title }), "button episode-tile");
      const field = node("label", undefined, "episode-tile");
      const input = node("input");
      input.type = "checkbox";
      input.checked = selected.has(episode.id);
      input.onchange = () => {
        if (input.checked) selected.add(episode.id);
        else selected.delete(episode.id);
        updateSelection();
      };
      field.append(input, label);
      return field;
    }));
    updateSelection();
  }
  renderEpisodes();
  return section;
}

function renderSeries(item) {
  const details = item.metadata;
  const trail = node("nav", undefined, "catalog-detail-trail");
  trail.setAttribute("aria-label", "短剧位置");
  const back = catalogBack(() => {
    if (history.state?.catalogFromList) history.back();
    else navigateCatalog({ series: null });
  });
  trail.append(back, node("span", item.title));

  const overview = node("section", undefined, "panel series-overview");
  const body = node("div", undefined, "series-overview-body");
  const head = node("header", undefined, "section-head");
  const heading = node("h1", item.title);
  head.append(heading);
  const tags = node("div", undefined, "catalog-labels");
  tags.append(catalogLabel(completionLabels[details.completion_status] || "未标注完结状态", "", details.completion_status === "completed"));
  tags.append(catalogLabel(currentEpisodes(item)));
  if (details.current_episodes != null && details.current_episodes !== item.indexed_episodes) {
    tags.append(catalogLabel("已入库 " + item.indexed_episodes + " 集"));
  }
  const cast = node("p", "演员：" + ((details.actors || []).join("、") || "暂无"), "series-cast");
  const synopsis = node("p", "简介：" + (details.description || "暂无"), "series-synopsis clamped");
  const synopsisToggle = button("展开简介", () => {
    synopsis.classList.toggle("clamped");
    const collapsed = synopsis.classList.contains("clamped");
    synopsisToggle.textContent = collapsed ? "展开简介" : "收起简介";
    synopsisToggle.setAttribute("aria-expanded", String(!collapsed));
  }, "button small");
  synopsisToggle.hidden = true;
  synopsisToggle.setAttribute("aria-expanded", "false");
  const actions = node("div", undefined, "series-detail-actions");
  actions.append(
    button("编辑作品资料", () => openCatalogEditor(item)),
    button("为本剧添加分集", () => openIngest(item)),
  );
  body.append(head, tags, cast, synopsis, synopsisToggle, seriesDates(item), actions);
  overview.append(coverOf(item, "catalog-cover detail-cover"), body);
  catalogDetail.replaceChildren(trail, overview, episodesSection(item));
  requestAnimationFrame(() => { synopsisToggle.hidden = synopsis.scrollHeight <= synopsis.clientHeight + 1; });
}

async function openCatalog(restoreScroll = false, force = false) {
  if (location.hash !== "#library") return;
  const params = new URLSearchParams(location.search);
  const query = params.get("q") || "";
  const page = Math.max(1, Number.parseInt(params.get("page"), 10) || 1);
  const id = params.get("series");
  const key = JSON.stringify([query, page, id]);
  if (!force && key === catalogCurrent) return;
  catalogCurrent = key;
  const version = ++catalogVersion;
  const detailOpen = validId.test(id || "");
  const browse = el("catalog-browse");
  browse.hidden = detailOpen;
  catalogDetail.hidden = !detailOpen;
  if (detailOpen) {
    catalogDetail.replaceChildren(node("p", "正在加载作品资料…", "empty"));
  } else {
    catalogInput.value = query;
    el("catalog-clear").hidden = !query;
    el("catalog-intro").hidden = !!query;
    el("catalog-stats").hidden = !!query;
    el("catalog-crumb").hidden = !query;
    el("catalog-home").href = catalogURL({ q: null, page: null, series: null });
    el("catalog-search").classList.toggle("compact", !!query);
    el("catalog-heading").textContent = query ? "搜索结果" : "库内短剧";
    el("catalog-count").textContent = "";
    el("catalog-state").hidden = false;
    el("catalog-state").textContent = "正在加载短剧…";
    el("library-grid").replaceChildren(...Array.from({ length: 5 }, () => {
      const skeleton = node("div", undefined, "panel catalog-skeleton");
      skeleton.setAttribute("aria-hidden", "true");
      skeleton.append(node("div"), node("span"));
      return skeleton;
    }));
    el("catalog-pagination").hidden = true;
    renderCatalogHistory();
  }
  try {
    if (detailOpen) {
      const item = await request("/v1/series/" + id);
      if (version !== catalogVersion) return;
      renderSeries(item);
    } else {
      const data = await request("/v1/series?" + new URLSearchParams({ q: query.slice(0, 200), page }));
      if (version !== catalogVersion) return;
      renderCatalogPage(data, query);
    }
    if (restoreScroll && history.state?.catalogScroll) {
      requestAnimationFrame(() => window.scrollTo(0, history.state.catalogScroll));
    }
  } catch (error) {
    if (version !== catalogVersion) return;
    if (detailOpen && error.status === 404) {
      history.replaceState(history.state, "", catalogURL({ series: null }));
      return openCatalog(restoreScroll);
    }
    catalogCurrent = null;
    const target = detailOpen ? catalogDetail : el("catalog-state");
    if (!detailOpen) el("library-grid").replaceChildren();
    const retry = button("重试", () => openCatalog(false, true));
    target.replaceChildren(node("p", error.message + "，可重试。"), retry);
    if (detailOpen) target.append(catalogBack(() => navigateCatalog({ series: null })));
  }
}

function selectIngestSeries(item) {
  ingestSeries = item;
  ingestSearchVersion += 1;
  el("ingest-search").hidden = Boolean(item);
  el("ingest-selection").hidden = !item;
  el("ingest-selected-title").textContent = item ? "已选：" + item.title : "";
  el("ingest-results").replaceChildren();
  message(el("ingest-search-status"), "");
  ingestQuery.value = "";
  ingestForm.elements.library_title.value = item?.title ?? "";
  const coverInput = ingestForm.elements.library_cover;
  coverInput.value = "";
  coverInput.dispatchEvent(new Event("change"));
  const cover = el("ingest-cover");
  cover.replaceChildren(...(item ? [coverOf(item)] : []));
  cover.hidden = !item;
  const dates = el("ingest-dates");
  dates.replaceChildren(...(item ? [seriesDates(item)] : []));
  dates.hidden = !item;
  createCatalogFields(el("ingest-fields"), item?.metadata);
}

function openIngest(item) {
  if (!ingestSubmit.disabled && item) {
    selectIngestSeries(item);
    message(ingestStatus, "");
  }
  loadLibrary();
  libraryDialog.showModal();
}

async function searchIngestSeries(page = 1) {
  const query = ingestQuery.value.trim();
  const version = ++ingestSearchVersion;
  const results = el("ingest-results");
  const state = el("ingest-search-status");
  results.replaceChildren();
  message(state, "正在搜索短剧…");
  try {
    const data = await request("/v1/series?q=" + encodeURIComponent(query) + "&page=" + page);
    if (version !== ingestSearchVersion) return;
    message(state, data.total ? "找到 " + data.total + " 部短剧" : "未找到短剧，可直接填写剧名");
    for (const item of data.items) {
      const option = button(item.title, () => {
        selectIngestSeries(item);
        ingestForm.elements.library_title.focus();
      }, "button series-picker-option");
      option.append(node("small", "已入库 " + item.indexed_episodes + " 集"));
      results.append(option);
    }
    if (data.pages > 1) {
      const controls = node("div", undefined, "series-picker-pagination");
      const prev = button("上一页", () => searchIngestSeries(data.page - 1));
      const next = button("下一页", () => searchIngestSeries(data.page + 1));
      prev.disabled = data.page === 1;
      next.disabled = data.page === data.pages;
      controls.append(prev, next);
      results.append(controls);
    }
  } catch (error) {
    if (version === ingestSearchVersion) message(state, error.message, true);
  }
}

for (const picker of document.querySelectorAll("[data-file-picker]")) {
  const input = picker.querySelector("input");
  const filename = picker.querySelector("[data-file-name]");
  const updateName = () => { filename.textContent = input.files[0]?.name ?? "未选择文件"; };
  picker.querySelector("button").onclick = () => input.click();
  input.addEventListener("change", updateName);
  input.form.addEventListener("reset", () => queueMicrotask(updateName));
  updateName();
}

document.querySelectorAll("[data-manage]").forEach((control) => {
  control.onclick = () => openIngest();
});
el("ingest-clear").onclick = () => {
  selectIngestSeries(null);
  message(ingestStatus, "");
  ingestQuery.focus();
};
el("ingest-search-button").onclick = () => searchIngestSeries();
ingestQuery.onkeydown = (event) => {
  if (event.key === "Enter" && !event.isComposing) {
    event.preventDefault();
    searchIngestSeries();
  }
};
ingestForm.onsubmit = async (event) => {
  event.preventDefault();
  if (ingestSubmit.disabled) return;
  if (!ingestForm.elements.video.files.length) {
    message(ingestStatus, "请选择参考视频", true);
    ingestForm.querySelector('[data-file-picker] button').focus();
    return;
  }
  const payload = new FormData(ingestForm);
  if (!payload.get("library_cover")?.size) payload.delete("library_cover");
  const fields = {};
  for (const key of Object.keys(catalogBasic)) {
    const name = "meta_" + key;
    const value = payload.get(name).trim();
    if (ingestSeries ? value !== catalogFieldValue(ingestSeries.metadata[key]).trim() : value) {
      fields[key] = value;
    }
    payload.delete(name);
  }
  const selected = ingestSeries;
  if (selected) {
    payload.set("library_series_id", selected.id);
    if (payload.get("library_title").trim() === selected.title) payload.delete("library_title");
  }
  payload.set("library_metadata", JSON.stringify(fields));
  const controls = Array.from(ingestForm.elements).filter((control) => !control.disabled);
  for (const control of controls) control.disabled = true;
  ingestSearchVersion += 1;
  el("ingest-results").replaceChildren();
  message(el("ingest-search-status"), "");
  try {
    message(ingestStatus, "正在上传…");
    const id = await upload(payload, (percent) => message(ingestStatus, "上传 " + Math.floor(percent) + "%"));
    await watchJob(id, (job) => message(ingestStatus, stateText(job)));
    const updated = selected ? await request("/v1/series/" + selected.id).catch(() => null) : null;
    ingestForm.reset();
    selectIngestSeries(updated);
    await loadLibrary();
    document.dispatchEvent(new Event("catalog:changed"));
  } catch (error) {
    message(ingestStatus, error.message, true);
  } finally {
    for (const control of controls) control.disabled = false;
  }
};

catalogForm.onsubmit = (event) => { event.preventDefault(); submitCatalogQuery(catalogInput.value); };
el("catalog-home").onclick = (event) => {
  if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  navigateCatalog({ q: null, page: null, series: null });
};
catalogInput.oninput = () => { el("catalog-clear").hidden = !catalogInput.value; };
el("catalog-clear").onclick = () => {
  catalogInput.value = "";
  el("catalog-clear").hidden = true;
  catalogInput.focus();
};
el("catalog-edit-form").onsubmit = async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const submit = form.querySelector('button[type="submit"]');
  const payload = new FormData(form);
  const metadata = Object.fromEntries([...payload].filter(([key]) => key.startsWith("meta_"))
    .map(([key, value]) => [key.slice(5), value]));
  for (const key of Object.keys(metadata)) payload.delete("meta_" + key);
  if (!payload.get("library_cover")?.size) payload.delete("library_cover");
  payload.set("library_metadata", JSON.stringify(metadata));
  submit.disabled = true;
  try {
    await request("/v1/series/" + catalogEditing, {
      method: "PUT", body: payload,
    });
    catalogEdit.close();
    openCatalog(false, true);
  } catch (error) {
    message(el("catalog-edit-status"), error.message, true);
  } finally {
    submit.disabled = false;
  }
};
createCatalogFields(el("ingest-fields"));
document.addEventListener("catalog:view", () => {
  if (location.hash === "#library") openCatalog(true);
  else { catalogCurrent = null; catalogVersion += 1; }
});
document.addEventListener("catalog:changed", () => openCatalog(false, true));
openCatalog(true);
