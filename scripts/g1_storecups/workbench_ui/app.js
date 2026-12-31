"use strict";

const $ = (id) => document.getElementById(id);
const labels = {
  workflow: "微调并评测",
  replay: "闭环评测",
  running: "运行中",
  completed: "已完成",
  failed: "失败",
  interrupted: "已中断"
};
const routes = {
  experiments: ["实验", "实验工作台", "训练 G1 + Dex1 收杯策略，查看闭环评测结果。"],
  datasets: ["数据集", "示范数据集", "选择默认数据，或导入兼容 G1 + Dex1 的本地示范。"],
  reports: ["报告", "评估报告", "查看历史训练指标、闭环成功率和逐场景结果。"]
};
const numberFormat = new Intl.NumberFormat("zh-CN");
let state = null;
let view = "experiments";
let filter = "all";
let detailId = null;
let loading = false;
let dataImport = null;
let toastTimer = 0;

function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = String(text);
  return element;
}
function icon(name) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  const use = document.createElementNS(ns, "use");
  svg.classList.add("icon");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", "#" + name);
  svg.append(use);
  return svg;
}
function safeLink(path) {
  if (typeof path !== "string" || !path) return null;
  try {
    const target = new URL(path, location.origin);
    return target.origin === location.origin && ["http:", "https:"].includes(target.protocol) ? target.href : null;
  } catch {
    return null;
  }
}
function link(path, text, className = "table-link") {
  const element = node("a", className, text);
  const href = safeLink(path);
  if (href) {
    element.href = href;
    element.target = "_blank";
    element.rel = "noopener";
  }
  return element;
}
function action(text, fn) {
  const button = node("button", "table-link", text);
  button.type = "button";
  button.addEventListener("click", fn);
  return button;
}
function showMessage(element, msg) {
  element.textContent = msg || "";
  element.hidden = !msg;
}
function toast(msg) {
  showMessage($("toast"), msg);
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => showMessage($("toast"), ""), 3200);
}
async function api(path, options = {}) {
  const response = await fetch(path, { cache: "no-store", ...options });
  let data;
  try {
    data = await response.json();
  } catch {
    data = null;
  }
  if (!response.ok) throw new Error(data?.error || "请求失败（HTTP " + response.status + "）");
  return data;
}
function post(path, body, signal) {
  return api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal
  });
}
function setConnection(value, label) {
  $("connection").dataset.state = value;
  $("connection").lastElementChild.textContent = label;
}
function formatNumber(n) {
  return n == null ? "—" : numberFormat.format(n);
}
function formatDate(value) {
  const date = new Date(value);
  if (!value || Number.isNaN(date.getTime())) return "—";
  return new Intl.DateTimeFormat("zh-CN", {
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false
  }).format(date);
}
function modelNames(report) {
  return Array.isArray(report.models) ? report.models.filter(Boolean).join(" / ") : "";
}
function badge(status) {
  const css = { completed: "ok", running: "live", failed: "fail", interrupted: "fail" }[status] || "";
  return node("span", "badge " + css, labels[status] || status);
}
async function refresh() {
  if (loading) return;
  loading = true;
  $("refresh").disabled = true;
  try {
    const data = await api("/api/state");
    if (!data || !Array.isArray(data.reports) || !Array.isArray(data.jobs) || !Array.isArray(data.datasets))
      throw new Error("服务返回的数据不完整。");
    const changed = JSON.stringify(state) !== JSON.stringify(data);
    state = data;
    setConnection("ready", "本机已连接");
    showMessage($("failure"), "");
    if (changed) render();
  } catch (error) {
    setConnection("error", "连接失败");
    showMessage($("failure"), "工作台数据读取失败：" + error.message + "。请检查服务后点击右上角刷新。");
    if (!state) $("list-content").replaceChildren(node("p", "empty", "尚未读取到实验数据。"));
  } finally {
    loading = false;
    $("refresh").disabled = false;
  }
}
function switchView() {
  const hash = location.hash.slice(1);
  if (hash === "content") return;
  view = Object.hasOwn(routes, hash) ? hash : "experiments";
  filter = "all";
  $("query").value = "";
  $("crumb").textContent = routes[view][0];
  $("page-title").textContent = routes[view][1];
  $("page-description").textContent = routes[view][2];
  document.title = routes[view][0] + " · PhysVal";
  $("primary-action").lastElementChild.textContent = view === "datasets" ? "导入数据集" : "新建任务";
  $("library-title").textContent = { experiments: "实验记录", reports: "报告列表", datasets: "本机数据集" }[view];
  $("query").placeholder = "搜索" + routes[view][0];
  $("query").setAttribute("aria-label", $("query").placeholder);
  document.querySelector(".filter").hidden = view === "datasets";
  document.querySelectorAll("nav [data-view]").forEach((item) => {
    if (item.dataset.view === view) item.setAttribute("aria-current", "page");
    else item.removeAttribute("aria-current");
  });
  closeMenu();
  render();
}
function closeMenu() {
  document.body.classList.remove("menu-open");
  $("menu-toggle").setAttribute("aria-expanded", "false");
  $("mobile-shade").hidden = true;
}
function renderOverview() {
  const row = $("overview");
  row.hidden = view !== "experiments" || !state;
  if (row.hidden) return;
  const card = node("article", "metrics-card");
  const heading = node("div", "summary-head");
  heading.append(node("h2", "", "实验概览"));
  const jump = node("a", "text-link", "查看报告");
  jump.href = "#reports";
  jump.append(icon("chevron"));
  heading.append(jump);
  const metrics = node("div", "metrics");
  const counts = [
    ["report", "训练报告", state.reports.filter((r) => r.kind === "workflow").length],
    ["cube", "闭环报告", state.reports.filter((r) => r.kind === "replay").length],
    ["chip", "运行中", state.jobs.filter((j) => j.status === "running").length]
  ];
  for (const [symbol, label, count] of counts) {
    const metric = node("div", "metric");
    const title = node("span", "metric-name");
    title.append(icon(symbol), label);
    metric.append(title, node("strong", "", formatNumber(count)));
    metrics.append(metric);
  }
  card.append(heading, metrics);
  const selected =
    state.reports.find((r) => r.kind === "replay" && safeLink(r.preview_url) && safeLink(r.video_url)) ||
    state.reports.find((r) => safeLink(r.preview_url));
  row.classList.toggle("solo", !selected);
  row.replaceChildren(card);
  if (selected) {
    const play = link(selected.video_url || selected.url, undefined, "preview");
    play.setAttribute("aria-label", (selected.video_url ? "播放回放：" : "查看报告：") + selected.title);
    const image = node("img");
    image.src = safeLink(selected.preview_url);
    image.alt = "";
    const caption = node("div", "preview-bottom");
    const info = node("div");
    info.append(
      node("strong", "", selected.video_url ? "闭环回放" : selected.title),
      node("small", "", modelNames(selected) || selected.title)
    );
    const lead = node("span", selected.video_url ? "play-dot" : "record-icon");
    if (!selected.video_url) lead.append(icon("report"));
    caption.append(lead, info);
    play.append(image, caption);
    row.append(play);
  }
}
function records() {
  const completed = new Map(
    state.jobs.filter((j) => j.status === "completed" && j.report_url).map((j) => [j.report_url, j.id])
  );
  const reports = state.reports.map((r) => ({
    ...r,
    status: "completed",
    isReport: true,
    jobId: completed.get(r.url)
  }));
  if (view === "reports") return reports;
  const linked = new Set(reports.map((r) => r.jobId));
  const jobs = state.jobs
    .filter((j) => !linked.has(j.id))
    .map((j) => ({ ...j, title: labels[j.kind] || j.kind, isReport: false }));
  return [...jobs, ...reports].sort(
    (a, b) =>
      Number(b.status === "running") - Number(a.status === "running") ||
      new Date(b.created_at) - new Date(a.created_at)
  );
}
function addCell(row, content, className = "") {
  const cell = node("td", className);
  cell.append(content);
  row.append(cell);
}
function makeTable(headers) {
  const table = node("table");
  const row = table.createTHead().insertRow();
  for (const label of headers) {
    const th = node("th", "", label);
    th.scope = "col";
    row.append(th);
  }
  return [table, table.createTBody()];
}
function recordTable(entries) {
  const [table, body] = makeTable([view === "reports" ? "报告名称" : "实验名称", "类型", "状态", "时间", "操作"]);
  for (const item of entries) {
    const row = body.insertRow();
    const first = node("div", "cell-main");
    const mark = node("span", "record-icon " + item.kind);
    mark.append(icon(item.kind === "workflow" ? "chip" : "cube"));
    const text = node("div", "cell-text");
    const title = item.isReport
      ? link(item.url, item.title, "record-heading")
      : node("span", "record-heading", item.title);
    const details = item.isReport
      ? [modelNames(item), item.episodes != null ? item.episodes + " 个布局" : ""].filter(Boolean).join(" · ")
      : item.id;
    text.append(title);
    if (details) text.append(node("small", "secondary-text", details));
    first.append(mark, text);
    addCell(row, first);
    addCell(row, item.kind === "workflow" ? "训练" : "闭环评测");
    addCell(row, badge(item.status));
    addCell(row, formatDate(item.created_at), "stamp");
    const open = item.isReport ? link(item.url, "查看报告") : action("查看日志", () => openDetails(item.id));
    open.append(icon(item.isReport ? "go" : "chevron"));
    const actions = node("div", "row-actions");
    if (view === "experiments" && item.jobId) actions.append(action("日志", () => openDetails(item.jobId)));
    actions.append(open);
    addCell(row, actions);
  }
  return table;
}
function datasetTable(items) {
  const [table, body] = makeTable(["数据集", "示范数", "总帧数", "帧率", "操作"]);
  for (const item of items) {
    const row = body.insertRow();
    const main = node("div", "cell-text");
    const title = node("div", "dataset-title");
    title.append(node("strong", "", item.name));
    if (item.default) title.append(node("span", "badge ok", "默认"));
    if (!item.available) title.append(node("span", "badge", "未就绪"));
    main.append(title, node("small", "dataset-path", item.path));
    addCell(row, main);
    addCell(row, formatNumber(item.episodes), "number-cell");
    addCell(row, formatNumber(item.frames), "number-cell");
    addCell(row, item.fps != null ? item.fps + " Hz" : "—", "number-cell");
    const use = action("用于训练", () => openJob(item.id));
    use.disabled = !item.available && !item.default;
    addCell(row, use);
  }
  return table;
}
function renderList() {
  document
    .querySelectorAll("[data-filter]")
    .forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.filter === filter)));
  if (!state) return;
  const query = $("query").value.trim().toLowerCase();
  const all = view === "datasets" ? state.datasets : records();
  const visible = all.filter(
    (x) =>
      (view === "datasets" || filter === "all" || x.kind === filter) &&
      [x.title, x.name, x.id, x.path, modelNames(x), labels[x.kind], labels[x.status]]
        .filter(Boolean)
        .join(" ")
        .toLowerCase()
        .includes(query)
  );
  $("list-count").textContent = formatNumber(visible.length);
  const empty =
    query || filter !== "all"
      ? "没有匹配的记录，请调整筛选条件。"
      : view === "datasets"
        ? "还没有数据集，点击「导入数据集」开始。"
        : "还没有记录，完成实验后会在这里显示。";
  $("list-content").replaceChildren(
    visible.length
      ? view === "datasets"
        ? datasetTable(visible)
        : recordTable(visible)
      : node("p", "empty", empty)
  );
}
function render() {
  renderOverview();
  renderList();
  $("primary-action").disabled = !state;
}
function setFieldsEnabled(container, enabled) {
  container.hidden = !enabled;
  container.querySelectorAll("input, select").forEach((input) => (input.disabled = !enabled));
}
function setJobKind() {
  const workflow = $("job-form").elements.kind.value === "workflow";
  setFieldsEnabled($("train-fields"), workflow);
  setFieldsEnabled($("replay-fields"), !workflow);
  setFieldsEnabled($("checkpoint-list"), !workflow && $("checkpoint-mode").value === "pair");
}
function setValidationLimit() {
  const input = $("job-form").elements.val_episodes;
  const dataset = state.datasets.find((d) => d.id === $("job-dataset").value);
  if (Number.isInteger(dataset?.episodes) && dataset.episodes > 1) {
    input.max = dataset.episodes - 1;
    if (Number(input.value) > dataset.episodes - 1) input.value = dataset.episodes - 1;
  } else {
    input.removeAttribute("max");
  }
}
function addCheckpointFields() {
  for (const [idx, title] of ["基线 checkpoint", "对比 checkpoint"].entries()) {
    const field = node("fieldset", "check-group");
    field.append(node("legend", "", title));
    for (const [key, label] of [
      ["name", "名称"],
      ["path", "训练机上的权重路径"]
    ]) {
      const wrapper = node("label", "", label);
      const input = node("input");
      input.name = "checkpoint-" + idx + "-" + key;
      input.required = true;
      input.placeholder =
        key === "name" ? (idx ? "step-10000" : "step-300") : "…/checkpoints/" + (idx ? "10000" : "300");
      wrapper.append(input);
      field.append(wrapper);
    }
    $("checkpoint-list").append(field);
  }
}
function openJob(datasetId) {
  if (!state) return;
  const form = $("job-form");
  form.reset();
  for (const key of ["steps", "gpus", "val_episodes", "episodes", "seed", "seconds"])
    form.elements[key].value = state.defaults[key];
  $("job-base").value = state.defaults.base_model || "pi05_base";
  const items = state.datasets.map((d) => {
    const option = node("option", "", d.name + (d.default ? "（默认）" : ""));
    option.value = d.id;
    return option;
  });
  $("job-dataset").replaceChildren(...items);
  $("job-dataset").value = datasetId || state.datasets.find((d) => d.default)?.id || state.datasets[0]?.id || "";
  setValidationLimit();
  $("checkpoint-mode").value = "latest";
  setJobKind();
  const busy = state.jobs.find((j) => j.status === "running");
  $("submit-job").disabled = Boolean(busy);
  showMessage($("job-error"), busy ? "已有任务正在使用 GPU，请在该任务结束后提交。" : "");
  $("job-dialog").showModal();
}
$("job-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const submit = $("submit-job");
  if (submit.disabled || !form.reportValidity()) return;
  const kind = form.elements.kind.value;
  const data = { kind };
  for (const key of ["episodes", "seed", "seconds"]) data[key] = Number(form.elements[key].value);
  if (kind === "workflow") {
    data.dataset_id = form.elements.dataset_id.value;
    data.steps = Number(form.elements.steps.value);
    data.val_episodes = Number(form.elements.val_episodes.value);
    data.gpus = form.elements.gpus.value === "all" ? "all" : Number(form.elements.gpus.value);
  } else if ($("checkpoint-mode").value === "pair") {
    data.checkpoints = [0, 1].map((i) => ({
      name: form.elements["checkpoint-" + i + "-name"].value.trim(),
      path: form.elements["checkpoint-" + i + "-path"].value.trim()
    }));
    if (data.checkpoints[0].name === data.checkpoints[1].name) {
      showMessage($("job-error"), "请给两个 checkpoint 填写不同的名称。");
      return;
    }
  }
  submit.disabled = true;
  showMessage($("job-error"), "");
  submit.textContent = "正在启动…";
  try {
    const job = await post("/api/jobs", data);
    $("job-dialog").close();
    location.hash = "experiments";
    await refresh();
    openDetails(job.id);
  } catch (err) {
    showMessage($("job-error"), err.message);
  } finally {
    submit.disabled = false;
    submit.textContent = "启动任务";
  }
});
let detailRequest = 0;
async function loadDetail() {
  const id = detailId;
  if (!id) return;
  const request = ++detailRequest;
  try {
    const data = await api("/api/jobs/" + encodeURIComponent(id));
    if (request !== detailRequest || detailId !== id) return;
    $("detail-meta").textContent = (labels[data.kind] || data.kind) + " · " + formatDate(data.created_at);
    $("detail-summary").replaceChildren(badge(data.status));
    const log = $("detail-log");
    const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 30;
    log.textContent = data.log || "等待任务输出…";
    if (atBottom) log.scrollTop = log.scrollHeight;
    $("detail-report").replaceChildren();
    if (safeLink(data.report_url)) {
      const open = link(data.report_url, "打开评估报告");
      open.append(icon("go"));
      $("detail-report").append(open);
    }
    showMessage($("detail-error"), "");
  } catch (error) {
    if (detailId === id) showMessage($("detail-error"), error.message);
  }
}
function openDetails(id) {
  detailId = id;
  $("detail-meta").textContent = id;
  $("detail-log").textContent = "正在读取…";
  $("detail-summary").replaceChildren();
  $("detail-report").replaceChildren();
  showMessage($("detail-error"), "");
  $("detail-dialog").showModal();
  loadDetail();
}
function setDataSource() {
  const folder = $("data-form").elements.source.value === "folder";
  setFieldsEnabled($("folder-field"), folder);
  setFieldsEnabled($("path-field"), !folder);
  $("dataset-folder").required = folder;
}
function openImport() {
  $("data-form").reset();
  $("upload-status").hidden = true;
  $("upload-progress").value = 0;
  showMessage($("data-error"), "");
  setDataSource();
  $("data-dialog").showModal();
}
async function uploadFolder(task) {
  const files = Array.from($("dataset-folder").files);
  if (!files.length) throw new Error("请选择完整的数据集文件夹。");
  const first = files[0].webkitRelativePath || "";
  const root = first.split("/")[0];
  if (!root || !first.includes("/"))
    throw new Error("浏览器未提供相对文件路径，请改用支持文件夹选择的浏览器或登记训练机目录。");
  const prefix = root + "/";
  const started = await post("/api/uploads", { name: root }, task.controller.signal);
  task.id = started.id;
  const endpoint = "/api/uploads/" + encodeURIComponent(task.id);
  const total = files.reduce((n, file) => n + file.size, 0);
  let bytes = 0;
  $("upload-status").hidden = false;
  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    if (!file.webkitRelativePath.startsWith(prefix)) throw new Error("所选文件来自不同根目录。");
    const path = file.webkitRelativePath.slice(prefix.length);
    $("upload-text").textContent = "正在上传 " + (i + 1) + " / " + files.length + " · " + path;
    await api(endpoint + "/file?path=" + encodeURIComponent(path), {
      method: "PUT",
      body: file,
      signal: task.controller.signal,
      headers: { "Content-Type": "application/octet-stream" }
    });
    bytes += file.size;
    $("upload-progress").value = total ? (bytes * 100) / total : ((i + 1) * 100) / files.length;
  }
  $("upload-text").textContent = "上传完成，正在校验数据集…";
  return post(endpoint + "/finish", {}, task.controller.signal);
}
function cancelData() {
  if (dataImport) dataImport.controller.abort();
  $("data-dialog").close();
}
$("data-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (dataImport || !event.currentTarget.reportValidity()) return;
  const task = { controller: new AbortController(), id: null };
  dataImport = task;
  const folder = event.currentTarget.elements.source.value === "folder";
  $("submit-data").disabled = true;
  $("submit-data").textContent = "正在导入…";
  showMessage($("data-error"), "");
  try {
    if (folder) await uploadFolder(task);
    else await post("/api/datasets", { path: $("dataset-path").value.trim() }, task.controller.signal);
    task.id = null;
    if ($("data-dialog").open) $("data-dialog").close();
    await refresh();
    toast("数据集已登记");
  } catch (err) {
    if (task.id) {
      try {
        await api("/api/uploads/" + encodeURIComponent(task.id), { method: "DELETE" });
      } catch {
        /* The server may already have removed the upload. */
      }
    }
    if (err.name !== "AbortError") showMessage($("data-error"), err.message);
  } finally {
    dataImport = null;
    $("submit-data").disabled = false;
    $("submit-data").textContent = "导入数据集";
    $("upload-status").hidden = true;
  }
});
$("data-dialog").addEventListener("cancel", (e) => {
  e.preventDefault();
  cancelData();
});
document.querySelectorAll(".close-dialog").forEach((button) =>
  button.addEventListener("click", () => {
    const dialog = button.closest("dialog");
    if (dialog === $("data-dialog")) cancelData();
    else dialog.close();
  })
);
$("detail-dialog").addEventListener("close", () => {
  detailId = null;
  ++detailRequest;
});
$("job-form")
  .querySelectorAll("[name=kind]")
  .forEach((input) => input.addEventListener("change", setJobKind));
$("checkpoint-mode").addEventListener("change", setJobKind);
$("job-dataset").addEventListener("change", setValidationLimit);
$("data-form")
  .querySelectorAll("[name=source]")
  .forEach((input) => input.addEventListener("change", setDataSource));
$("primary-action").addEventListener("click", () => (view === "datasets" ? openImport() : openJob()));
$("refresh").addEventListener("click", refresh);
$("query").addEventListener("input", renderList);
document.querySelectorAll("[data-filter]").forEach((button) =>
  button.addEventListener("click", () => {
    filter = button.dataset.filter;
    renderList();
  })
);
$("menu-toggle").addEventListener("click", () => {
  const opened = document.body.classList.toggle("menu-open");
  $("menu-toggle").setAttribute("aria-expanded", String(opened));
  $("mobile-shade").hidden = !opened;
});
$("mobile-shade").addEventListener("click", closeMenu);
document.querySelectorAll("nav a").forEach((a) => a.addEventListener("click", closeMenu));
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeMenu();
});
window.addEventListener("hashchange", switchView);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) {
    refresh();
    loadDetail();
  }
});
setInterval(() => {
  if (!document.hidden) refresh();
}, 12000);
setInterval(() => {
  if (!document.hidden && detailId) loadDetail();
}, 2500);
addCheckpointFields();
switchView();
refresh();
