import {setupFaqDraft} from "./faq-draft.js?v=2";
import {control, find, localTime, node, requestFrom, selectDocuments} from "./workbench-api.js?v=1";

const request = requestFrom("/api/v1/maintenance");
const fileSelect = find("maintenance-file");
const faqPage = find("faq-page");
const maintFeedback = find("maintenance-feedback");
const faqFeedback = find("faq-feedback");
const jobResults = find("job-results");
const jobList = find("jobs-list");
const refreshJobs = find("refresh-jobs");
const recentJobFeedback = find("recent-jobs-feedback");
const recentJobTable = find("recent-jobs-table");
const recentJobList = find("recent-jobs-list");

const jobNames = {index: "文献索引", rebuild_bm25: "重建 BM25", evaluate: "检索回归", generate_faq: "生成 FAQ"};
const jobStates = {running: "运行中", succeeded: "成功", failed: "失败", interrupted: "已中断"};
const jobStateStyles = {running: "degraded", succeeded: "ready", failed: "unavailable", interrupted: "degraded"};
const jobDateTime = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai", year: "numeric", month: "2-digit", day: "2-digit",
  hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
const faqStates = {pending: "待审核", published: "已发布", disabled: "已停用", stale: "旧版本"};
const stageNames = {dense: "向量", bm25: "BM25", fusion: "加权融合", rerank: "最终重排"};
let jobTimer;
let jobRequest = null;
let jobRows = null;

const draft = setupFaqDraft({request, fileSelect, onSaved: refreshFAQ});
const analysisRefresh = find("refresh-analysis");
const usage = find("toggle-usage");
const analysisFeedback = find("analysis-feedback");
const fileLabels = ["faq-document", "index-document"].map(id => {
  const label = find(id);
  return {label, link: label.querySelector("a")};
});
let documents = [];
let analysisVersion = 0;

function renderDocument() {
  const record = documents.find(item => item.filename === fileSelect.value);
  for (const {label, link} of fileLabels) {
    if (record) label.textContent = `当前资料：${record.filename}`;
    else label.replaceChildren("请在", link, "中选择资料文件。");
  }
  find("analysis-detail").hidden = !record;
  if (!record) return;
  const job = record.index_job;
  const faq = record.faq_counts;
  const stats = [
    ["显示名称", record.title],
    ["文件名", record.filename],
    ["分类", record.category],
    ["资料来源", record.source || "未填写"],
    ["咨询使用", record.enabled ? "启用" : "停用"],
    ["BM25 片段", record.bm25_passages ?? "词法索引状态不可用"],
    ["FAQ", `待审核 ${faq.pending ?? 0} · 已发布 ${faq.published ?? 0} · 已停用 ${faq.disabled ?? 0} · 旧版本 ${faq.stale ?? 0}`],
    ["最近入库任务", job ? `#${job.id} · ${jobStates[job.state]}${job.finished_at ? ` · ${localTime(job.finished_at)}` : ""}` : "暂无任务记录"],
  ];
  find("document-stats").replaceChildren(...stats.map(([title, value]) => {
    const item = node("div");
    item.append(node("dt", title), node("dd", String(value)));
    return item;
  }));
  usage.textContent = record.enabled ? "停用此资料" : "启用此资料";
}

async function loadDocuments() {
  const version = ++analysisVersion;
  const summary = find("analysis-summary");
  analysisRefresh.disabled = true;
  try {
    const records = await request("/documents/analysis");
    if (version !== analysisVersion) return;
    const previous = fileSelect.value;
    documents = records;
    selectDocuments(fileSelect, documents);
    if (previous !== fileSelect.value) fileSelect.dispatchEvent(new Event("change"));
    else renderDocument();
    summary.textContent = documents.length
      ? `共 ${documents.length} 份资料，${documents.filter(record => record.enabled).length} 份已启用。`
      : "资料目录为空。系统管理人员上传 PDF 后会在这里显示。";
  } catch (error) {
    if (version === analysisVersion) summary.textContent = error.message;
  } finally {
    if (version === analysisVersion) analysisRefresh.disabled = false;
  }
}

fileSelect.addEventListener("change", () => {
  analysisFeedback.textContent = "";
  renderDocument();
});
analysisRefresh.addEventListener("click", loadDocuments);
usage.addEventListener("click", async () => {
  const record = documents.find(item => item.filename === fileSelect.value);
  if (!record) return;
  usage.disabled = true;
  analysisFeedback.textContent = "正在更新咨询使用状态…";
  try {
    await request(`/documents/${encodeURIComponent(record.filename)}/usage`, {
      method: "PATCH", body: {enabled: !record.enabled, revision: record.revision},
    });
    await loadDocuments();
    if (fileSelect.value === record.filename) analysisFeedback.textContent = "已更新咨询使用状态。";
    document.dispatchEvent(new Event("document:updated"));
  } catch (error) {
    if (fileSelect.value === record.filename) analysisFeedback.textContent = error.message;
  } finally {
    usage.disabled = false;
  }
});

async function startJob(kind, feedback, trigger) {
  if (trigger.disabled) return;
  trigger.disabled = true;
  feedback.textContent = "正在提交任务…";
  try {
    const body = {kind};
    if (kind === "index" || kind === "generate_faq") body.filename = draft.needFile();
    if (kind === "generate_faq") {
      if (!faqPage.reportValidity()) throw new Error("请输入有效的 PDF 页码。");
      body.page = Number(faqPage.value);
    }
    const accepted = await request("/jobs", {method: "POST", body});
    feedback.textContent = `任务 #${accepted.id} 已提交，可在运行概览查看结果。`;
    if (jobRequest) await jobRequest;
    await loadJobs();
  } catch (error) {
    feedback.textContent = error.message;
  } finally {
    trigger.disabled = false;
  }
}

function regressionDetails(result) {
  const list = node("ul");
  for (const [key, count] of Object.entries(result.hits)) {
    list.append(node("li", `${stageNames[key]}：${count}/${result.count} 命中`));
  }
  for (const row of result.samples) {
    const sample = node("details");
    const stages = node("ul");
    for (const [stage, details] of Object.entries(row.stages)) {
      const sources = details.top.map(item => `${item.source} 第 ${item.page} 页`).join("、");
      stages.append(node("li", `${stageNames[stage]} · ${details.rank ? `第 ${details.rank} 位` : "未命中"} · ${sources || "无返回"}`));
    }
    sample.append(node("summary", row.name + (row.degraded.length ? " · 检索降级" : "")), stages);
    const entry = node("li"); entry.append(sample); list.append(entry);
  }
  return list;
}

function jobTimestamp(value) {
  const date = new Date(value);
  if (!value || Number.isNaN(date.getTime())) return node("span", "时间未知");
  const parts = Object.fromEntries(jobDateTime.formatToParts(date).map(({type, value}) => [type, value]));
  const time = node("time");
  time.dateTime = value;
  time.append(node("span", `${parts.year}-${parts.month}-${parts.day}`), " ",
    node("span", `${parts.hour}:${parts.minute}`));
  return time;
}

function renderRecentJobs(rows) {
  recentJobTable.hidden = rows.length === 0;
  recentJobList.replaceChildren(...rows.slice(0, 5).map(row => {
    const record = node("tr");
    const status = node("span", jobStates[row.state] ?? "状态未知");
    status.className = "status-pill";
    status.dataset.state = jobStateStyles[row.state] ?? "not_checked";
    const result = node("td");
    result.append(status);
    const updated = node("td");
    updated.append(jobTimestamp(row.finished_at || row.started_at));
    record.append(node("td", jobNames[row.kind] ?? row.kind), result, updated);
    return record;
  }));
}

function loadJobs() {
  clearTimeout(jobTimer);
  if (jobRequest) return jobRequest;
  refreshJobs.disabled = true;
  jobRequest = request("/jobs").then(rows => {
    if (JSON.stringify(rows) !== JSON.stringify(jobRows)) {
      const opened = new Set([...jobList.querySelectorAll("[data-job-id][open]")].map(detail => detail.dataset.jobId));
      const previouslySucceeded = new Set(jobRows?.filter(row => row.state === "succeeded").map(row => row.id));
      const newDrafts = jobRows && rows.some(row => row.kind === "generate_faq" && row.state === "succeeded" && !previouslySucceeded.has(row.id));
      const indexChanged = jobRows && rows.some(row => ["index", "rebuild_bm25"].includes(row.kind)
        && !jobRows.some(previous => previous.id === row.id && previous.state === row.state));
      jobRows = rows;
      renderRecentJobs(rows);
      jobResults.hidden = rows.length === 0;
      jobList.replaceChildren(...rows.map(row => {
        const details = node("details");
        details.dataset.jobId = row.id;
        details.open = opened.has(details.dataset.jobId);
        details.append(node("summary", `#${row.id} · ${jobNames[row.kind]} · ${jobStates[row.state]}`));
        const meta = node("p");
        meta.append(`${row.target || "当前索引"} · 提交于 `, jobTimestamp(row.started_at), ` · 提交人 ${row.actor}`);
        details.append(meta);
        if (row.result?.message) details.append(node("p", row.result.message));
        if (row.result?.hits) details.append(regressionDetails(row.result));
        if (row.result?.indexed !== undefined) details.append(node("p", `本次新增 ${row.result.indexed} 条向量片段。`));
        if (row.result?.lexical !== undefined) details.append(node("p", `BM25 索引共 ${row.result.lexical} 个片段。`));
        if (row.result?.drafts !== undefined) details.append(node("p", `新增 ${row.result.drafts} 条待审核 FAQ。`));
        return details;
      }));
      if (newDrafts) refreshFAQ();
      else if (indexChanged) loadDocuments();
    }
    recentJobFeedback.textContent = rows.length ? "" : "还没有维护任务。";
  }).catch(error => {
    recentJobFeedback.textContent = recentJobTable.hidden ? error.message : "无法刷新任务，当前显示上次的结果。";
  }).finally(() => {
    jobRequest = null;
    refreshJobs.disabled = false;
    if (!document.hidden && jobRows?.some(row => row.state === "running")) jobTimer = setTimeout(loadJobs, 1500);
  });
  return jobRequest;
}

async function loadFAQ() {
  const rows = await request("/faq");
  find("faq-list-state").textContent = rows.length ? `共 ${rows.length} 条 FAQ` : "还没有 FAQ。可从原文新建待审核草稿。";
  const list = find("faq-list");
  list.replaceChildren(...rows.map(row => {
    const details = node("details");
    const quote = node("blockquote", row.passage.text);
    quote.className = "evidence-text";
    details.append(node("summary", `${faqStates[row.status]} · ${row.question}`), node("p", row.answer),
      node("p", `适用范围：${row.scope}`), node("p", `${row.source} · PDF 第 ${row.passage.page} 页`), quote);
    if (row.status === "pending" || row.status === "published") {
      const actions = node("div");
      actions.className = "workbench-actions";
      actions.append(control("修订", () => draft.edit(row)));
      const action = row.status === "pending" ? "publish" : "disable";
      const save = control(row.status === "pending" ? "核对后发布" : "停用", async () => {
        save.disabled = true;
        try {
          await request(`/faq/${encodeURIComponent(row.id)}`, {method: "PUT", body: {action, revision: row.revision}});
          await loadFAQ();
          loadDocuments();
          faqFeedback.textContent = action === "publish" ? "已发布。" : "已停用。";
        } catch (error) {
          faqFeedback.textContent = error.message;
          save.disabled = false;
        }
      });
      actions.append(save);
      details.append(actions);
    }
    return details;
  }));
}

find("build-index").addEventListener("click", event => startJob("index", maintFeedback, event.currentTarget));
find("rebuild-bm25").addEventListener("click", event => startJob("rebuild_bm25", maintFeedback, event.currentTarget));
find("generate-faq").addEventListener("click", event => startJob("generate_faq", faqFeedback, event.currentTarget));
find("regression-run").addEventListener("click", event => startJob("evaluate", find("regression-feedback"), event.currentTarget));
refreshJobs.addEventListener("click", loadJobs);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) clearTimeout(jobTimer);
  else if (jobRows?.some(row => row.state === "running")) loadJobs();
});
find("refresh-faq").addEventListener("click", refreshFAQ);

function refreshFAQ() {
  loadFAQ().catch(error => { find("faq-list-state").textContent = error.message; });
  loadDocuments();
}

refreshFAQ();
loadJobs();
