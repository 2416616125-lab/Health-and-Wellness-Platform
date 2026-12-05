import {answerCard, button, element, pendingAnswer, statusLabels} from "./consult-components.js?v=11";

const form = document.querySelector("#composer");
const input = document.querySelector("#question");
const count = document.querySelector("#count");
const submit = document.querySelector("#submit");
const starter = document.querySelector("#starter");
const examples = document.querySelector("#examples");
const conversation = document.querySelector("#conversation");
const chatScroll = document.querySelector("#chat-scroll");
const jumpLatest = document.querySelector("#jump-latest");
const sessionPanel = document.querySelector("#session-panel");
const compactLayout = window.matchMedia("(max-width: 760px)");
const notification = document.querySelector("#notification");
const sessionList = document.querySelector("#session-list");
const sessionListStatus = document.querySelector("#session-list-status");
const sessionCount = document.querySelector("#session-count");
const currentSessionTitle = document.querySelector("#current-session-title");
const titleDialog = document.querySelector("#session-title-dialog");
const titleForm = document.querySelector("#session-title-form");
const titleInput = document.querySelector("#session-title-input");
const titleError = document.querySelector("#session-title-error");
const titleCancel = document.querySelector("#session-title-cancel");
const titleSave = document.querySelector("#session-title-save");
const feedbackDialog = document.querySelector("#feedback-dialog");
const feedbackForm = document.querySelector("#feedback-form");
const feedbackComment = document.querySelector("#feedback-comment");
const feedbackError = document.querySelector("#feedback-error");
const cancelFeedback = document.querySelector("#feedback-cancel");
const submitFeedback = feedbackForm.querySelector('[type="submit"]');
const sessionsUrl = "/api/v1/consult/sessions";
const sessionDate = new Intl.DateTimeFormat("zh-CN", {dateStyle: "short", timeStyle: "short"});

const exampleQuestions = {
  health: [
    "怎样养成规律的睡眠习惯？",
    "高血压有哪些症状？",
    "高血压患者的睡眠质量是怎样评估的？",
    "最近总感觉身体不舒服，应该注意什么？",
  ],
  products: [
    "高原安牌维生素C颗粒有哪些成分？",
    "食健备G202551000164有哪些成分？",
  ],
};

const consultationStages = {
  accepted: "正在接收问题…",
  routing: "正在判断检索路线…",
  thinking: "正在理解问题…",
  generating: "模型正在处理…",
  retrieving: "正在查询资料…",
  retrieving_graph: "正在查询知识图谱…",
  retrieving_literature: "正在检索文献…",
  retrieving_faq: "正在检索常见问答…",
  retrieving_multi: "正在执行多路检索…",
  reviewing: "正在核查依据…",
  retrying: "正在重试模型请求…",
};

let sessions = [];
let sessionId = null;
let latestTurn = null;
let activeRequest = null;
let historyLoading = false;
let viewVersion = 0;
let listVersion = 0;
let renamingSessionId = null;
let noticeTimer;
let composing = false;
const drafts = new Map();

class SessionRequestError extends Error {}

function updateCount() {
  count.textContent = `${input.value.length} / 300`;
  count.toggleAttribute("data-near-limit", input.value.length >= 270);
  const followLatest = isNearLatest();
  input.style.height = "auto";
  input.style.height = `${input.scrollHeight}px`;
  if (followLatest) scrollToLatest();
  syncSubmit();
}

function showNotice(message, duration = 3200) {
  clearTimeout(noticeTimer);
  notification.textContent = message;
  if (message && duration) noticeTimer = setTimeout(() => { notification.textContent = ""; }, duration);
}

function isNearLatest() {
  return chatScroll.scrollHeight - chatScroll.scrollTop - chatScroll.clientHeight <= 32;
}

function scrollToLatest() {
  chatScroll.scrollTop = chatScroll.scrollHeight;
  jumpLatest.hidden = true;
}

function syncJumpButton() {
  jumpLatest.hidden = !conversation.childElementCount || isNearLatest();
}

chatScroll.addEventListener("scroll", syncJumpButton, {passive: true});
new ResizeObserver(syncJumpButton).observe(chatScroll);
jumpLatest.addEventListener("click", () => {
  scrollToLatest();
  chatScroll.focus({preventScroll: true});
});

function syncSessionPanel() {
  sessionPanel.open = !compactLayout.matches;
}
compactLayout.addEventListener("change", syncSessionPanel);
syncSessionPanel();

function closeSessionMenu() {
  sessionList.querySelector(".session-menu:popover-open")?.hidePopover();
}

function positionSessionMenu(menu, trigger) {
  const anchor = trigger.getBoundingClientRect();
  const panel = sessionPanel.getBoundingClientRect();
  if (anchor.bottom <= panel.top || anchor.top >= panel.bottom) {
    menu.hidePopover();
    return;
  }
  const {width, height} = menu.getBoundingClientRect();
  const {clientWidth, clientHeight} = document.documentElement;
  const margin = 8;
  const below = anchor.bottom + 4;
  const top = below + height <= clientHeight - margin ? below : anchor.top - height - 4;
  menu.style.left = `${Math.max(margin, Math.min(anchor.right - width, clientWidth - width - margin))}px`;
  menu.style.top = `${Math.max(margin, top)}px`;
}

sessionPanel.addEventListener("scroll", () => {
  const menu = sessionList.querySelector(".session-menu:popover-open");
  if (menu) positionSessionMenu(menu, document.getElementById(menu.getAttribute("aria-labelledby")));
}, {passive: true});
sessionPanel.addEventListener("toggle", () => {
  if (!sessionPanel.open) closeSessionMenu();
});
window.addEventListener("resize", closeSessionMenu);

function renderReply(result) {
  const savedSession = sessionId;
  return answerCard(result, {
    onFeedback(event) {
      feedbackForm.action = `${sessionsUrl}/${savedSession}/turns/${result.turn_id}/feedback`;
      document.querySelector("#feedback-question").textContent = result.question;
      feedbackForm.reset();
      feedbackError.hidden = true;
      // The dialog restores focus here even if the browser did not focus the button on click.
      event.currentTarget.focus({preventScroll: true});
      feedbackDialog.showModal();
    },
    onSelect(label, selection, control) {
      if (selection.turn_id !== latestTurn || activeRequest || historyLoading) return;
      for (const choice of control.closest("fieldset").querySelectorAll(".confirmation-option")) {
        choice.setAttribute("aria-pressed", String(choice === control));
      }
      sendConsultation(label, selection);
    },
    onOther() {
      showNotice("请在输入框说明您想查询的对象。");
      input.focus({preventScroll: true});
    },
    onNotice: showNotice,
  });
}

cancelFeedback.addEventListener("click", () => feedbackDialog.close());
feedbackDialog.addEventListener("cancel", event => {
  if (submitFeedback.disabled) event.preventDefault();
});
feedbackForm.addEventListener("submit", async event => {
  event.preventDefault();
  if (submitFeedback.disabled) return;
  submitFeedback.disabled = cancelFeedback.disabled = feedbackComment.readOnly = true;
  feedbackError.hidden = true;
  try {
    await sessionFetch(feedbackForm.action, {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({comment: feedbackComment.value.trim()}),
    });
    feedbackDialog.close();
    showNotice("已提交反馈。");
  } catch (error) {
    feedbackError.textContent = error instanceof SessionRequestError ? error.message : "提交失败，请重试。";
    feedbackError.hidden = false;
  } finally {
    submitFeedback.disabled = cancelFeedback.disabled = feedbackComment.readOnly = false;
  }
});

function showExamples() {
  const rendered = new Set();
  const groups = [];
  for (const [label, questions] of [["亚健康示例", exampleQuestions.health], ["保健品示例", exampleQuestions.products]]) {
    const list = element("div", "example-list");
    for (const question of questions) {
      if (rendered.has(question)) continue;
      rendered.add(question);
      const control = button("", "button");
      const arrow = element("span", "", "↗");
      arrow.setAttribute("aria-hidden", "true");
      control.append(element("span", "", question), arrow);
      control.addEventListener("click", () => {
        input.value = question;
        updateCount();
        input.focus({preventScroll: true});
      });
      list.append(control);
    }
    if (list.childElementCount) {
      const group = element("div", "example-group");
      group.append(element("h3", "", label), list);
      groups.push(group);
    }
  }
  examples.replaceChildren(...groups);
}

function syncSubmit() {
  submit.disabled = historyLoading || activeRequest !== null || !input.value.trim();
}

function syncControls() {
  syncSubmit();
  const busy = historyLoading || activeRequest !== null;
  for (const control of conversation.querySelectorAll("[data-choice-turn]")) {
    control.disabled = busy || control.dataset.choiceTurn !== String(latestTurn);
  }
}

async function sessionFetch(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const problem = await response.json().catch(() => ({}));
    throw new SessionRequestError(typeof problem.detail === "string" ? problem.detail : "暂时无法操作此会话，请重试。");
  }
  return response;
}

function renderSessions() {
  const focused = document.activeElement;
  const focusedId = sessionList.contains(focused)
    ? focused.closest(".session-menu")?.getAttribute("aria-labelledby") || focused.id
    : "";
  const currentTitle = sessions.find(session => session.id === sessionId)?.title;
  currentSessionTitle.hidden = !currentTitle;
  currentSessionTitle.textContent = currentTitle || "";
  currentSessionTitle.title = currentTitle || "";
  sessionCount.hidden = !sessions.length;
  sessionCount.textContent = String(sessions.length);
  sessionListStatus.hidden = sessions.length > 0;
  sessionListStatus.textContent = "还没有保存的咨询。";
  sessionList.replaceChildren(...sessions.map((session) => {
    const row = element("li", "session-row");
    const open = button("", "session-open");
    open.id = `open-${session.id}`;
    const current = session.id === sessionId;
    row.classList.toggle("is-current", current);
    if (current) open.setAttribute("aria-current", "true");
    open.title = session.title;
    const updated = element("time", "", sessionDate.format(new Date(session.updated_at)));
    updated.dateTime = session.updated_at;
    open.append(element("span", "session-open-title", session.title), updated);
    open.addEventListener("click", () => {
      if (session.id !== sessionId || (!activeRequest && !historyLoading)) {
        if (compactLayout.matches) {
          sessionPanel.open = false;
          sessionPanel.querySelector("summary").focus({preventScroll: true});
        }
        openSession(session.id);
      }
    });
    const actions = button("⋯", "session-actions");
    actions.id = `session-actions-${session.id}`;
    actions.setAttribute("aria-label", `会话操作 ${session.title}`);
    const menu = element("div", "session-menu");
    menu.id = `session-menu-${session.id}`;
    menu.setAttribute("popover", "auto");
    menu.setAttribute("role", "group");
    menu.setAttribute("aria-labelledby", actions.id);
    actions.setAttribute("popovertarget", menu.id);
    menu.addEventListener("beforetoggle", event => {
      if (event.newState === "open") {
        requestAnimationFrame(() => {
          if (menu.matches(":popover-open")) positionSessionMenu(menu, actions);
        });
      }
    });
    const rename = button("重命名", "session-rename");
    rename.autofocus = true;
    rename.setAttribute("aria-label", `重命名咨询 ${session.title}`);
    rename.addEventListener("click", () => {
      menu.hidePopover();
      renamingSessionId = session.id;
      titleInput.value = session.custom_title ?? "";
      titleInput.placeholder = session.custom_title ? "" : session.title;
      titleError.hidden = true;
      titleDialog.showModal();
    });
    const remove = button("删除", "session-delete");
    remove.setAttribute("aria-label", `删除咨询 ${session.title}`);
    remove.addEventListener("click", () => {
      menu.hidePopover();
      deleteSession(session);
    });
    menu.append(rename, remove);
    row.append(open, actions, menu);
    return row;
  }));
  if (focusedId) document.getElementById(focusedId)?.focus({preventScroll: true});
}

titleCancel.addEventListener("click", () => titleDialog.close());
titleDialog.addEventListener("cancel", event => {
  if (titleSave.disabled) event.preventDefault();
});
titleDialog.addEventListener("close", () => {
  document.getElementById(`session-actions-${renamingSessionId}`)?.focus({preventScroll: true});
  renamingSessionId = null;
});
titleForm.addEventListener("submit", async event => {
  event.preventDefault();
  if (!renamingSessionId || titleSave.disabled) return;
  titleSave.disabled = true;
  titleCancel.disabled = true;
  titleInput.readOnly = true;
  titleError.hidden = true;
  try {
    const response = await sessionFetch(`${sessionsUrl}/${renamingSessionId}`, {
      method: "PATCH",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({custom_title: titleInput.value.trim()}),
    });
    const renamed = await response.json();
    ++listVersion;
    sessions = sessions.map(session => session.id === renamed.id ? renamed : session);
    renderSessions();
    titleDialog.close();
    showNotice("已保存会话名称。");
  } catch (error) {
    titleError.textContent = error instanceof SessionRequestError ? error.message : "暂时无法保存会话名称。";
    titleError.hidden = false;
  } finally {
    titleSave.disabled = false;
    titleCancel.disabled = false;
    titleInput.readOnly = false;
  }
});

async function refreshSessions() {
  const version = ++listVersion;
  try {
    const updated = await (await sessionFetch(sessionsUrl, {cache: "no-store"})).json();
    if (version === listVersion) {
      sessions = updated;
      renderSessions();
    }
  } catch {
    if (version === listVersion) {
      sessionListStatus.hidden = false;
      sessionListStatus.textContent = "暂时无法加载会话列表。";
    }
  }
}

function resetView(id) {
  if (input.value) drafts.set(sessionId, input.value);
  else drafts.delete(sessionId);
  activeRequest?.abort();
  activeRequest = null;
  sessionId = id;
  latestTurn = null;
  historyLoading = id !== null;
  try {
    if (id) sessionStorage.setItem("consultation-view", id);
    else sessionStorage.removeItem("consultation-view");
  } catch {
    // An unavailable browser preference does not affect saved sessions.
  }
  conversation.replaceChildren();
  chatScroll.scrollTop = 0;
  jumpLatest.hidden = true;
  starter.hidden = historyLoading;
  showNotice(historyLoading ? "正在打开会话…" : "", 0);
  input.value = drafts.get(id) ?? "";
  updateCount();
  syncControls();
  renderSessions();
  return ++viewVersion;
}

async function openSession(id) {
  const version = resetView(id);
  try {
    const turns = await (await sessionFetch(`${sessionsUrl}/${id}`, {cache: "no-store"})).json();
    if (version !== viewVersion) return;
    latestTurn = turns.findLast(turn => turn.status !== "service_unavailable")?.turn_id ?? null;
    const history = document.createDocumentFragment();
    for (const turn of turns) history.append(element("p", "question-card", turn.question), renderReply(turn));
    conversation.append(history);
    starter.hidden = turns.length > 0;
    if (turns.length) scrollToLatest();
    showNotice("");
  } catch (error) {
    if (version === viewVersion) {
      resetView(null);
      showNotice(error instanceof SessionRequestError ? error.message : "暂时无法打开此会话。");
      refreshSessions();
    }
  } finally {
    if (version === viewVersion) {
      historyLoading = false;
      syncControls();
    }
  }
}

async function deleteSession(session) {
  if (!window.confirm(`删除「${session.title}」及其中的咨询记录？`)) return;
  try {
    await sessionFetch(`${sessionsUrl}/${session.id}`, {method: "DELETE"});
    if (session.id === sessionId) resetView(null);
    drafts.delete(session.id);
    sessions = sessions.filter(item => item.id !== session.id);
    renderSessions();
    showNotice("已删除会话。");
    refreshSessions();
  } catch (error) {
    showNotice(error instanceof SessionRequestError ? error.message : "暂时无法删除此会话。");
  }
}

async function readConsultationStream(response, onEvent) {
  if (!response.ok || !response.body || !response.headers.get("content-type")?.includes("application/x-ndjson")) {
    throw new Error("Invalid consultation stream");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      // 一次网络读取可能只收到半行 JSON，也可能收到多行。等换行到齐再解析。
      buffer += decoder.decode(value, {stream: true});
      let newline;
      while ((newline = buffer.indexOf("\n")) !== -1) {
        const line = buffer.slice(0, newline);
        buffer = buffer.slice(newline + 1);
        if (line) onEvent(JSON.parse(line));
      }
    }
    if (buffer.trim()) throw new Error("Incomplete consultation event");
  } finally {
    reader.releaseLock();
  }
}

async function sendConsultation(question, selection = null) {
  if (!question || activeRequest || historyLoading) return;

  const focused = document.activeElement;
  const request = new AbortController();
  activeRequest = request;
  syncControls();
  starter.hidden = true;
  showNotice("");
  if (!selection) input.value = "";
  if (focused?.matches(":focus-visible") && (focused === submit || focused.matches("[data-choice-turn]"))) {
    input.focus({preventScroll: true});
  }
  updateCount();
  const {card: pending, stage, preview} = pendingAnswer(consultationStages.accepted);
  conversation.append(element("p", "question-card", question), pending);
  scrollToLatest();

  let previewFrame = 0;
  try {
    // 新咨询在首次发送时建立服务端会话，后续问题继续使用这个 ID。
    if (sessionId === null) {
      const created = await (await sessionFetch(sessionsUrl, {method: "POST", signal: request.signal})).json();
      if (activeRequest !== request) return;
      sessionId = created.id;
      drafts.delete(null);
      sessions.unshift(created);
      renderSessions();
      try {
        sessionStorage.setItem("consultation-view", sessionId);
      } catch {
        // The session remains available in the visitor's history.
      }
    }
    const response = await sessionFetch(`${sessionsUrl}/${sessionId}/stream`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(selection ?? {question}),
      signal: request.signal,
    });
    let answer = "";
    let finished = false;
    // 每帧最多刷新一次正文，合并同一帧收到的多个片段。
    function paintPreview() {
      previewFrame = 0;
      if (activeRequest !== request) return;
      const followLatest = isNearLatest();
      if (preview.hidden) stage.textContent = "正在整理答复…";
      preview.hidden = false;
      preview.textContent = answer;
      if (followLatest) scrollToLatest();
      else syncJumpButton();
    }
    await readConsultationStream(response, (update) => {
      // 切换会话后忽略旧请求的事件，避免把答复写进当前窗口。
      if (activeRequest !== request) return;
      if (update.event === "stage" && consultationStages[update.stage]) {
        stage.textContent = consultationStages[update.stage];
      } else if (update.event === "delta" && typeof update.text === "string") {
        answer += update.text;
        if (!previewFrame) previewFrame = requestAnimationFrame(paintPreview);
      } else if (update.event === "done" && statusLabels[update.status]) {
        // 正文已由 delta 拼齐。done 带回最终状态、引用和已保存的消息编号。
        const followLatest = isNearLatest();
        finished = true;
        if (update.status !== "service_unavailable") latestTurn = update.turn_id ?? latestTurn;
        else if (!selection && !input.value) {
          input.value = question;
          updateCount();
        }
        pending.replaceWith(renderReply({...update, question, answer}));
        if (followLatest) scrollToLatest();
        else syncJumpButton();
        refreshSessions();
      }
    });
    if (!finished && activeRequest === request) throw new Error("Consultation stream ended early");
  } catch (error) {
    if (activeRequest === request && error.name !== "AbortError") {
      request.abort();
      const answer = error instanceof SessionRequestError ? error.message : "暂时无法获取答复，请稍后重试。";
      const followLatest = isNearLatest();
      pending.replaceWith(renderReply({status: "service_unavailable", answer}));
      if (followLatest) scrollToLatest();
      if (!selection && !input.value) input.value = question;
      updateCount();
    }
  } finally {
    if (previewFrame) cancelAnimationFrame(previewFrame);
    if (activeRequest === request) {
      activeRequest = null;
      syncControls();
    }
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  sendConsultation(input.value.trim());
});

document.querySelector("#new-session").addEventListener("click", () => {
  if (compactLayout.matches) sessionPanel.open = false;
  resetView(null);
  input.focus({preventScroll: true});
});

input.addEventListener("input", updateCount);
input.addEventListener("compositionstart", () => { composing = true; });
input.addEventListener("compositionend", () => { composing = false; });
input.addEventListener("keydown", event => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing || composing || event.keyCode === 229) return;
  // Preserve native line breaks on touch keyboards.
  if (window.matchMedia("(pointer: coarse)").matches) return;
  event.preventDefault();
  if (!submit.disabled) form.requestSubmit();
});
updateCount();
showExamples();

async function loadBusinessSettings() {
  try {
    const response = await fetch("/api/v1/consult/settings");
    if (!response.ok) return;
    const settings = await response.json();
    exampleQuestions.health = settings.health_examples;
    exampleQuestions.products = settings.product_examples;
    const notice = document.querySelector("#business-notice");
    notice.textContent = settings.notice;
    notice.hidden = !settings.notice;
    showExamples();
  } catch {
    // A settings outage leaves the bundled consultation examples available.
  }
}

loadBusinessSettings();
refreshSessions().then(() => {
  if (viewVersion || activeRequest || input.value || composing || !sessions.length) return;
  let preferred;
  try {
    preferred = sessionStorage.getItem("consultation-view");
  } catch {
    // The latest saved session can still be opened.
  }
  openSession(sessions.find(session => session.id === preferred)?.id ?? sessions[0].id);
});
