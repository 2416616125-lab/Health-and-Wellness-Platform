const login = document.querySelector("#login-form");
if (login) {
  const feedback = document.querySelector("#login-feedback");
  const submit = login.querySelector('button[type="submit"]');
  async function loadDemoAccounts() {
    try {
      const response = await fetch("/auth/demo-accounts");
      if (!response.ok) return;
      const accounts = await response.json();
      const buttons = document.querySelector("#demo-account-buttons");
      buttons.replaceChildren(...accounts.map(account => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "button";
        button.textContent = account.label;
        button.addEventListener("click", () => {
          login.elements.namedItem("username").value = account.username;
          login.elements.namedItem("password").value = account.password;
          feedback.textContent = `${account.label}测试账号已填入。`;
          submit.focus();
        });
        return button;
      }));
      document.querySelector("#demo-accounts").hidden = accounts.length === 0;
    } catch {
      // Manual sign-in remains available.
    }
  }
  loadDemoAccounts();
  login.addEventListener("submit", async (event) => {
    event.preventDefault();
    submit.disabled = true;
    feedback.textContent = "正在登录…";
    try {
      const response = await fetch(login.action, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(Object.fromEntries(new FormData(login))),
      });
      const result = await response.json();
      if (!response.ok) {
        feedback.textContent = typeof result.detail === "string" ? result.detail : "暂时无法登录。";
        return;
      }
      window.location.replace(result.redirect);
    } catch {
      feedback.textContent = "暂时无法登录，请稍后重试。";
    } finally {
      submit.disabled = false;
    }
  });
}

const refresh = document.querySelector("#refresh-status");
if (refresh) {
  const list = document.querySelector("#dependency-status");
  const feedback = document.querySelector("#operations-feedback");
  const serviceNames = {
    neo4j: "Neo4j 知识图谱",
    milvus_lite: "Milvus Lite",
    deepseek: "DeepSeek",
    cache: "问答缓存",
    redis: "Redis 短期记忆",
    bm25: "BM25 词法检索",
    reranker: "文献重排",
  };
  const statusNames = {
    ready: "就绪",
    degraded: "部分功能不可用",
    unavailable: "不可用",
    not_configured: "未配置",
    not_checked: "尚待检查",
  };
  async function readStatus() {
    refresh.disabled = true;
    feedback.textContent = "正在读取服务状态…";
    try {
      const response = await fetch("/health/dependencies");
      if (response.status === 401) {
        window.location.replace("/login");
        return;
      }
      if (!response.ok) throw new Error("Status unavailable");
      const result = await response.json();
      const updated = new Intl.DateTimeFormat("zh-CN", {timeStyle: "short"}).format(new Date());
      feedback.textContent = `整体状态：${statusNames[result.status] || "状态未知"}（${updated} 更新）`;
      list.replaceChildren(...Object.entries(result.dependencies).map(([service, value]) => {
        const item = document.createElement("li");
        const name = document.createElement("span");
        name.textContent = serviceNames[service] || service;
        const status = document.createElement("span");
        status.className = "status-pill";
        status.dataset.state = value;
        status.textContent = statusNames[value] || "状态未知";
        item.append(name, status);
        return item;
      }));
      list.hidden = false;
    } catch {
      feedback.textContent = list.hidden ? "暂时无法读取服务状态。请刷新状态。" : "无法刷新，当前显示上次的状态。";
    } finally {
      refresh.disabled = false;
    }
  }
  refresh.addEventListener("click", readStatus);
  readStatus();
}

const operationsNav = document.querySelector(".operations-nav");
if (operationsNav) {
  const links = [...operationsNav.querySelectorAll("a")];
  const modules = new Map(links.map(link => [
    link.hash, document.getElementById((link.dataset.module || link.hash).slice(1)),
  ]));
  const panels = new Set(modules.values());
  const placeholder = document.querySelector("#module-placeholder");
  const workbenchTitle = document.querySelector("#workspace-title");

  function showModule(moveFocus) {
    const activeHash = modules.has(location.hash) ? location.hash : operationsNav.dataset.defaultModule;
    const panel = modules.get(activeHash);
    for (const section of panels) section.hidden = section !== panel;
    if (placeholder) placeholder.hidden = Boolean(panel);
    for (const link of links) {
      if (link.hash === activeHash) {
        link.setAttribute("aria-current", "location");
        const group = link.closest("details");
        if (group) group.open = true;
      } else link.removeAttribute("aria-current");
    }
    if (moveFocus) {
      const heading = panel?.querySelector("h1, h2") ?? workbenchTitle;
      heading.tabIndex = -1;
      heading.focus({preventScroll: true});
      if (panel && matchMedia("(max-width: 760px)").matches) panel.scrollIntoView();
      else window.scrollTo(0, 0);
    }
  }

  document.querySelector('.skip-link[href="#workspace-title"]').addEventListener("click", event => {
    event.preventDefault();
    workbenchTitle.focus();
  });
  window.addEventListener("hashchange", () => showModule(true));
  showModule(false);
}
