const state = {
  bootstrap: null,
  impressions: [],
  scenario: null,
  simulatedHistory: [],
  selectedModels: [],
  charts: {},
  activeCategory: "",
  toastTimer: null,
};

const $ = (id) => document.getElementById(id);
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
}[char]));
const format = (value, digits = 3) =>
  value === null || value === undefined || !Number.isFinite(Number(value))
    ? "—"
    : Number(value).toFixed(digits);
const modelLabel = (model) =>
  state.bootstrap?.models.find((entry) => entry.id === model)?.name || model;

async function api(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  let body;
  try {
    body = await response.json();
  } catch {
    body = {};
  }
  if (!response.ok) throw new Error(body.detail || `Yêu cầu thất bại (${response.status}).`);
  return body;
}

function showError(message) {
  $("global-error").textContent = message || "Đã xảy ra lỗi, vui lòng thử lại.";
  $("global-error").hidden = false;
  window.clearTimeout(showError.timer);
  showError.timer = window.setTimeout(() => {
    $("global-error").hidden = true;
  }, 7000);
}

function toast(message) {
  const box = $("toast");
  box.textContent = message;
  box.hidden = false;
  window.clearTimeout(state.toastTimer);
  state.toastTimer = window.setTimeout(() => {
    box.hidden = true;
  }, 2500);
}

function goTo(page) {
  document.querySelectorAll(".nav-link").forEach((button) => {
    button.classList.toggle("active", button.dataset.page === page);
  });
  document.querySelectorAll(".page").forEach((section) => {
    section.classList.toggle("active", section.id === `page-${page}`);
  });
  const titles = {
    browse: "Lướt tin",
    recommend: "Gợi ý & phân tích",
    models: "Về mô hình",
  };
  $("page-title").textContent = titles[page];
  if (page === "recommend" && state.scenario) refreshRecommendations();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function scenarioLabel(item) {
  const time = new Date(item.timestamp * 1000).toLocaleString("vi-VN", {
    timeZone: "UTC",
    dateStyle: "short",
    timeStyle: "short",
  });
  return `${item.user_id} · ${time} UTC · ${item.candidate_count} tin`;
}

async function loadScenario(impressionId) {
  const data = await api(`/api/impression/${encodeURIComponent(impressionId)}`);
  state.scenario = data;
  state.simulatedHistory = [];
  $("scenario-meta").textContent =
    `Impression ${data.id} · ${data.candidate_count} tin ứng viên · History ${data.history_count}`;
  $("read-count").textContent = "0";
  $("impression-count").textContent = `${state.impressions.length.toLocaleString("vi-VN")} impression`;
  $("user-select").value = String(data.id);
  $("history-warning").hidden = data.train_user;
  $("history-warning").textContent = data.train_user
    ? ""
    : "Người dùng này không có trong train. Một số mô hình embedding ID sẽ bị chặn.";
  renderFeed();
  renderHistory();
  renderContext();
  if ($("page-recommend").classList.contains("active")) {
    await refreshRecommendations();
  }
}

function renderFeed() {
  if (!state.scenario) return;
  const query = $("search-input").value.trim().toLocaleLowerCase("vi");
  const category = $("category-filter").value;
  const visible = state.scenario.items.filter((item) => {
    const matchesText = !query || item.title.toLocaleLowerCase("vi").includes(query);
    const matchesCategory = !category || item.category === category;
    const matchesChip = !state.activeCategory || item.category === state.activeCategory;
    return matchesText && matchesCategory && matchesChip;
  });
  $("feed-count").textContent = `${visible.length} / ${state.scenario.items.length} tin`;
  $("feed-empty").hidden = visible.length > 0;
  $("feed").replaceChildren(...visible.map((item, index) => {
    const card = document.createElement("article");
    card.className = "news-card";
    const isRead = state.simulatedHistory.includes(item.news_id);
    card.innerHTML =
      `<span class="news-number">${String(index + 1).padStart(2, "0")}</span>` +
      `<div class="news-copy"><h3>${esc(item.title)}</h3><p>${esc(item.category || "Chưa phân loại")}</p>` +
      `<div class="news-tags"><span class="category-tag">${esc(item.category || "Khác")}</span>` +
      (isRead ? '<span class="read-tag">Đã đọc</span>' : "") +
      (item.clicked ? '<span class="true-click-tag">Click thật trong dev</span>' : "") +
      `</div></div><button class="read-button" type="button" ${isRead ? "disabled" : ""}>` +
      `${isRead ? "Đã đọc" : "Đọc tin →"}</button>`;
    card.querySelector(".read-button").addEventListener("click", () => readArticle(item));
    return card;
  }));
}

function renderHistory() {
  if (!state.scenario) return;
  const source = state.scenario.history || { history: [], observed_clicks: [] };
  const entries = [
    ...source.history.map((item) => ({ ...item, source: "History", simulated: false })),
    ...source.observed_clicks.map((item) => ({
      ...item,
      source: "Click đồ thị trước impression",
      simulated: false,
    })),
    ...state.simulatedHistory.map((newsId) => {
      const item = state.scenario.items.find((candidate) => candidate.news_id === newsId);
      return {
        news_id: newsId,
        title: item?.title || newsId,
        source: "Đọc trong phiên",
        simulated: true,
      };
    }),
  ];
  $("history-count").textContent = String(
    source.history.length + source.observed_clicks.length + state.simulatedHistory.length,
  );
  $("read-count").textContent = String(state.simulatedHistory.length);
  $("history-list").innerHTML = entries.length
    ? entries.map((item, index) =>
      `<div class="history-item${item.simulated ? " simulated" : ""}">` +
      `<span class="history-symbol">${item.simulated ? "↗" : "◷"}</span>` +
      `<span title="${esc(item.title)}">${esc(item.title)}<small>${esc(item.source)}</small></span>` +
      (item.simulated
        ? `<button class="remove-history" type="button" data-index="${index}" aria-label="Xóa ${esc(item.title)}">×</button>`
        : "") +
      `</div>`,
    ).join("")
    : '<div class="empty-state">Người dùng này chưa có lịch sử đọc.</div>';
  $("history-list").querySelectorAll(".remove-history").forEach((button) => {
    button.addEventListener("click", () => {
      const item = entries[Number(button.dataset.index)];
      state.simulatedHistory = state.simulatedHistory.filter((id) => id !== item.news_id);
      renderHistory();
      renderFeed();
      if ($("page-recommend").classList.contains("active")) refreshRecommendations();
    });
  });
}

function renderContext() {
  const target = $("user-context");
  if (!state.scenario) {
    target.innerHTML = "<span>Chọn người dùng dev ở trang Lướt tin để bắt đầu.</span>";
    return;
  }
  const time = new Date(state.scenario.timestamp * 1000).toLocaleString("vi-VN", {
    timeZone: "UTC",
    dateStyle: "medium",
    timeStyle: "short",
  });
  target.innerHTML =
    `<span>Đang xem <b>${esc(state.scenario.user_id)}</b> · impression ${state.scenario.id} · ${esc(time)} UTC` +
    ` · History ${state.scenario.history_count} bài</span>` +
    `<span class="context-pill">${state.scenario.train_user ? "User có trong train" : "Cold-start · user chưa có trong train"}</span>`;
}

function readArticle(item) {
  if (!state.scenario || state.simulatedHistory.includes(item.news_id)) return;
  const limit = Number(state.bootstrap?.config?.history_size || 50);
  state.simulatedHistory.push(item.news_id);
  if (state.simulatedHistory.length > limit) state.simulatedHistory.shift();
  renderFeed();
  renderHistory();
  toast(`Đã thêm “${item.title}” vào lịch sử phiên.`);
  if ($("page-recommend").classList.contains("active")) refreshRecommendations();
}

function setupUserOptions() {
  const select = $("user-select");
  const options = state.impressions.map((item) => {
    const option = document.createElement("option");
    option.value = item.id;
    option.textContent = scenarioLabel(item);
    return option;
  });
  select.replaceChildren(...options);
  $("impression-count").textContent =
    `${state.impressions.length.toLocaleString("vi-VN")} impression`;
  if (state.impressions.length) loadScenario(state.impressions[0].id).catch(showError);
}

function setupCategories() {
  const categories = state.bootstrap.categories || [];
  $("category-filter").replaceChildren(
    new Option("Tất cả thể loại", ""),
    ...categories.map((category) => new Option(category, category)),
  );
  $("category-chips").innerHTML =
    `<button class="chip active" type="button" data-category="">Tất cả</button>` +
    categories.map((category) =>
      `<button class="chip" type="button" data-category="${esc(category)}">${esc(category)}</button>`,
    ).join("");
  $("category-chips").querySelectorAll(".chip").forEach((button) => {
    button.addEventListener("click", () => {
      state.activeCategory = button.dataset.category;
      $("category-chips").querySelectorAll(".chip").forEach((chip) =>
        chip.classList.toggle("active", chip === button),
      );
      renderFeed();
    });
  });
}

function setupModels() {
  const models = state.bootstrap.models || [];
  const primary = $("primary-model");
  primary.replaceChildren(...models.map((model) => new Option(model.name, model.id)));
  const defaultOrder = ["TGAT_PLM", "TGAT", "RecentPopularity"];
  const defaults = defaultOrder
    .filter((name) => models.some((item) => item.id === name))
    .slice(0, 3);
  state.selectedModels = defaults;
  if (models.length) primary.value = models[0].id;
  $("compare-models").innerHTML = models.map((model) =>
    `<label class="model-option"><input type="checkbox" value="${esc(model.id)}" ${defaults.includes(model.id) ? "checked" : ""}>` +
    `<span>${esc(model.id)}</span></label>`,
  ).join("");
  $("compare-models").querySelectorAll("input").forEach((input) => {
    input.addEventListener("change", () => {
      let selected = [...$("compare-models").querySelectorAll("input:checked")]
        .map((checkbox) => checkbox.value);
      const primaryModel = primary.value;
      if (!selected.includes(primaryModel)) selected.unshift(primaryModel);
      if (selected.length > 3) {
        input.checked = false;
        selected = selected.filter((model) => model !== input.value);
        toast("Có thể so sánh tối đa 3 mô hình.");
      }
      state.selectedModels = [...new Set(selected)].slice(0, 3);
      syncModelCheckboxes();
      refreshRecommendations();
    });
  });
  primary.addEventListener("change", () => {
    if (!state.selectedModels.includes(primary.value)) {
      state.selectedModels = [primary.value, ...state.selectedModels].slice(0, 3);
    } else {
      state.selectedModels = [
        primary.value,
        ...state.selectedModels.filter((model) => model !== primary.value),
      ];
    }
    syncModelCheckboxes();
    refreshRecommendations();
  });
}

function syncModelCheckboxes() {
  $("compare-models").querySelectorAll("input").forEach((input) => {
    input.checked = state.selectedModels.includes(input.value);
  });
}

async function refreshRecommendations() {
  if (!state.scenario) {
    $("recommendation-grid").innerHTML = '<div class="panel loading">Chọn người dùng dev trước khi xem gợi ý.</div>';
    return;
  }
  const models = state.selectedModels.length ? state.selectedModels : [state.bootstrap.models[0].id];
  $("recommendation-grid").innerHTML = '<div class="panel loading">Đang xếp hạng tin…</div>';
  $("model-warning").hidden = true;
  $("dynamic-note").hidden = !state.simulatedHistory.length;
  $("dynamic-note").textContent =
    "Lịch sử đọc trong phiên đã cập nhật thứ hạng theo đúng notebook. Cạnh đồ thị vẫn bị giới hạn timestamp < thời điểm impression.";
  try {
    const data = await api("/api/recommendations", {
      method: "POST",
      body: JSON.stringify({
        impression_id: state.scenario.id,
        models,
        simulated_history: state.simulatedHistory,
      }),
    });
    renderRecommendations(data);
    if (data.warning) {
      $("model-warning").textContent = data.warning;
      $("model-warning").hidden = false;
    }
    const analysisQuery = new URLSearchParams({ models: models.join(",") });
    state.simulatedHistory.forEach((newsId) =>
      analysisQuery.append("simulated_history", newsId),
    );
    const analysis = await api(
      `/api/analysis/${state.scenario.id}?${analysisQuery.toString()}`,
    );
    renderAnalysis(analysis);
  } catch (error) {
    $("recommendation-grid").innerHTML = "";
    $("analysis-error").textContent = error.message;
    $("analysis-error").hidden = false;
    showError(error.message);
  }
}

function renderRecommendations(data) {
  $("recommendation-badge").textContent =
    data.dynamic ? "Cập nhật theo lịch sử phiên" : "Ranking đã tính sẵn";
  $("dynamic-note").hidden = !data.dynamic;
  $("dynamic-note").textContent = data.warning || "";
  $("recommendation-grid").replaceChildren(...data.models.map((result, index) => {
    const column = document.createElement("section");
    column.className = `recommendation-column${index === 0 ? " primary" : ""}`;
    column.innerHTML =
      `<div class="recommendation-model-heading"><h3>${esc(modelLabel(result.model))}</h3>` +
      `<span class="model-caption">${esc(result.model)}</span></div>` +
      (result.warning
        ? `<p class="warning-banner">${esc(result.warning)}</p>`
        : result.recommendations.map((item) => {
        const reason = item.reason
          ? `Gần với “${esc(item.reason.title)}” · ${format(item.reason.similarity * 100, 0)}%`
          : "Chưa có bài lịch sử để giải thích";
        return `<article class="rec-item"><span class="rec-rank">${item.rank}</span>` +
          `<div class="rec-content"><div class="rec-title-line"><h4 class="rec-title">${esc(item.title)}</h4>` +
          `<span class="rec-score">${format(item.score, 4)}</span></div>` +
          `<div class="rec-meta"><span class="category-tag">${esc(item.category || "Khác")}</span>` +
          (item.clicked ? '<span class="rec-true">Click thật</span>' : "") +
          `<span class="rec-reason">${reason}</span></div></div></article>`;
      }).join(""));
    return column;
  }));
}

function renderMetrics() {
  const metrics = state.bootstrap.metrics || [];
  const names = ["AUC", "MRR", "nDCG@5", "nDCG@10", "Recall@10"];
  $("metrics-table").innerHTML = metrics.map((item) =>
    `<tr class="${item.model === "TGAT_PLM" ? "featured" : ""}"><td>${esc(item.model)}</td>` +
    names.map((name) => `<td>${format(item.metrics[name], 4)}</td>`).join("") +
    `</tr>`,
  ).join("");
  $("metrics-seed").textContent = state.bootstrap.seed;
  if (!window.Chart) {
    return;
  }
  state.charts.metrics?.destroy();
  const colors = ["#9af0d0", "#9ab8ff", "#f0c879", "#c4a6ff", "#ff9b9b"];
  state.charts.metrics = new Chart($("metrics-chart"), {
    type: "bar",
    data: {
      labels: metrics.map((entry) => entry.model),
      datasets: names.map((name, index) => ({
        label: name,
        data: metrics.map((entry) => entry.metrics[name]),
        backgroundColor: colors[index],
        borderRadius: 3,
      })),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { ticks: { color: getComputedStyle(document.documentElement).getPropertyValue("--muted") }, grid: { display: false } },
        y: { min: 0, max: 1, ticks: { color: getComputedStyle(document.documentElement).getPropertyValue("--muted") }, grid: { color: "rgba(140,155,175,.12)" } },
      },
      plugins: {
        legend: { position: "bottom", labels: { color: getComputedStyle(document.documentElement).getPropertyValue("--muted"), usePointStyle: true, boxWidth: 7, font: { size: 10 } } },
      },
    },
  });
}

function renderAnalysis(data) {
  $("analysis-error").hidden = true;
  const ranks = data.actual_click_ranks;
  $("click-ranks").innerHTML = Object.entries(ranks).map(([model, values]) =>
    `<div class="click-rank-row"><span>${esc(model)}</span>` +
    (values === null
      ? '<span class="no-click">Không hỗ trợ user chưa có trong train</span>'
      : values.length
      ? `<b>${values.map((rank) => `#${rank}`).join(", ")}</b>`
      : '<span class="no-click">Không có click trong impression</span>') +
    `</div>`,
  ).join("");
  renderHitChart(data.hit_rates || []);
  renderCategoryAnalysis(data);
  renderOverlap(data.top10_overlap || []);
  renderGroups(data.cold_start_comparison);
}

function renderHitChart(rows) {
  if (!window.Chart) return;
  state.charts.hits?.destroy();
  const colors = ["#9af0d0", "#9ab8ff", "#f0c879", "#c4a6ff"];
  state.charts.hits = new Chart($("hits-chart"), {
    type: "bar",
    data: {
      labels: rows.map((row) => row.model),
      datasets: [1, 3, 5, 10].map((cutoff, index) => ({
        label: `Hit@${cutoff}`,
        data: rows.map((row) => row[`hit@${cutoff}`]),
        backgroundColor: colors[index],
        borderRadius: 3,
      })),
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { min: 0, max: 1, ticks: { color: getComputedStyle(document.documentElement).getPropertyValue("--muted") }, grid: { color: "rgba(140,155,175,.12)" } },
        y: { ticks: { color: getComputedStyle(document.documentElement).getPropertyValue("--muted"), font: { size: 9 } }, grid: { display: false } },
      },
      plugins: { legend: { position: "bottom", labels: { color: getComputedStyle(document.documentElement).getPropertyValue("--muted"), usePointStyle: true, boxWidth: 7, font: { size: 9 } } } },
    },
  });
}

function renderCategoryAnalysis(data) {
  const history = data.history_categories || {};
  const selected = new Set(state.selectedModels);
  const rows = data.recommendation_categories.filter((item) => selected.has(item.model));
  const tags = (counts) => Object.entries(counts).length
    ? Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([category, count]) =>
      `<span class="category-count">${esc(category)} <b>${count}</b></span>`,
    ).join("")
    : '<span class="muted small">Chưa có thể loại</span>';
  $("category-analysis").innerHTML =
    `<div class="category-block"><div><span>Lịch sử &amp; click trước impression</span><span>${Object.values(history).reduce((a, b) => a + b, 0)} bài</span></div>` +
    `<div class="category-tags">${tags(history)}</div></div>` +
    rows.map((item) =>
      `<div class="category-block"><div><span>Top 10 · ${esc(item.model)}</span><span>${item.diversity} thể loại</span></div>` +
      `<div class="category-tags">${tags(item.top10)}</div></div>`,
    ).join("");
}

function renderOverlap(rows) {
  $("overlap-analysis").innerHTML = rows.length
    ? rows.map((item) => {
      const percent = Math.round(item.jaccard_top10 * 100);
      return `<div class="overlap-row"><span>${esc(item.models[0])}</span>` +
        `<span class="overlap-meter"><i style="width:${percent}%"></i></span>` +
        `<span>${esc(item.models[1])}</span><b>${percent}%</b></div>`;
    }).join("")
    : '<p class="muted small">Chọn từ 2 mô hình để so sánh.</p>';
}

function renderGroups(groups) {
  if (!groups) return;
  $("group-definition").textContent = groups.definition;
  const chosen = new Set(state.selectedModels);
  const render = (items, title) => {
    const visible = items.filter((item) => chosen.has(item.model));
    return `<article class="group-card"><h4>${esc(title)}</h4>` +
      (visible.length ? visible.map((item) =>
        `<p><b>${esc(item.model)}</b> · n=${item.impressions} · AUC ${format(item.metrics.AUC)} · nDCG@10 ${format(item.metrics["nDCG@10"])}</p>`,
      ).join("") : '<p>Không có mẫu phù hợp.</p>') +
      `</article>`;
  };
  $("group-analysis").innerHTML =
    render(groups.cold_start, "History rỗng") +
    render(groups.long_history, "History dài");
}

function renderModelCards() {
  const metrics = Object.fromEntries(
    (state.bootstrap.metrics || []).map((item) => [item.model, item.metrics]),
  );
  $("model-cards").innerHTML = state.bootstrap.models.map((model) => {
    const metric = metrics[model.id] || {};
    const idBased = ["NPA", "LSTUR", "LightGCN", "TCCM_MIND"].includes(model.id);
    return `<article class="model-card"><div class="model-card-top"><span class="model-code">${esc(model.id)}</span>` +
      `<span class="model-type">${idBased ? "ID / cá nhân hóa" : "Nội dung / xếp hạng"}</span></div>` +
      `<p>${esc(model.description)}</p><div class="model-metrics">` +
      `<span>AUC<b>${format(metric.AUC, 4)}</b></span><span>MRR<b>${format(metric.MRR, 4)}</b></span>` +
      `<span>nDCG@10<b>${format(metric["nDCG@10"], 4)}</b></span></div></article>`;
  }).join("");
  const ignored = new Set(["mode"]);
  $("config-values").innerHTML = Object.entries(state.bootstrap.config)
    .filter(([key]) => !ignored.has(key))
    .map(([key, value]) => {
      const display = Array.isArray(value) ? value.join(", ") : String(value ?? "null");
      return `<div class="config-item"><span>${esc(key)}</span><b>${esc(display)}</b></div>`;
    }).join("");
}

function initTheme() {
  const saved = localStorage.getItem("mind-demo-theme");
  if (saved === "light") document.documentElement.dataset.theme = "light";
  const label = () => {
    $("theme-toggle").innerHTML =
      `<span>◐</span> Giao diện ${document.documentElement.dataset.theme === "light" ? "sáng" : "tối"}`;
  };
  label();
  $("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("mind-demo-theme", next);
    label();
    renderMetrics();
    if (state.scenario) refreshRecommendations();
  });
}

async function init() {
  try {
    state.bootstrap = await api("/api/bootstrap");
    state.impressions = (await api("/api/impressions")).impressions;
    $("topbar-status").textContent = "Dữ liệu dev đã sẵn sàng";
    setupCategories();
    setupModels();
    renderMetrics();
    renderModelCards();
    setupUserOptions();
  } catch (error) {
    $("topbar-status").textContent = "Không kết nối được dữ liệu";
    showError(error.message);
  }
}

document.querySelectorAll(".nav-link").forEach((button) => {
  button.addEventListener("click", () => goTo(button.dataset.page));
});
$("load-user").addEventListener("click", () => {
  const impressionId = Number($("user-select").value);
  if (impressionId) loadScenario(impressionId).catch((error) => showError(error.message));
});
$("user-select").addEventListener("change", () => {
  const impressionId = Number($("user-select").value);
  if (impressionId) loadScenario(impressionId).catch((error) => showError(error.message));
});
$("search-input").addEventListener("input", renderFeed);
$("category-filter").addEventListener("change", renderFeed);
$("clear-history").addEventListener("click", () => {
  state.simulatedHistory = [];
  renderHistory();
  renderFeed();
  if ($("page-recommend").classList.contains("active")) refreshRecommendations();
  toast("Đã xóa lịch sử đọc trong phiên.");
});
initTheme();
init();
