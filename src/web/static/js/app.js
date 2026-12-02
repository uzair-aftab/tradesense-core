/**
 * TradeSense v10.0 — Clean-Slate Frontend Controller
 * Focused exclusively on:
 *   1. 26-Symbol Long-Only Equities & Crypto Signals + Chart Brackets
 *   2. Active Forward Paper Trading Simulation ($10,000 USD)
 *   3. 1-Year Zero-Lookahead Backtest Proof
 */

const state = {
  activeTab: "signals",
  activeSymbol: document.body.dataset.activeSymbol || "BTC-USD",
  chartTimeframe: "AUTO",
  trailingMode: "SINGLE_LOT_TRAIL",
  sigAssetClass: "ALL",
  sigSideFilter: "ALL",
  allSignals: [],
  activeSignalObj: null,
  activeOpenPos: null,
  recAllocUsd: 500,
  isArmed: true,
  backtestData: null,
  btFilter: "ALL",
  chart: null,
  candleSeries: null,
  ema9Series: null,
  ema21Series: null,
  priceLines: [],
  resizeObserver: null,
};

function escHtml(v) {
  return String(v ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtUsd(val, decimals = null, signed = false) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "—";
  const d = decimals !== null ? decimals : (Math.abs(n) < 5 ? 3 : 2);
  const absStr = Math.abs(n).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  if (n < 0) return `-$${absStr}`;
  if (signed && n > 0) return `+$${absStr}`;
  return `$${absStr}`;
}

function fmtPct(val, signed = true) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "—";
  const s = signed && n > 0 ? "+" : "";
  return `${s}${n.toFixed(2)}%`;
}

function showToast(msg) {
  const t = document.getElementById("toast");
  const txt = document.getElementById("toast-text");
  if (!t || !txt) return;
  txt.innerText = msg;
  t.classList.add("show");
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => t.classList.remove("show"), 3200);
}

function copyText(text, label = "Value") {
  if (!navigator.clipboard) {
    showToast(`Copy: ${text}`);
    return;
  }
  navigator.clipboard.writeText(text).then(
    () => showToast(`Copied ${label}`),
    () => showToast(`Copy: ${text}`)
  );
}

function copyElementText(elId, label) {
  const el = document.getElementById(elId);
  if (el && el.innerText && el.innerText !== "—") {
    copyText(el.innerText.trim(), label);
  }
}

async function apiJson(url, opts = {}) {
  const resp = await fetch(url, opts);
  if (resp.status === 401) {
    window.location.replace("/login");
    throw new Error("Unauthorized");
  }
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || data.message || `HTTP ${resp.status}`);
  }
  return data;
}

function signalBadgeHtml(sig, isHeld = false) {
  if (sig === "STRONG_BUY") {
    return `<span class="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-600/70 font-bold text-[10px]">STRONG BUY</span>`;
  }
  if (sig === "BUY") {
    return `<span class="px-2 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-700 font-bold text-[10px]">BUY LONG</span>`;
  }
  if (sig === "SELL") {
    const lbl = isHeld ? "SELL · CLOSE LONG" : "SELL · STAY CASH";
    return `<span class="px-2 py-0.5 rounded bg-rose-950 text-rose-300 border border-rose-800 font-bold text-[10px]">${lbl}</span>`;
  }
  return `<span class="px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700 font-semibold text-[10px]">WAIT</span>`;
}

function stageBadgeHtml(stage) {
  const s = String(stage || "INITIAL");
  if (s === "TRAILING_PROFIT_TP2") {
    return `<span class="px-2 py-0.5 rounded bg-sky-950 text-sky-300 border border-sky-700 font-bold text-[10px]">TRAIL TP2</span>`;
  }
  if (s === "TRAILING_PROFIT_TP1") {
    return `<span class="px-2 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-700 font-bold text-[10px]">TRAIL TP1</span>`;
  }
  if (s === "BREAKEVEN_LOCK") {
    return `<span class="px-2 py-0.5 rounded bg-amber-950 text-amber-300 border border-amber-700 font-bold text-[10px]">BE LOCK +1R</span>`;
  }
  return `<span class="px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700 text-[10px]">INITIAL SL</span>`;
}

// ─────────────────────────────────────────────────────────────────────────────
// Navigation & Header Actions
// ─────────────────────────────────────────────────────────────────────────────
function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-pane").forEach((p) => {
    p.classList.toggle("hidden", p.id !== `tab-${tabName}`);
  });
  if (tabName === "signals") {
    if (state.chart) {
      const box = document.getElementById("chart-container");
      if (box && box.clientWidth > 0) state.chart.applyOptions({ width: box.clientWidth });
    }
    loadSignalsFeed(false);
  } else if (tabName === "simulation") {
    loadSimulationPortfolio();
  } else if (tabName === "backtest") {
    loadBacktestSummary();
  }
}

async function logoutSession() {
  try {
    await apiJson("/api/auth/logout", { method: "POST" });
  } catch (_) {}
  window.location.replace("/login");
}

function refreshActiveView() {
  if (state.activeTab === "signals") {
    loadSignalsFeed(true);
    loadSymbolChart(state.activeSymbol);
  } else if (state.activeTab === "simulation") {
    loadSimulationPortfolio();
  } else {
    loadBacktestSummary();
  }
}

function syncArmedButtons(armed) {
  state.isArmed = !!armed;
  ["btn-kpi-arm", "btn-sim-arm"].forEach((id) => {
    const btn = document.getElementById(id);
    if (!btn) return;
    btn.innerText = armed ? "Armed ●" : "Paused ○";
    btn.className = armed
      ? "px-2.5 sm:px-3 py-1 sm:py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold transition"
      : "px-2.5 sm:px-3 py-1 sm:py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-300 text-xs font-bold transition";
  });
}

function syncTrailingDropdowns(mode) {
  state.trailingMode = mode;
  ["signals-trailing-mode", "sim-trailing-mode"].forEach((id) => {
    const sel = document.getElementById(id);
    if (sel) sel.value = mode;
  });
}

async function toggleBotArmed() {
  try {
    const nextState = !state.isArmed;
    await apiJson("/api/simulation/arm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ is_armed: nextState }),
    });
    syncArmedButtons(nextState);
    showToast(nextState ? "Forward Paper Bot Armed" : "Forward Paper Bot Paused");
  } catch (err) {
    showToast("Failed to toggle bot: " + err.message);
  }
}

async function onTrailingModeChanged(newMode) {
  syncTrailingDropdowns(newMode);
  try {
    await apiJson("/api/simulation/trailing-mode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ trailing_mode: newMode }),
    });
    showToast(
      newMode === "HYBRID_SCALE_OUT"
        ? "Trailing Mode: Hybrid 50% TP1 + Runner"
        : "Trailing Mode: 100% Trailing TP (Default)"
    );
    await Promise.all([loadSignalsFeed(false), loadSymbolChart(state.activeSymbol)]);
  } catch (err) {
    showToast("Error updating mode: " + err.message);
  }
}

async function runSimCycleNow() {
  const btns = ["btn-sim-run"];
  btns.forEach((id) => {
    const el = document.getElementById(id);
    if (el) {
      el.disabled = true;
      el.innerText = "Running...";
    }
  });
  try {
    const res = await apiJson("/api/simulation/run-cycle", { method: "POST" });
    const c = res.cycle || {};
    showToast(`Cycle #${c.cycles_completed || 1}: marked ${c.marked_positions || 0}, closed ${c.closed_count || 0}, new BUYs ${c.auto_buys || 0}`);
    if (state.activeTab === "simulation") {
      await loadSimulationPortfolio();
    } else {
      await Promise.all([loadSignalsFeed(false), loadSymbolChart(state.activeSymbol)]);
    }
  } catch (err) {
    showToast("Simulation run failed: " + err.message);
  } finally {
    btns.forEach((id) => {
      const el = document.getElementById(id);
      if (el) {
        el.disabled = false;
        el.innerText = "Run Sim Now";
      }
    });
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// TAB 1: 26-Symbol Signals Feed
// ─────────────────────────────────────────────────────────────────────────────
async function loadSignalsFeed(force = false) {
  const scanBtn = document.getElementById("btn-rescan-26");
  if (force && scanBtn) {
    scanBtn.disabled = true;
    scanBtn.innerText = "Scanning...";
  }
  try {
    const qs = new URLSearchParams({
      asset_class: state.sigAssetClass,
      signal: state.sigSideFilter,
      trailing_mode: state.trailingMode,
      force: force ? "true" : "false",
    });
    const data = await apiJson(`/api/signals/feed?${qs.toString()}`);
    state.allSignals = data.signals || [];

    if (data.trailing_mode) syncTrailingDropdowns(data.trailing_mode);

    const counts = data.summary_counts || {};
    document.getElementById("kpi-sig-buy").innerText = `${counts.buy ?? 0} BUY`;
    document.getElementById("kpi-sig-sell").innerText = `${counts.sell ?? 0} SELL`;
    document.getElementById("kpi-sig-wait").innerText = `${counts.wait ?? 0} WAIT`;
    document.getElementById("signals-count-pill").innerText =
      `${counts.total ?? state.allSignals.length} Shown · ${counts.buy ?? 0} BUY · ${counts.sell ?? 0} SELL · ${counts.wait ?? 0} WAIT`;

    const kpi = data.portfolio_kpi || {};
    if (kpi.equity_usd !== undefined) {
      const eqStr = fmtUsd(kpi.equity_usd, 2);
      document.getElementById("header-equity-usd").innerText = eqStr;
      document.getElementById("kpi-equity-usd").innerText = eqStr;
      const retEl = document.getElementById("kpi-return-pct");
      retEl.innerText = fmtPct(kpi.return_pct);
      retEl.className = Number(kpi.return_pct) >= 0 ? "font-bold text-emerald-400" : "font-bold text-rose-400";
      document.getElementById("kpi-cash-usd").innerText = fmtUsd(kpi.cash_usd, 2);
      document.getElementById("kpi-open-count").innerText = `${kpi.open_count ?? 0} / ${kpi.max_positions ?? 6}`;
      syncArmedButtons(kpi.is_armed);
    }

    const bot = data.bot_status || {};
    document.getElementById("kpi-bot-cycle").innerText = bot.last_cycle_ts
      ? `Cycle #${bot.cycles_completed} · ${bot.last_cycle_ts}`
      : "60s auto-loop ready";

    if (data.market_clock && data.market_clock.toronto_time) {
      document.getElementById("market-clock-text").innerText = `${data.market_clock.toronto_time} · ${data.market_clock.msg}`;
    }

    applySignalClientFilter();

    // Auto-select top BUY signal on first load if current activeSymbol wasn't explicitly clicked yet
    if (!window.__initialChartLoaded && state.allSignals.length > 0) {
      window.__initialChartLoaded = true;
      const topBuy = state.allSignals.find((s) => s.signal === "STRONG_BUY" || s.signal === "BUY");
      if (topBuy) state.activeSymbol = topBuy.symbol;
      await loadSymbolChart(state.activeSymbol);
    }
  } catch (err) {
    showToast("Signal scan failed: " + err.message);
  } finally {
    if (scanBtn) {
      scanBtn.disabled = false;
      scanBtn.innerText = "Rescan 26";
    }
  }
}

function applySignalClientFilter() {
  const q = (document.getElementById("signals-search-input")?.value || "").trim().toUpperCase();
  const rows = state.allSignals.filter((s) => {
    if (!q) return true;
    return s.symbol.toUpperCase().includes(q) || s.name.toUpperCase().includes(q);
  });
  renderSignalsTable(rows);
  renderSignalsMobile(rows);
}

function findSignalBySymbol(sym) {
  return state.allSignals.find((s) => s.symbol === sym) || (state.activeSignalObj?.symbol === sym ? state.activeSignalObj : null);
}

function renderSignalsTable(rows) {
  const tbody = document.getElementById("signals-table-body");
  if (!tbody) return;
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="10" class="py-8 text-center text-slate-500 font-sans">No signals match the active filter.</td></tr>`;
    return;
  }

  tbody.innerHTML = rows.map((s) => {
    const isSel = s.symbol === state.activeSymbol;
    const isBuy = s.signal === "BUY" || s.signal === "STRONG_BUY";
    const rowBg = isSel ? "bg-sky-950/35" : "hover:bg-slate-900/80";
    const evCls = Number(s.net_ev_pct) > 0 ? "text-emerald-400" : "text-slate-400";
    const primaryReason = (s.rationale_bullets && s.rationale_bullets[s.rationale_bullets.length - 1]) || s.regime;
    const ipoTag = s.is_ipo_fallback ? `<span class="ml-1 px-1 rounded bg-amber-950 text-amber-300 text-[9px]">IPO 1h</span>` : "";

    let actionBtn = `<button type="button" onclick="event.stopPropagation(); copyRowTicket('${escHtml(s.symbol)}')" class="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 text-[10px]">Copy</button>`;
    if (isBuy) {
      actionBtn += ` <button type="button" onclick="event.stopPropagation(); quickPaperBuy('${escHtml(s.symbol)}')" class="px-2 py-1 rounded bg-emerald-600 hover:bg-emerald-500 text-white font-bold text-[10px]">Buy</button>`;
    } else if (s.signal === "SELL" && s.is_held) {
      actionBtn += ` <button type="button" onclick="event.stopPropagation(); closePaperPosition('${escHtml(s.symbol)}')" class="px-2 py-1 rounded bg-rose-600 hover:bg-rose-500 text-white font-bold text-[10px]">Close</button>`;
    }

    return `
      <tr class="${rowBg} cursor-pointer transition" onclick="selectSymbolChart('${escHtml(s.symbol)}')">
        <td class="py-2.5 pr-2">
          <div class="font-bold text-white">${escHtml(s.symbol)}${ipoTag}</div>
          <div class="text-[10px] font-sans text-slate-400 truncate max-w-[140px]">${escHtml(s.horizon_label)}</div>
        </td>
        <td class="py-2.5 px-2 whitespace-nowrap">${signalBadgeHtml(s.signal, s.is_held)}</td>
        <td class="py-2.5 px-2 text-right text-white font-semibold">${fmtUsd(s.entry_price)}</td>
        <td class="py-2.5 px-2 text-right text-rose-400">${fmtUsd(s.stop_loss)} <span class="text-[10px] text-slate-500 block">-${Number(s.stop_loss_pct).toFixed(1)}%</span></td>
        <td class="py-2.5 px-2 text-right text-amber-300">${fmtUsd(s.breakeven_trigger)}</td>
        <td class="py-2.5 px-2 text-right text-emerald-400">${fmtUsd(s.tp1_price)} <span class="text-[10px] text-slate-500 block">+${Number(s.tp1_pct).toFixed(1)}%</span></td>
        <td class="py-2.5 px-2 text-right text-sky-400">${fmtUsd(s.tp2_price)} <span class="text-[10px] text-slate-500 block">+${Number(s.tp2_pct).toFixed(1)}%</span></td>
        <td class="py-2.5 px-2 text-right">
          <span class="text-slate-200">${Number(s.rr_tp1).toFixed(1)}R</span>
          <span class="text-[10px] block ${evCls}">${fmtPct(s.net_ev_pct)} EV</span>
        </td>
        <td class="py-2.5 px-2.5 font-sans">
          <span class="text-[10px] font-mono text-sky-300 block">${escHtml(s.regime)} · OOS ${fmtPct(s.oos_skill_pct)}</span>
          <span class="text-[10px] text-slate-400 truncate block max-w-[230px]">${escHtml(primaryReason)}</span>
        </td>
        <td class="py-2.5 pl-2 text-right whitespace-nowrap">${actionBtn}</td>
      </tr>
    `;
  }).join("");
}

function renderSignalsMobile(rows) {
  const box = document.getElementById("signals-mobile-cards");
  if (!box) return;
  if (!rows.length) {
    box.innerHTML = `<div class="py-6 text-center text-xs text-slate-500">No signals match the active filter.</div>`;
    return;
  }

  box.innerHTML = rows.map((s) => {
    const isBuy = s.signal === "BUY" || s.signal === "STRONG_BUY";
    const primaryReason = (s.rationale_bullets && s.rationale_bullets[s.rationale_bullets.length - 1]) || s.regime;
    const buyOrClose = isBuy
      ? `<button type="button" onclick="quickPaperBuy('${escHtml(s.symbol)}')" class="flex-1 py-1.5 rounded bg-emerald-600 text-white font-bold text-[11px]">Paper Buy</button>`
      : (s.signal === "SELL" && s.is_held
          ? `<button type="button" onclick="closePaperPosition('${escHtml(s.symbol)}')" class="flex-1 py-1.5 rounded bg-rose-600 text-white font-bold text-[11px]">Close Long</button>`
          : "");

    return `
      <div class="p-3 rounded-lg bg-slate-950 border ${s.symbol === state.activeSymbol ? "border-sky-500" : "border-slate-800"} space-y-2">
        <div class="flex items-center justify-between gap-2">
          <div>
            <span class="font-bold text-sm font-mono text-white">${escHtml(s.symbol)}</span>
            <span class="text-[10px] text-slate-400 block">${escHtml(s.horizon_label)}</span>
          </div>
          ${signalBadgeHtml(s.signal, s.is_held)}
        </div>
        <div class="grid grid-cols-2 gap-1.5 text-[11px] font-mono">
          <div><span class="text-slate-500">Entry:</span> <strong class="text-white">${fmtUsd(s.entry_price)}</strong></div>
          <div><span class="text-slate-500">Trail SL:</span> <strong class="text-rose-400">${fmtUsd(s.stop_loss)}</strong></div>
          <div><span class="text-slate-500">BE +1R:</span> <strong class="text-amber-300">${fmtUsd(s.breakeven_trigger)}</strong></div>
          <div><span class="text-slate-500">TP1/TP2:</span> <strong class="text-emerald-400">${fmtUsd(s.tp1_price)}</strong></div>
        </div>
        <div class="text-[10px] text-slate-400">${escHtml(s.regime)} · ${escHtml(primaryReason)}</div>
        <div class="flex items-center gap-2 pt-1">
          <button type="button" onclick="selectSymbolChart('${escHtml(s.symbol)}')" class="flex-1 py-1.5 rounded bg-slate-800 text-sky-300 font-semibold text-[11px]">Chart &amp; Ticket</button>
          ${buyOrClose}
        </div>
      </div>
    `;
  }).join("");
}

function formatSignalTicketText(s) {
  if (!s) return "";
  const modeLbl = s.trailing_profit_mode === "HYBRID_SCALE_OUT" ? "Hybrid 50% TP1 + Runner" : "100% Trailing TP";
  return [
    `TRADESENSE SIGNAL · ${s.symbol} (${s.asset_class})`,
    `Signal: ${s.signal} (${s.spot_guidance}) · Long-Only`,
    `Horizon: ${s.horizon_label}`,
    `Entry: ${fmtUsd(s.entry_price)} (Zone ${fmtUsd(s.entry_zone_low)} - ${fmtUsd(s.entry_zone_high)})`,
    `Trailing SL: ${fmtUsd(s.stop_loss)} (-${Number(s.stop_loss_pct).toFixed(2)}%)`,
    `Breakeven Lock (+1R): ${fmtUsd(s.breakeven_trigger)}`,
    `TP1 (Trail Arm): ${fmtUsd(s.tp1_price)} (+${Number(s.tp1_pct).toFixed(2)}%, ${Number(s.rr_tp1).toFixed(2)}R)`,
    `TP2 (Runner): ${fmtUsd(s.tp2_price)} (+${Number(s.tp2_pct).toFixed(2)}%, ${Number(s.rr_tp2).toFixed(2)}R)`,
    `Trailing Mode: ${modeLbl} (${Number(s.trailing_callback_pct).toFixed(2)}% callback)`,
    `Regime: ${s.regime} · OOS Skill ${fmtPct(s.oos_skill_pct)}`,
  ].join("\n");
}

function copyRowTicket(sym) {
  const s = findSignalBySymbol(sym);
  if (s) copyText(formatSignalTicketText(s), `${sym} Signal Bracket`);
}

function copyFullSignalTicket() {
  if (!state.activeSignalObj) return;
  copyText(formatSignalTicketText(state.activeSignalObj), `${state.activeSignalObj.symbol} Full Signal`);
}

// ─────────────────────────────────────────────────────────────────────────────
// TAB 1: Chart & Detailed Bracket Ticket
// ─────────────────────────────────────────────────────────────────────────────
function initChartIfNeeded() {
  const container = document.getElementById("chart-container");
  if (!container || typeof LightweightCharts === "undefined") return;
  if (state.chart) return;

  state.chart = LightweightCharts.createChart(container, {
    width: container.clientWidth || 720,
    height: container.clientHeight || 400,
    layout: {
      background: { type: "solid", color: "#020617" },
      textColor: "#94a3b8",
    },
    grid: {
      vertLines: { color: "rgba(30, 41, 59, 0.45)" },
      horzLines: { color: "rgba(30, 41, 59, 0.45)" },
    },
    crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
    rightPriceScale: { borderColor: "#1e293b" },
    timeScale: { borderColor: "#1e293b", timeVisible: true, secondsVisible: false },
  });

  state.candleSeries = state.chart.addCandlestickSeries({
    upColor: "#10b981",
    downColor: "#f43f5e",
    borderVisible: false,
    wickUpColor: "#10b981",
    wickDownColor: "#f43f5e",
  });
  state.ema9Series = state.chart.addLineSeries({ color: "#38bdf8", lineWidth: 1.5, title: "EMA 9" });
  state.ema21Series = state.chart.addLineSeries({ color: "#f59e0b", lineWidth: 1.5, title: "EMA 21" });

  state.chart.subscribeCrosshairMove((param) => {
    if (!param || !param.seriesData) return;
    const bar = param.seriesData.get(state.candleSeries);
    if (!bar) return;
    document.getElementById("legend-o").innerText = fmtUsd(bar.open);
    document.getElementById("legend-h").innerText = fmtUsd(bar.high);
    document.getElementById("legend-l").innerText = fmtUsd(bar.low);
    document.getElementById("legend-c").innerText = fmtUsd(bar.close);
  });

  if (typeof ResizeObserver !== "undefined") {
    state.resizeObserver = new ResizeObserver(() => {
      if (state.chart && container.clientWidth > 0) {
        state.chart.applyOptions({
          width: container.clientWidth,
          height: container.clientHeight || 400,
        });
      }
    });
    state.resizeObserver.observe(container);
  }
}

function clearBracketLines() {
  if (!state.candleSeries || !state.priceLines.length) return;
  for (const pl of state.priceLines) {
    try { state.candleSeries.removePriceLine(pl); } catch (_) {}
  }
  state.priceLines = [];
}

function drawBracketLines(sig) {
  if (!state.candleSeries || !sig) return;
  clearBracketLines();
  const defs = [
    { price: sig.entry_price, color: "#cbd5e1", style: 1, title: "Entry" },
    { price: sig.stop_loss, color: "#f43f5e", style: 2, title: "Trailing SL" },
    { price: sig.breakeven_trigger, color: "#fbbf24", style: 1, title: "BE +1R" },
    { price: sig.tp1_price, color: "#10b981", style: 2, title: "TP1" },
    { price: sig.tp2_price, color: "#38bdf8", style: 2, title: "TP2" },
  ];
  for (const d of defs) {
    if (!Number.isFinite(Number(d.price))) continue;
    const pl = state.candleSeries.createPriceLine({
      price: Number(d.price),
      color: d.color,
      lineWidth: 1,
      lineStyle: d.style,
      axisLabelVisible: true,
      title: d.title,
    });
    state.priceLines.push(pl);
  }
}

async function selectSymbolChart(sym) {
  state.activeSymbol = sym;
  applySignalClientFilter();
  await loadSymbolChart(sym);
  document.getElementById("chart-container")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function loadSymbolChart(sym) {
  initChartIfNeeded();
  try {
    const qs = new URLSearchParams({
      timeframe: state.chartTimeframe,
      trailing_mode: state.trailingMode,
    });
    const data = await apiJson(`/api/signals/${encodeURIComponent(sym)}/chart?${qs.toString()}`);
    const sig = data.trade_signal;
    state.activeSignalObj = sig;
    state.activeOpenPos = data.open_position || null;
    state.recAllocUsd = Number(data.recommended_alloc_usd || 500);

    document.getElementById("chart-symbol").innerText = data.symbol;
    document.getElementById("chart-asset-name").innerText = data.asset?.name || data.symbol;
    document.getElementById("chart-live-price").innerText = fmtUsd(data.quote?.price);
    const chgEl = document.getElementById("chart-price-change");
    const chg = Number(data.quote?.change_pct || 0);
    chgEl.innerText = fmtPct(chg);
    chgEl.className = `text-xs font-mono font-semibold ${chg >= 0 ? "text-emerald-400" : "text-rose-400"}`;
    document.getElementById("chart-horizon-badge").innerText = `${sig.timeframe} · ${sig.horizon_label}`;

    if (data.bars && data.bars.length && state.candleSeries) {
      state.candleSeries.setData(data.bars);
      state.ema9Series.setData(data.indicators?.ema9 || []);
      state.ema21Series.setData(data.indicators?.ema21 || []);
      drawBracketLines(sig);
      state.chart.timeScale().fitContent();

      const lastBar = data.bars[data.bars.length - 1];
      document.getElementById("legend-o").innerText = fmtUsd(lastBar.open);
      document.getElementById("legend-h").innerText = fmtUsd(lastBar.high);
      document.getElementById("legend-l").innerText = fmtUsd(lastBar.low);
      document.getElementById("legend-c").innerText = fmtUsd(lastBar.close);
      document.getElementById("legend-v").innerText = Number(lastBar.volume || 0).toLocaleString("en-US", { maximumFractionDigits: 0 });
    }

    renderSignalTicket(sig, data.open_position, state.recAllocUsd);
  } catch (err) {
    showToast("Chart load error: " + err.message);
  }
}

function renderSignalTicket(sig, openPos, recAllocUsd) {
  if (!sig) return;
  const badge = document.getElementById("ticket-signal-badge");
  badge.innerHTML = signalBadgeHtml(sig.signal, sig.is_held);
  document.getElementById("ticket-guidance").innerText = `${sig.spot_guidance.replace(/_/g, " ")} · ${sig.horizon_label}`;
  document.getElementById("ticket-regime").innerText = sig.regime;
  document.getElementById("ticket-confidence").innerText = `${sig.confidence_score}/100`;
  const oosEl = document.getElementById("ticket-oos-skill");
  oosEl.innerText = fmtPct(sig.oos_skill_pct);
  oosEl.className = `font-bold text-[11px] ${Number(sig.oos_skill_pct) > 0 ? "text-emerald-400" : "text-amber-400"}`;

  document.getElementById("ticket-entry-zone").innerText = `${fmtUsd(sig.entry_zone_low)} – ${fmtUsd(sig.entry_zone_high)}`;
  document.getElementById("copy-entry").innerText = fmtUsd(sig.entry_price);
  document.getElementById("ticket-sl-pct").innerText = `-${Number(sig.stop_loss_pct).toFixed(1)}%`;
  document.getElementById("copy-sl").innerText = fmtUsd(sig.stop_loss);
  document.getElementById("copy-be").innerText = fmtUsd(sig.breakeven_trigger);
  document.getElementById("ticket-rr-tp1").innerText = `${Number(sig.rr_tp1).toFixed(1)}R`;
  document.getElementById("copy-tp1").innerText = `${fmtUsd(sig.tp1_price)} (+${Number(sig.tp1_pct).toFixed(1)}%)`;
  document.getElementById("ticket-rr-tp2").innerText = `${Number(sig.rr_tp2).toFixed(1)}R`;
  document.getElementById("copy-tp2").innerText = `${fmtUsd(sig.tp2_price)} (+${Number(sig.tp2_pct).toFixed(1)}%)`;

  const modeLbl = sig.trailing_profit_mode === "HYBRID_SCALE_OUT" ? "Hybrid 50% TP1" : "100% Trailing TP";
  document.getElementById("ticket-trail-mode-pill").innerText = `${modeLbl} (${Number(sig.trailing_callback_pct).toFixed(2)}%)`;

  const heldBox = document.getElementById("ticket-held-box");
  if (openPos) {
    heldBox.classList.remove("hidden");
    const pnlCls = Number(openPos.unrealized_pnl_usd) >= 0 ? "text-emerald-300" : "text-rose-300";
    heldBox.innerHTML = `
      <div class="flex items-center justify-between">
        <span class="font-bold text-emerald-300">OPEN PAPER LONG · ${escHtml(openPos.ticker)}</span>
        ${stageBadgeHtml(openPos.trailing_stage)}
      </div>
      <div class="text-slate-300">
        Entry ${fmtUsd(openPos.entry_price)} · Mark ${fmtUsd(openPos.current_price)} · Active SL ${fmtUsd(openPos.active_stop_price)}
      </div>
      <div class="${pnlCls}">
        Unrealized: ${fmtUsd(openPos.unrealized_pnl_usd)} (${fmtPct(openPos.unrealized_pnl_pct)}) · Locked SL ${fmtPct(openPos.locked_profit_pct)}
      </div>
    `;
  } else {
    heldBox.classList.add("hidden");
    heldBox.innerHTML = "";
  }

  const ul = document.getElementById("ticket-rationale-list");
  ul.innerHTML = (sig.rationale_bullets || []).map((b) => `<li>${escHtml(b)}</li>`).join("");

  document.getElementById("ticket-rec-alloc").innerText = fmtUsd(recAllocUsd, 0);
  const capInput = document.getElementById("ticket-capital-usd");
  if (capInput && recAllocUsd >= 50) {
    capInput.value = Math.round(recAllocUsd);
  }

  const actionBtn = document.getElementById("btn-ticket-action");
  const isBuy = sig.signal === "BUY" || sig.signal === "STRONG_BUY";
  if (openPos) {
    actionBtn.disabled = false;
    actionBtn.innerText = `Close Open ${sig.symbol} Long`;
    actionBtn.className = "w-full py-2 px-3 rounded-lg bg-rose-600 hover:bg-rose-500 text-white font-bold text-xs transition";
  } else if (isBuy) {
    actionBtn.disabled = false;
    actionBtn.innerText = `Paper Buy ${sig.symbol} (Long-Only)`;
    actionBtn.className = "w-full py-2 px-3 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-bold text-xs transition";
  } else if (sig.signal === "SELL") {
    actionBtn.disabled = true;
    actionBtn.innerText = "Cash Lock — No Short Selling";
    actionBtn.className = "w-full py-2 px-3 rounded-lg bg-slate-900 border border-rose-900/60 text-rose-400 font-semibold text-xs cursor-not-allowed";
  } else {
    actionBtn.disabled = true;
    actionBtn.innerText = "WAIT — No Entry Setup";
    actionBtn.className = "w-full py-2 px-3 rounded-lg bg-slate-900 border border-slate-800 text-slate-400 font-semibold text-xs cursor-not-allowed";
  }
}

function useRecommendedAlloc() {
  const capInput = document.getElementById("ticket-capital-usd");
  if (capInput && state.recAllocUsd >= 50) {
    capInput.value = Math.round(state.recAllocUsd);
  }
}

async function executeTicketAction() {
  const sig = state.activeSignalObj;
  if (!sig) return;
  if (state.activeOpenPos) {
    await closePaperPosition(sig.symbol);
    return;
  }
  const cap = parseFloat(document.getElementById("ticket-capital-usd")?.value || "500") || 500;
  await submitPaperBuy(sig.symbol, cap);
}

async function quickPaperBuy(sym) {
  await submitPaperBuy(sym, null);
}

async function submitPaperBuy(symbol, capitalUsd = null) {
  try {
    const res = await apiJson("/api/simulation/buy", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        symbol,
        capital_usd: capitalUsd,
        trailing_mode: state.trailingMode,
        timeframe: "AUTO",
      }),
    });
    if (res.status === "SUCCESS") {
      showToast(res.message);
      await Promise.all([loadSignalsFeed(false), loadSymbolChart(state.activeSymbol)]);
    } else {
      showToast(res.message || "Paper buy rejected");
    }
  } catch (err) {
    showToast("Paper buy failed: " + err.message);
  }
}

async function closePaperPosition(ticker) {
  try {
    const res = await apiJson("/api/simulation/close", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ticker }),
    });
    if (res.status === "SUCCESS") {
      showToast(res.message);
      if (state.activeTab === "simulation") {
        await loadSimulationPortfolio();
      } else {
        await Promise.all([loadSignalsFeed(false), loadSymbolChart(state.activeSymbol)]);
      }
    } else {
      showToast(res.message || "Close failed");
    }
  } catch (err) {
    showToast("Close failed: " + err.message);
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// TAB 2: Forward Paper Simulation Portfolio
// ─────────────────────────────────────────────────────────────────────────────
async function loadSimulationPortfolio() {
  try {
    const data = await apiJson("/api/simulation/portfolio");
    const acct = data.account || {};
    const bot = data.bot_status || {};

    syncArmedButtons(acct.is_armed);
    if (acct.trailing_mode) syncTrailingDropdowns(acct.trailing_mode);

    document.getElementById("header-equity-usd").innerText = fmtUsd(acct.equity_usd, 2);
    document.getElementById("sim-kpi-equity").innerText = fmtUsd(acct.equity_usd, 2);
    const retEl = document.getElementById("sim-kpi-return");
    retEl.innerText = `${fmtPct(acct.return_pct)} vs ${fmtUsd(acct.starting_usd, 0)}`;
    retEl.className = `stat-sub font-mono ${Number(acct.return_pct) >= 0 ? "text-emerald-400" : "text-rose-400"}`;

    document.getElementById("sim-kpi-cash").innerText = fmtUsd(acct.cash_usd, 2);
    document.getElementById("sim-kpi-open-slots").innerText = `${acct.open_count ?? 0} / ${acct.max_positions ?? 6} Open Slots`;

    const totPnl = Number(acct.unrealized_pnl_usd || 0) + Number(acct.realized_pnl_usd || 0);
    const pnlEl = document.getElementById("sim-kpi-total-pnl");
    pnlEl.innerText = fmtUsd(totPnl, 2, true);
    pnlEl.className = `stat-value mt-1 font-mono ${totPnl >= 0 ? "text-emerald-400" : "text-rose-400"}`;
    document.getElementById("sim-kpi-pnl-split").innerText =
      `Unrealized ${fmtUsd(acct.unrealized_pnl_usd, 2)} · Realized ${fmtUsd(acct.realized_pnl_usd, 2)}`;

    document.getElementById("sim-kpi-winrate").innerText =
      `${Number(acct.win_rate_pct || 0).toFixed(1)}% · ${Number(acct.profit_factor || 1).toFixed(2)} PF`;
    document.getElementById("sim-kpi-trades-fees").innerText =
      `${acct.trades_count || 0} Trades · ${fmtUsd(acct.total_fees_usd, 2)} Fees`;

    document.getElementById("sim-heartbeat-text").innerText = bot.last_cycle_ts
      ? `Cycle #${bot.cycles_completed} · Last run ${bot.last_cycle_ts} · Auto-interval ${bot.interval_seconds}s`
      : "60s background cycle ready · Checks all 26 symbols & updates monotonic trailing stops";

    renderSimOpenPositions(data.open_positions || []);
    renderSimClosedTrades(data.closed_trades || []);
    renderSimActivityLog(bot.recent_activity || []);
    renderSimLeaderboard(data.leaderboard || []);
  } catch (err) {
    showToast("Failed loading paper portfolio: " + err.message);
  }
}

function renderSimOpenPositions(positions) {
  document.getElementById("sim-open-badge").innerText = `${positions.length} Open`;
  const desktop = document.getElementById("sim-open-desktop");
  const mobile = document.getElementById("sim-open-mobile");

  if (!positions.length) {
    desktop.innerHTML = `<tr><td colspan="10" class="py-8 text-center text-slate-500 font-sans">No open paper positions. Armed bot enters top BUY signals across all 26 symbols automatically.</td></tr>`;
    mobile.innerHTML = `<div class="py-6 text-center text-xs text-slate-500">No open paper positions.</div>`;
    return;
  }

  desktop.innerHTML = positions.map((p) => {
    const unCls = Number(p.unrealized_pnl_usd) >= 0 ? "text-emerald-400" : "text-rose-400";
    const modeTag = p.trailing_mode === "HYBRID_SCALE_OUT" ? "Hybrid 50%" : "100% Trail";
    return `
      <tr class="hover:bg-slate-900/70">
        <td class="py-2.5 pr-2">
          <strong class="text-white">${escHtml(p.ticker)}</strong>
          <span class="text-[10px] text-slate-400 block font-sans">${escHtml(p.timeframe)} · ${modeTag}</span>
        </td>
        <td class="py-2.5 px-2 text-right text-slate-300">${Number(p.quantity).toFixed(4)}</td>
        <td class="py-2.5 px-2 text-right text-slate-300">${fmtUsd(p.entry_price)}</td>
        <td class="py-2.5 px-2 text-right text-white font-semibold">${fmtUsd(p.current_price)}</td>
        <td class="py-2.5 px-2 text-right text-sky-300">${fmtUsd(p.peak_price)}</td>
        <td class="py-2.5 px-2">${stageBadgeHtml(p.trailing_stage)}</td>
        <td class="py-2.5 px-2 text-right text-rose-400">${fmtUsd(p.active_stop_price)} <span class="text-[10px] text-slate-400 block">${fmtPct(p.locked_profit_pct)}</span></td>
        <td class="py-2.5 px-2 text-right text-emerald-400">${fmtUsd(p.tp1_price)} <span class="text-[10px] text-sky-400 block">${fmtUsd(p.tp2_price)}</span></td>
        <td class="py-2.5 px-2 text-right ${unCls} font-bold">${fmtUsd(p.unrealized_pnl_usd)} <span class="text-[10px] block">${fmtPct(p.unrealized_pnl_pct)}</span></td>
        <td class="py-2.5 pl-2 text-right"><button type="button" onclick="closePaperPosition('${escHtml(p.ticker)}')" class="px-2.5 py-1 rounded bg-rose-600 hover:bg-rose-500 text-white text-[11px] font-bold">Close</button></td>
      </tr>
    `;
  }).join("");

  mobile.innerHTML = positions.map((p) => {
    const unCls = Number(p.unrealized_pnl_usd) >= 0 ? "text-emerald-400" : "text-rose-400";
    return `
      <div class="p-3 rounded-lg bg-slate-950 border border-slate-800 space-y-2 text-xs font-mono">
        <div class="flex items-center justify-between">
          <span class="font-bold text-white text-sm">${escHtml(p.ticker)} <span class="text-[10px] text-slate-400">${escHtml(p.timeframe)}</span></span>
          ${stageBadgeHtml(p.trailing_stage)}
        </div>
        <div class="grid grid-cols-2 gap-1.5 text-[11px]">
          <div>Entry: <strong class="text-slate-200">${fmtUsd(p.entry_price)}</strong></div>
          <div>Mark: <strong class="text-white">${fmtUsd(p.current_price)}</strong></div>
          <div>Active SL: <strong class="text-rose-400">${fmtUsd(p.active_stop_price)}</strong></div>
          <div>Peak HWM: <strong class="text-sky-300">${fmtUsd(p.peak_price)}</strong></div>
        </div>
        <div class="flex items-center justify-between pt-1">
          <span class="${unCls} font-bold">${fmtUsd(p.unrealized_pnl_usd)} (${fmtPct(p.unrealized_pnl_pct)})</span>
          <button type="button" onclick="closePaperPosition('${escHtml(p.ticker)}')" class="px-3 py-1 rounded bg-rose-600 text-white font-bold text-[11px]">Close</button>
        </div>
      </div>
    `;
  }).join("");
}

function renderSimClosedTrades(trades) {
  document.getElementById("sim-closed-badge").innerText = `${trades.length} Trades`;
  const desktop = document.getElementById("sim-closed-desktop");
  const mobile = document.getElementById("sim-closed-mobile");

  if (!trades.length) {
    desktop.innerHTML = `<tr><td colspan="8" class="py-6 text-center text-slate-500 font-sans">No closed forward paper trades yet.</td></tr>`;
    mobile.innerHTML = `<div class="py-4 text-center text-xs text-slate-500">No closed trades yet.</div>`;
    return;
  }

  desktop.innerHTML = trades.map((t) => {
    const cls = Number(t.net_pnl_usd) >= 0 ? "text-emerald-400" : "text-rose-400";
    return `
      <tr class="hover:bg-slate-900/60">
        <td class="py-2 pr-2 font-bold text-white">${escHtml(t.ticker)}</td>
        <td class="py-2 px-2 text-right text-slate-300">${Number(t.quantity).toFixed(4)}</td>
        <td class="py-2 px-2 text-right text-slate-300">${fmtUsd(t.entry_price)} → ${fmtUsd(t.exit_price)}</td>
        <td class="py-2 px-2 text-slate-300 font-sans text-[11px]">${escHtml(t.exit_reason)}</td>
        <td class="py-2 px-2">${stageBadgeHtml(t.trailing_stage)}</td>
        <td class="py-2 px-2 text-right font-bold ${cls}">${fmtUsd(t.net_pnl_usd)} (${fmtPct(t.net_pnl_pct)})</td>
        <td class="py-2 px-2 text-right text-slate-400">${fmtUsd(t.fees_usd)}</td>
        <td class="py-2 pl-2 text-right text-slate-500 text-[10px]">${escHtml(t.closed_at)}</td>
      </tr>
    `;
  }).join("");

  mobile.innerHTML = trades.map((t) => {
    const cls = Number(t.net_pnl_usd) >= 0 ? "text-emerald-400" : "text-rose-400";
    return `
      <div class="p-2.5 rounded bg-slate-950 border border-slate-800 space-y-1 text-[11px] font-mono">
        <div class="flex items-center justify-between">
          <strong class="text-white">${escHtml(t.ticker)}</strong>
          <span class="${cls} font-bold">${fmtUsd(t.net_pnl_usd)} (${fmtPct(t.net_pnl_pct)})</span>
        </div>
        <div class="text-slate-400">${fmtUsd(t.entry_price)} → ${fmtUsd(t.exit_price)} · ${escHtml(t.exit_reason)}</div>
      </div>
    `;
  }).join("");
}

function renderSimActivityLog(items) {
  const box = document.getElementById("sim-activity-log");
  if (!box) return;
  if (!items.length) {
    box.innerHTML = `<div class="text-slate-500">No simulation events logged yet. Click "Run Sim Now" above.</div>`;
    return;
  }
  box.innerHTML = items.map((x) => `
    <div class="p-2 rounded bg-slate-950 border border-slate-800/80">
      <span class="text-slate-500">[${escHtml(x.timestamp)}]</span>
      <span class="text-sky-400 font-bold mx-1">${escHtml(x.action)}</span>
      <span class="text-slate-300">${escHtml(x.details)}</span>
    </div>
  `).join("");
}

function renderSimLeaderboard(rows) {
  const tbody = document.getElementById("sim-leaderboard");
  if (!tbody) return;
  tbody.innerHTML = rows.map((r) => {
    const cls = Number(r.return_pct) >= 0 ? "text-emerald-400" : "text-rose-400";
    return `
      <tr>
        <td class="py-2 font-sans font-semibold text-white flex items-center gap-2">
          <span class="w-5 h-5 rounded-full inline-flex items-center justify-center text-[10px] font-bold text-slate-950" style="background-color:${escHtml(r.accent_color)}">${escHtml(r.avatar_initials)}</span>
          ${escHtml(r.display_name)}
        </td>
        <td class="py-2 text-right text-white font-bold">${fmtUsd(r.equity_usd, 2)}</td>
        <td class="py-2 text-right font-bold ${cls}">${fmtPct(r.return_pct)}</td>
        <td class="py-2 text-right text-slate-400">${r.open_count} open · ${r.trades_count} closed</td>
      </tr>
    `;
  }).join("");
}

async function resetPaperPortfolio() {
  if (!window.confirm("Reset your forward paper simulation wallet back to $10,000 USD and clear open/closed paper trades?")) {
    return;
  }
  try {
    await apiJson("/api/simulation/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ starting_usd: 10000.0 }),
    });
    showToast("Paper portfolio reset to $10,000.00 USD");
    await loadSimulationPortfolio();
  } catch (err) {
    showToast("Reset failed: " + err.message);
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// TAB 3: 1-Year Backtest Proof
// ─────────────────────────────────────────────────────────────────────────────
async function loadBacktestSummary() {
  try {
    if (!state.backtestData) {
      state.backtestData = await apiJson("/api/backtest/summary");
    }
    renderBacktestCards(state.backtestData);
    renderBacktestSymbols();
  } catch (err) {
    showToast("Failed loading 1-year backtest report: " + err.message);
  }
}

function renderBacktestCards(bt) {
  const box = document.getElementById("bt-strategy-cards");
  if (!box || !bt) return;
  const p = bt.portfolios || {};
  const b = bt.benchmarks || {};

  const cards = [
    {
      name: "100% Trailing TP (Default)",
      tag: "PROVEN WINNER",
      ret: p.SINGLE_LOT_TRAIL?.total_return_pct,
      sub: `Sharpe ${p.SINGLE_LOT_TRAIL?.sharpe} · MaxDD ${p.SINGLE_LOT_TRAIL?.max_drawdown_pct}% · PF ${p.SINGLE_LOT_TRAIL?.profit_factor}`,
      highlight: true,
    },
    {
      name: "Hybrid 50% TP1 + Runner",
      tag: "TOGGLE OPTION",
      ret: p.HYBRID_SCALE_OUT?.total_return_pct,
      sub: `Sharpe ${p.HYBRID_SCALE_OUT?.sharpe} · MaxDD ${p.HYBRID_SCALE_OUT?.max_drawdown_pct}% · PF ${p.HYBRID_SCALE_OUT?.profit_factor}`,
    },
    {
      name: "Static TP / SL Baseline",
      tag: "NO TRAILING",
      ret: p.STATIC_TP_SL?.total_return_pct,
      sub: `Sharpe ${p.STATIC_TP_SL?.sharpe} · MaxDD ${p.STATIC_TP_SL?.max_drawdown_pct}% · PF ${p.STATIC_TP_SL?.profit_factor}`,
    },
    {
      name: "SPY Buy & Hold",
      tag: "MARKET BENCHMARK",
      ret: b.SPY?.return_pct,
      sub: `Sharpe ${b.SPY?.sharpe} · MaxDD ${b.SPY?.max_dd_pct}%`,
    },
    {
      name: "Watchlist Buy & Hold",
      tag: "UNFILTERED 24",
      ret: b.EW_24?.return_pct,
      sub: `Sharpe ${b.EW_24?.sharpe} · MaxDD ${b.EW_24?.max_dd_pct}%`,
    },
  ];

  box.innerHTML = cards.map((c) => `
    <div class="card p-3.5 sm:p-4 ${c.highlight ? "border-emerald-500/70 bg-emerald-950/20" : ""}">
      <div class="flex items-center justify-between gap-1">
        <span class="text-[10px] font-bold uppercase tracking-wider ${c.highlight ? "text-emerald-300" : "text-slate-400"}">${escHtml(c.tag)}</span>
      </div>
      <div class="text-xs font-semibold text-white mt-1">${escHtml(c.name)}</div>
      <div class="stat-value font-mono mt-1 ${Number(c.ret) >= 15 ? "text-emerald-400" : "text-slate-100"}">${fmtPct(c.ret)}</div>
      <div class="text-[11px] font-mono text-slate-400 mt-1">${escHtml(c.sub)}</div>
    </div>
  `).join("");
}

function renderBacktestSymbols() {
  const tbody = document.getElementById("bt-symbols-body");
  if (!tbody || !state.backtestData) return;
  const rows = (state.backtestData.symbols || []).filter((r) => {
    if (state.btFilter === "ALL") return true;
    return r.asset_class === state.btFilter;
  });

  tbody.innerHTML = rows.map((r) => {
    const gc = r.gate_counts || {};
    const trailCls = Number(r.single_trail_ret_pct) > 0 ? "text-emerald-400" : (Number(r.single_trail_ret_pct) < 0 ? "text-rose-400" : "text-slate-400");
    const bhCls = Number(r.bh_ret_pct) >= 0 ? "text-slate-300" : "text-rose-400";
    const gateNote = r.note
      ? r.note
      : `BUYs: ${gc.buy_signals ?? 0} · Bear Blocks: ${gc.bear_trend_blocks ?? 0} · Chop Blocks: ${gc.chop_blocks ?? 0}`;

    return `
      <tr class="hover:bg-slate-900/60">
        <td class="py-2 pr-2 font-bold text-white">${escHtml(r.symbol)} <span class="text-[10px] font-sans text-slate-400 block">${escHtml(r.name)}</span></td>
        <td class="py-2 px-2 text-slate-300">${escHtml(r.asset_class)} · ${escHtml(r.tf)}</td>
        <td class="py-2 px-2 text-right text-slate-200">${r.trades}</td>
        <td class="py-2 px-2 text-right text-slate-300">${Number(r.win_rate_pct).toFixed(1)}%</td>
        <td class="py-2 px-2 text-right text-slate-400">${Number(r.avg_hold_days).toFixed(1)}d</td>
        <td class="py-2 px-2 text-right font-bold ${trailCls}">${fmtPct(r.single_trail_ret_pct)}</td>
        <td class="py-2 px-2 text-right text-slate-300">${fmtPct(r.hybrid_ret_pct)}</td>
        <td class="py-2 px-2 text-right text-slate-400">${fmtPct(r.static_ret_pct)}</td>
        <td class="py-2 px-2 text-right ${bhCls}">${fmtPct(r.bh_ret_pct)}</td>
        <td class="py-2 pl-2 font-sans text-[11px] text-slate-400">${escHtml(gateNote)}</td>
      </tr>
    `;
  }).join("");
}

// ─────────────────────────────────────────────────────────────────────────────
// Bootstrap Event Listeners
// ─────────────────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.querySelectorAll(".sig-class-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.sigAssetClass = btn.dataset.ac;
      document.querySelectorAll(".sig-class-btn").forEach((b) => b.classList.toggle("active", b === btn));
      loadSignalsFeed(false);
    });
  });

  document.querySelectorAll(".sig-side-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.sigSideFilter = btn.dataset.sf;
      document.querySelectorAll(".sig-side-btn").forEach((b) => b.classList.toggle("active", b === btn));
      loadSignalsFeed(false);
    });
  });

  document.querySelectorAll(".chart-tf-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.chartTimeframe = btn.dataset.tf;
      document.querySelectorAll(".chart-tf-btn").forEach((b) => b.classList.toggle("active", b === btn));
      loadSymbolChart(state.activeSymbol);
    });
  });

  document.querySelectorAll(".bt-filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.btFilter = btn.dataset.bt;
      document.querySelectorAll(".bt-filter-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderBacktestSymbols();
    });
  });

  // Initial load on Tab 1: Signals & Chart
  loadSignalsFeed(false);

  // Periodic 60s silent background refresh matching autonomous bot loop
  setInterval(() => {
    if (state.activeTab === "signals") {
      loadSignalsFeed(false);
    } else if (state.activeTab === "simulation") {
      loadSimulationPortfolio();
    }
  }, 60000);
});
