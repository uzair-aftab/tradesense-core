/**
 * TradeSense v7 — Client Application Logic
 * TradingView Lightweight Charts v4 Integration, 0ms Local Controls, Fast JSON APIs
 */

let chart = null;
let candleSeries = null;
let lineSeries = null;
let volumeSeries = null;
let ema9Series = null;
let ema21Series = null;
let vwapSeries = null;
let bbUpperSeries = null;
let bbLowerSeries = null;
let forecastSeries = null;

let currentWorkspaceData = null;
let rawBars = [];
let currentChartMode = 'candles';
let isChartInitialized = false;
let workspaceLoaded = false;
let cachedScannerOpps = [];
let activeScannerCat = 'ALL';
let cachedSignalsFeed = [];
let activeSignalClass = 'ALL';
let activeSignalSide = 'ALL';
let activeTrailingMode = 'SINGLE_LOT_TRAIL';
let orderPriceLines = [];
let showOrderLines = true;

// ─────────────────────────────────────────────────────────────────────────────
// 1. Chart Initialization & 0ms Local Toolbar Controls
// ─────────────────────────────────────────────────────────────────────────────
function initChart() {
  const container = document.getElementById('chart-container');
  if (!container || isChartInitialized) return;

  const width = container.clientWidth || 800;
  const height = container.clientHeight || 440;

  chart = LightweightCharts.createChart(container, {
    width: width,
    height: height,
    layout: {
      background: { type: 'solid', color: '#020617' },
      textColor: '#94a3b8',
      fontSize: 11,
      fontFamily: 'JetBrains Mono, monospace',
    },
    grid: {
      vertLines: { color: 'rgba(30, 41, 59, 0.5)' },
      horzLines: { color: 'rgba(30, 41, 59, 0.5)' },
    },
    crosshair: {
      mode: LightweightCharts.CrosshairMode.Normal,
      vertLine: { color: '#38bdf8', width: 1, style: 3, labelBackgroundColor: '#0f172a' },
      horzLine: { color: '#38bdf8', width: 1, style: 3, labelBackgroundColor: '#0f172a' },
    },
    rightPriceScale: {
      borderColor: '#1e293b',
      scaleMargins: { top: 0.1, bottom: 0.2 },
    },
    timeScale: {
      borderColor: '#1e293b',
      timeVisible: true,
      secondsVisible: false,
    },
  });

  // Candle Series
  candleSeries = chart.addCandlestickSeries({
    upColor: '#10b981',
    downColor: '#f43f5e',
    borderVisible: false,
    wickUpColor: '#10b981',
    wickDownColor: '#f43f5e',
  });

  // Line Series (hidden by default)
  lineSeries = chart.addLineSeries({
    color: '#38bdf8',
    lineWidth: 2,
    visible: false,
  });

  // Volume Series
  volumeSeries = chart.addHistogramSeries({
    color: '#334155',
    priceFormat: { type: 'volume' },
    priceScaleId: '',
    scaleMargins: { top: 0.82, bottom: 0 },
  });

  // Overlays
  ema9Series = chart.addLineSeries({ color: '#38bdf8', lineWidth: 1.5, title: 'EMA 9' });
  ema21Series = chart.addLineSeries({ color: '#fbbf24', lineWidth: 1.5, title: 'EMA 21' });
  vwapSeries = chart.addLineSeries({ color: '#a855f7', lineWidth: 1.5, title: 'VWAP' });
  bbUpperSeries = chart.addLineSeries({ color: 'rgba(148, 163, 184, 0.4)', lineWidth: 1, lineStyle: 2, title: 'BB Upper' });
  bbLowerSeries = chart.addLineSeries({ color: 'rgba(148, 163, 184, 0.4)', lineWidth: 1, lineStyle: 2, title: 'BB Lower' });

  // Forecast Path Series
  forecastSeries = chart.addLineSeries({
    color: '#38bdf8',
    lineWidth: 2,
    lineStyle: 3,
    title: 'P50 Forecast Path',
  });

  // Crosshair move handler
  chart.subscribeCrosshairMove(param => {
    if (!param || !param.time || !param.seriesPrices) {
      return;
    }
    const ohlc = param.seriesPrices.get(candleSeries) || param.seriesPrices.get(lineSeries);
    const vol = param.seriesPrices.get(volumeSeries);
    if (ohlc) {
      document.getElementById('legend-o').innerText = ohlc.open !== undefined ? '$' + formatNumber(ohlc.open) : '—';
      document.getElementById('legend-h').innerText = ohlc.high !== undefined ? '$' + formatNumber(ohlc.high) : '—';
      document.getElementById('legend-l').innerText = ohlc.low !== undefined ? '$' + formatNumber(ohlc.low) : '—';
      document.getElementById('legend-c').innerText = ohlc.close !== undefined ? '$' + formatNumber(ohlc.close) : '$' + formatNumber(ohlc);
    }
    if (vol !== undefined) {
      document.getElementById('legend-v').innerText = formatCompact(vol);
    }
  });

  // Resize listener
  window.addEventListener('resize', () => {
    if (chart && container) {
      chart.applyOptions({ width: container.clientWidth });
    }
  });

  isChartInitialized = true;
}

// 0ms Client-Side Zoom Controls
function chartZoomIn() {
  if (!chart) return;
  const range = chart.timeScale().getVisibleLogicalRange();
  if (!range) return;
  const bars = range.to - range.from;
  const newBars = Math.max(10, bars * 0.7);
  const center = (range.from + range.to) / 2;
  chart.timeScale().setVisibleLogicalRange({
    from: center - newBars / 2,
    to: center + newBars / 2,
  });
}

function chartZoomOut() {
  if (!chart) return;
  const range = chart.timeScale().getVisibleLogicalRange();
  if (!range) return;
  const bars = range.to - range.from;
  const newBars = bars * 1.35;
  const center = (range.from + range.to) / 2;
  chart.timeScale().setVisibleLogicalRange({
    from: center - newBars / 2,
    to: center + newBars / 2,
  });
}

function chartResetZoom() {
  if (!chart) return;
  chart.timeScale().fitContent();
}

// 0ms Logical Range Windows
function setWindowBars(count) {
  if (!chart || !rawBars.length) return;
  if (count === 'all') {
    chart.timeScale().fitContent();
    return;
  }
  const n = parseInt(count, 10);
  const total = rawBars.length;
  chart.timeScale().setVisibleLogicalRange({
    from: Math.max(0, total - n),
    to: total,
  });
}

// 0ms Chart Style Switcher
function changeChartStyle(mode) {
  currentChartMode = mode;
  if (!chart || !candleSeries || !lineSeries) return;

  if (mode === 'line') {
    candleSeries.applyOptions({ visible: false });
    lineSeries.applyOptions({ visible: true });
    lineSeries.setData(rawBars.map(b => ({ time: b.time, value: b.close })));
  } else if (mode === 'heikin_ashi') {
    candleSeries.applyOptions({ visible: true });
    lineSeries.applyOptions({ visible: false });
    const haBars = computeHeikinAshi(rawBars);
    candleSeries.setData(haBars);
  } else {
    // Standard Candles
    candleSeries.applyOptions({ visible: true });
    lineSeries.applyOptions({ visible: false });
    candleSeries.setData(rawBars);
  }
}

function computeHeikinAshi(bars) {
  if (!bars.length) return [];
  const ha = [];
  let prevHaOpen = bars[0].open;
  let prevHaClose = bars[0].close;

  for (let i = 0; i < bars.length; i++) {
    const b = bars[i];
    const haClose = (b.open + b.high + b.low + b.close) / 4;
    const haOpen = i === 0 ? (b.open + b.close) / 2 : (prevHaOpen + prevHaClose) / 2;
    const haHigh = Math.max(b.high, haOpen, haClose);
    const haLow = Math.min(b.low, haOpen, haClose);

    ha.push({ time: b.time, open: haOpen, high: haHigh, low: haLow, close: haClose });
    prevHaOpen = haOpen;
    prevHaClose = haClose;
  }
  return ha;
}

function renderOrderPriceLines(sig, openPos) {
  if (!candleSeries) return;
  orderPriceLines.forEach(line => {
    try { candleSeries.removePriceLine(line); } catch (e) {}
  });
  orderPriceLines = [];
  if (!showOrderLines) return;

  const entryPx = openPos ? Number(openPos.entry_price) : (sig ? Number(sig.entry_price) : 0);
  const stopPx = openPos ? Number(openPos.active_stop_price || openPos.stop_p10) : (sig ? Number(sig.stop_loss) : 0);
  const tp1Px = openPos ? Number(openPos.tp1_price || openPos.target_p90) : (sig ? Number(sig.tp1_price) : 0);
  const tp2Px = openPos ? Number(openPos.tp2_price || openPos.target_p90) : (sig ? Number(sig.tp2_price) : 0);
  const bePx = sig ? Number(sig.breakeven_trigger) : (entryPx > 0 && stopPx > 0 ? (entryPx + Math.max(entryPx - stopPx, entryPx * 0.005)) : 0);

  const defs = [
    { price: entryPx, color: '#e2e8f0', lineStyle: 0, title: 'Entry' },
    { price: stopPx, color: '#f43f5e', lineStyle: 2, title: openPos ? `Trail SL (${openPos.trailing_stage || 'INITIAL'})` : 'Initial SL' },
    { price: bePx, color: '#fbbf24', lineStyle: 3, title: 'BE Lock (+1R)' },
    { price: tp1Px, color: '#10b981', lineStyle: 0, title: 'TP1 (Trail Arm)' },
    { price: tp2Px, color: '#38bdf8', lineStyle: 2, title: 'TP2 (Runner)' },
  ];
  defs.forEach(d => {
    if (d.price && d.price > 0) {
      orderPriceLines.push(candleSeries.createPriceLine({
        price: d.price,
        color: d.color,
        lineWidth: 1,
        lineStyle: d.lineStyle,
        axisLabelVisible: true,
        title: d.title,
      }));
    }
  });
}

// 0ms Overlay Visibility Toggles
function toggleOverlay(overlay, isVisible) {
  if (!chart) return;
  if (overlay === 'ema') {
    ema9Series.applyOptions({ visible: isVisible });
    ema21Series.applyOptions({ visible: isVisible });
  } else if (overlay === 'vwap') {
    vwapSeries.applyOptions({ visible: isVisible });
  } else if (overlay === 'bb') {
    bbUpperSeries.applyOptions({ visible: isVisible });
    bbLowerSeries.applyOptions({ visible: isVisible });
  } else if (overlay === 'cone') {
    forecastSeries.applyOptions({ visible: isVisible });
  } else if (overlay === 'orders') {
    showOrderLines = isVisible;
    renderOrderPriceLines(
      currentWorkspaceData ? currentWorkspaceData.trade_signal : null,
      currentWorkspaceData && currentWorkspaceData.virtual_bot ? currentWorkspaceData.virtual_bot.active_position : null
    );
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. Workspace Data Fetching & UI State Synchronization
// ─────────────────────────────────────────────────────────────────────────────
async function loadWorkspace(forceRetrain = false) {
  try {
    initChart();
    const btn = document.getElementById('btn-refresh-all');
    if (btn) btn.classList.add('animate-spin');

    const params = new URLSearchParams({
      retrain: forceRetrain ? 'true' : 'false',
    });

    const resp = await fetch(`/api/workspace?${params.toString()}`);
    if (resp.status === 401) {
      window.location.replace('/login');
      return;
    }
    const data = await resp.json();
    currentWorkspaceData = data;
    window.currentWorkspaceData = data;

    renderWorkspace(data);

    const activeTab = document.querySelector('.tab-btn.active');
    if (activeTab && activeTab.dataset.tab === 'model-lab') {
      const activeSym = data.asset ? data.asset.symbol : 'BTC-USD';
      const symEl = document.getElementById('benchmark-active-symbol');
      if (symEl) symEl.innerText = activeSym;
      renderDenoisingAudit(data.denoising_audit || {}, data.regime || {});
      renderBenchmarkTable(data.model_results || data.all_model_results || []);
    }

    if (btn) btn.classList.remove('animate-spin');
  } catch (err) {
    console.error('Workspace load error:', err);
    showToast('Failed to load workspace data: ' + err.message);
  }
}

function renderWorkspace(d) {
  workspaceLoaded = true;
  const asset = d.asset;
  const execAsset = d.exec_asset;
  const quote = d.quote;
  const consensus = d.consensus;
  const ticket = d.order_ticket;
  const bot = d.virtual_bot;
  const dispCurr = d.display_currency || 'USD';

  // Header badges & clocks
  document.getElementById('header-market-clock').innerText = d.market_clock.toronto_time + ' · ' + (d.market_clock.is_open ? '🟢 Open' : '🔴 Closed');
  document.getElementById('active-asset-category').innerText = asset.category.replace('_', ' ');
  document.getElementById('asset-search-input').value = asset.symbol;
  document.getElementById('stat-symbol').innerText = asset.symbol;
  document.getElementById('stat-price').innerText = '$' + formatNumber(quote.price) + ' ' + dispCurr;
  
  const chgEl = document.getElementById('stat-change');
  chgEl.innerText = (quote.change_pct >= 0 ? '+' : '') + quote.change_pct.toFixed(2) + '%';
  chgEl.className = 'font-mono font-semibold ' + (quote.change_pct >= 0 ? 'text-emerald-400' : 'text-rose-400');
  document.getElementById('stat-market-session').innerText = d.market_clock.msg;

  // Consensus Stat (Regime + OOS Skill Gated)
  const dirEl = document.getElementById('stat-consensus-dir');
  const dirColor = consensus.direction === 'BULLISH' ? 'text-emerald-400' : (consensus.direction === 'BEARISH' ? 'text-rose-400' : 'text-amber-400');
  dirEl.innerHTML = `<span class="${dirColor}">${consensus.direction} (${consensus.exp_return_pct >= 0 ? '+' : ''}${consensus.exp_return_pct.toFixed(2)}%)</span>`;
  document.getElementById('stat-consensus-p50').innerText = '$' + formatNumber(consensus.p50) + ' ' + dispCurr;
  document.getElementById('stat-consensus-p10').innerText = '$' + formatNumber(consensus.p10);
  document.getElementById('stat-consensus-p90').innerText = '$' + formatNumber(consensus.p90);
  document.getElementById('stat-horizon').innerText = d.profile.horizon_bars + 'B';
  const regBadgeEl = document.getElementById('stat-consensus-regime');
  if (regBadgeEl && d.regime && d.regime.regime) {
    regBadgeEl.innerText = d.regime.regime.replace('_', ' ');
  }
  const dirReasonEl = document.getElementById('stat-consensus-reason');
  if (dirReasonEl) {
    dirReasonEl.innerText = consensus.direction_reason || 'Causal denoising + OOS skill gate active';
  }
  renderDenoisingAudit(d.denoising_audit || {}, d.regime || {});

  // Pair Proof-of-Edge Stat
  const eff = bot.efficiency_summary;
  const edgeEl = document.getElementById('stat-edge-badge');
  edgeEl.innerHTML = `<span class="px-2 py-0.5 rounded ${eff.readiness_state === 'PROVEN_EDGE' ? 'bg-emerald-950/80 text-emerald-300 border border-emerald-800' : (eff.readiness_state === 'CALIBRATING' ? 'bg-amber-950/80 text-amber-300 border border-amber-800' : 'bg-rose-950/80 text-rose-300 border border-rose-800')} text-xs font-bold">${eff.readiness_badge}</span>`;
  document.getElementById('stat-edge-winrate').innerText = eff.win_rate_pct.toFixed(1) + '% Win';
  document.getElementById('stat-edge-pf').innerText = eff.profit_factor.toFixed(2);
  document.getElementById('stat-edge-net').innerText = (eff.net_return_pct >= 0 ? '+' : '') + eff.net_return_pct.toFixed(1) + '%';

  // User Equity Stat
  const activeTabBtn = document.querySelector('.tab-btn.active');
  if (!activeTabBtn || activeTabBtn.dataset.tab !== 'predictions') {
    document.getElementById('user-badge-equity').innerText = '$' + formatNumber(bot.total_equity_cad);
    const modeEl = document.getElementById('user-badge-equity-mode');
    if (modeEl) modeEl.innerText = 'USD Swing';
  }
  document.getElementById('stat-equity-cad').innerText = '$' + formatNumber(bot.total_equity_cad) + ' USD';
  document.getElementById('stat-cash-cad').innerText = '$' + formatNumber(bot.virtual_cash_cad);
  document.getElementById('stat-user-name').innerText = d.profile.display_name;

  const botBtn = document.getElementById('btn-toggle-bot-armed');
  if (bot.is_armed) {
    botBtn.className = 'px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold transition shadow-sm';
    botBtn.innerText = 'Armed ●';
    document.getElementById('stat-bot-active-badge').innerText = 'Armed ●';
    document.getElementById('stat-bot-active-badge').className = 'text-emerald-400 font-semibold';
  } else {
    botBtn.className = 'px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-bold transition border border-slate-700';
    botBtn.innerText = 'Paused';
    document.getElementById('stat-bot-active-badge').innerText = 'Paused';
    document.getElementById('stat-bot-active-badge').className = 'text-slate-500 font-semibold';
  }

  // Populate Chart Data
  rawBars = d.bars || [];
  if (candleSeries && rawBars.length) {
    changeChartStyle(currentChartMode);

    // Volume histogram
    const vols = rawBars.map(b => ({
      time: b.time,
      value: b.volume || 1000,
      color: b.close >= b.open ? 'rgba(16, 185, 129, 0.35)' : 'rgba(244, 63, 94, 0.35)',
    }));
    volumeSeries.setData(vols);

    // EMA overlays
    if (d.indicators) {
      if (d.indicators.ema9) ema9Series.setData(d.indicators.ema9);
      if (d.indicators.ema21) ema21Series.setData(d.indicators.ema21);
      if (d.indicators.vwap) vwapSeries.setData(d.indicators.vwap);
      if (d.indicators.bb_upper) bbUpperSeries.setData(d.indicators.bb_upper);
      if (d.indicators.bb_lower) bbLowerSeries.setData(d.indicators.bb_lower);
    }

    // Forecast Path Line
    if (d.forecast_cone && d.forecast_cone.path) {
      forecastSeries.setData(d.forecast_cone.path);
    }

    // Trade Markers
    if (eff.chart_markers && eff.chart_markers.length) {
      candleSeries.setMarkers(eff.chart_markers);
    }

    renderOrderPriceLines(d.trade_signal || null, bot.active_position || null);

    // Default view: last 120 bars
    setWindowBars(120);
  }

  // Active Ensemble Weights Bar
  const weightsBar = document.getElementById('ensemble-weights-bar');
  if (weightsBar) {
    weightsBar.innerHTML = '';
    const mResults = d.model_results || d.all_model_results || [];
    mResults.forEach(m => {
      if (m.is_active || m.weight_pct > 0) {
        const chip = document.createElement('div');
        chip.className = 'px-2 py-1 rounded bg-slate-900 border border-slate-800 flex items-center gap-1.5 font-mono';
        chip.innerHTML = `
          <span class="text-slate-300 font-semibold">${m.short_label}</span>
          <span class="text-sky-400 font-bold">${m.weight_pct}%</span>
        `;
        weightsBar.appendChild(chip);
      }
    });
  }

  // Top Feature Drivers
  const driversBar = document.getElementById('feature-drivers-bar');
  driversBar.innerHTML = '';
  (d.feature_importance || []).slice(0, 4).forEach(f => {
    const box = document.createElement('div');
    box.className = 'p-2 rounded bg-slate-950 border border-slate-800 font-mono';
    box.innerHTML = `
      <span class="text-slate-500 block text-[10px] truncate">${f.label}</span>
      <span class="text-sky-300 font-bold text-xs">${f.importance_pct}%</span>
    `;
    driversBar.appendChild(box);
  });

  // Render Virtual Position Box & All Open Swing Positions
  const vBox = document.getElementById('virtual-position-box');
  const pos = bot.active_position;
  if (pos) {
    const unPnl = pos.unrealized_pnl_cad;
    const unPct = pos.unrealized_pnl_pct;
    const pnlClass = unPnl >= 0 ? 'text-emerald-400' : 'text-rose-400';
    const stageTxt = String(pos.trailing_stage || 'INITIAL').replace(/_/g, ' ');
    vBox.innerHTML = `
      <div class="flex items-center justify-between pb-1.5 border-b border-slate-800">
        <div>
          <span class="font-bold text-white">${pos.ticker}</span>
          <span class="text-slate-500 text-[10px] ml-1">${pos.quantity.toFixed(4)} Units</span>
        </div>
        <span class="font-bold font-mono ${pnlClass}">${unPnl >= 0 ? '+' : ''}$${formatNumber(unPnl)} USD (${unPct >= 0 ? '+' : ''}${unPct.toFixed(2)}%)</span>
      </div>
      <div class="grid grid-cols-2 gap-2 text-[11px] font-mono text-slate-400 pt-1">
        <div>Entry: <strong class="text-slate-200">$${formatNumber(pos.entry_price)}</strong></div>
        <div>Mark / Peak: <strong class="text-slate-200">$${formatNumber(pos.current_price)}</strong> <span class="text-sky-400">/ $${formatNumber(pos.peak_price || pos.current_price)}</span></div>
        <div>Trail SL: <strong class="text-rose-400">$${formatNumber(pos.active_stop_price || pos.stop_p10)}</strong></div>
        <div>TP1 / TP2: <strong class="text-emerald-400">$${formatNumber(pos.tp1_price || pos.target_p90)}</strong> <span class="text-sky-400">/ $${formatNumber(pos.tp2_price || pos.target_p90)}</span></div>
      </div>
      <div class="pt-2 flex items-center justify-between gap-2">
        <span class="text-[10px] px-1.5 py-0.5 rounded bg-sky-950 text-sky-300 border border-sky-800 truncate">${stageTxt} · ${(pos.trailing_mode || 'SINGLE_LOT_TRAIL') === 'HYBRID_SCALE_OUT' ? '50% Runner' : '100% Trail'}</span>
        <button type="button" onclick="closeVirtualPosition('${pos.ticker}')" class="px-2.5 py-1 rounded bg-rose-950 hover:bg-rose-900 border border-rose-800 text-rose-300 text-xs font-semibold shrink-0">
          Close
        </button>
      </div>
    `;
  } else {
    vBox.innerHTML = `
      <div class="text-center py-2 text-slate-400">
        <span class="block font-semibold text-slate-300">No Open Position in ${asset.symbol}</span>
        <span class="text-[11px] text-slate-500">Forward simulation scans all 26 symbols every 60s for qualified BUY setups.</span>
      </div>
    `;
  }

  renderSwingBotTelemetry(bot.bot_status || {}, bot.all_open_positions || []);

  // Mini Walk-Forward stats
  document.getElementById('mini-wf-trades').innerText = eff.trades_count + ' Trades';
  document.getElementById('mini-wf-winrate').innerText = eff.win_rate_pct.toFixed(1) + '%';
  document.getElementById('mini-wf-pf').innerText = eff.profit_factor.toFixed(2);
  document.getElementById('mini-wf-fees').innerText = '$' + eff.total_ws_fees_cad.toFixed(2) + ' USD';

  // Render v9 Long-Only Reference Ticket & Signal Meta
  const sig = d.trade_signal || null;
  const sigBadgeEl = document.getElementById('ticket-signal-badge');
  const sigGuidEl = document.getElementById('ticket-signal-guidance');
  const horEl = document.getElementById('ticket-horizon-badge');
  const rrEl = document.getElementById('ticket-rr-tp1');
  const beEl = document.getElementById('ticket-be-price');

  if (sig && sigBadgeEl) {
    const badgeCls = (sig.signal === 'STRONG_BUY' || sig.signal === 'BUY')
      ? 'bg-emerald-950 text-emerald-300 border border-emerald-700'
      : (sig.signal === 'SELL' ? 'bg-rose-950 text-rose-300 border border-rose-700' : 'bg-slate-800 text-slate-300 border border-slate-700');
    sigBadgeEl.className = `px-2 py-0.5 rounded font-bold text-[10px] ${badgeCls}`;
    sigBadgeEl.innerText = sig.signal.replace('_', ' ');
    if (sigGuidEl) {
      sigGuidEl.innerText = sig.spot_guidance === 'BUY_LONG'
        ? `Long-only entry · ${sig.regime.replace('_', ' ')}`
        : (sig.spot_guidance === 'SELL_EXIT_LONG'
          ? 'Close open long position (Bear / Exhaustion)'
          : (sig.spot_guidance === 'SELL_BIAS_STAY_CASH' ? 'Bearish / Overbought — stay in cash (no shorting)' : (sig.earnings_warning || 'Await clearer confluence')));
    }
    if (horEl) horEl.innerText = `Horizon: ${sig.timeframe} · ${sig.horizon_label}`;
    if (rrEl) rrEl.innerText = `${Number(sig.rr_tp1).toFixed(2)}:1`;
    if (beEl) beEl.innerText = '$' + formatNumber(sig.breakeven_trigger);
  }

  const proxyCheckbox = document.getElementById('proxy-route-checkbox');
  proxyCheckbox.checked = d.profile.use_proxy_route;
  if (asset.alt_cad_proxy) {
    document.getElementById('proxy-route-banner').classList.remove('hidden');
    document.getElementById('proxy-switch-label').innerText = `Optional WS TFSA Proxy: ${asset.alt_cad_proxy}`;
    document.getElementById('proxy-savings-text').innerText = ticket.proxy_cad_note
      ? `${ticket.proxy_cad_note} · ${ticket.proxy_savings_badge || ''}`
      : (ticket.proxy_savings_badge || 'Optional low-fee Canadian ETF route');
  } else {
    document.getElementById('proxy-route-banner').classList.add('hidden');
  }

  document.getElementById('ticket-ws-tier-badge').innerText = `WS ${d.profile.ws_tier} (${ticket.fee_estimate.badge_text})`;
  document.getElementById('copy-entry-price').innerText = '$' + formatNumber(sig ? sig.entry_price : ticket.limit_entry);
  document.getElementById('copy-tp-price').innerText = '$' + formatNumber(sig ? sig.tp1_price : ticket.take_profit_p90);
  const tp2El = document.getElementById('copy-tp2-price');
  if (tp2El) tp2El.innerText = '$' + formatNumber(sig ? sig.tp2_price : ticket.take_profit_p90);
  document.getElementById('copy-sl-price').innerText = '$' + formatNumber(sig ? sig.stop_loss : ticket.stop_loss_p10);
  document.getElementById('ticket-shares-count').innerText = ticket.recommended_shares.toFixed(4);
  document.getElementById('ticket-exec-unit').innerText = ticket.exec_symbol;
  document.getElementById('kelly-calc-text').innerText = '$' + formatNumber(ticket.quarter_kelly_cad);
  document.getElementById('btn-paper-alloc').innerText = document.getElementById('ticket-capital-cad').value;
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. User Actions & Interactive Handlers
// ─────────────────────────────────────────────────────────────────────────────
function copyToClipboard(text, label) {
  const clean = text.replace('$', '').trim();
  navigator.clipboard.writeText(clean).then(() => {
    showToast(`Copied ${label} (${clean}) to clipboard`);
  }).catch(() => {
    showToast(`Copied ${clean}`);
  });
}

function showToast(msg) {
  const t = document.getElementById('toast');
  document.getElementById('toast-text').innerText = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2800);
}

function formatNumber(val) {
  if (val === null || val === undefined || isNaN(val)) return '—';
  const num = Number(val);
  if (num === 0) return '0.00';
  if (Math.abs(num) >= 1000) {
    return num.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  } else if (Math.abs(num) >= 1) {
    return num.toFixed(2);
  } else {
    return num.toFixed(4);
  }
}

function formatCompact(num) {
  if (num >= 1e9) return (num / 1e9).toFixed(2) + 'B';
  if (num >= 1e6) return (num / 1e6).toFixed(2) + 'M';
  if (num >= 1e3) return (num / 1e3).toFixed(1) + 'K';
  return num.toString();
}

async function refreshCurrentWorkspace() {
  const activeTab = document.querySelector('.tab-btn.active');
  if (activeTab && activeTab.dataset.tab === 'predictions' && typeof window.initPredictionsTab === 'function') {
    await window.initPredictionsTab();
    return;
  }
  await loadWorkspace(false);
  if (activeTab && activeTab.dataset.tab === 'terminal') {
    await loadSignalsFeed(true);
  }
}

async function retrainAllModels() {
  showToast('Retraining all 8 models on GPU...');
  await loadWorkspace(true);
  showToast('8-Model Zoo Retrained & Calibrated');
}

async function applyQuarterKelly() {
  if (!currentWorkspaceData) return;
  const kellyCad = currentWorkspaceData.order_ticket.quarter_kelly_cad;
  document.getElementById('ticket-capital-cad').value = Math.max(100, Math.round(kellyCad));
  recalculateTicket();
}

function recalculateTicket() {
  if (!currentWorkspaceData) return;
  const alloc = parseFloat(document.getElementById('ticket-capital-cad').value) || 500;
  document.getElementById('btn-paper-alloc').innerText = Math.round(alloc);
  const execPrice = currentWorkspaceData.order_ticket.exec_price || 1.0;
  const shares = alloc / execPrice;
  document.getElementById('ticket-shares-count').innerText = shares.toFixed(4);
}

async function toggleProxyRoute(isChecked) {
  try {
    await fetch('/api/preferences', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ use_proxy_route: isChecked }),
    });
    showToast(isChecked ? 'WS TFSA CAD Proxy Routing Enabled' : 'USD Direct Pricing Enabled');
    loadWorkspace(false);
  } catch (err) {
    showToast('Failed to update proxy preference');
  }
}

async function toggleBotArmed() {
  try {
    const isCurrentlyArmed = currentWorkspaceData ? currentWorkspaceData.virtual_bot.is_armed : true;
    const resp = await fetch('/api/bot/arm', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ is_armed: !isCurrentlyArmed }),
    });
    const res = await resp.json();
    showToast(res.is_armed ? 'Paper Swing Bot Armed & Active' : 'Paper Swing Bot Paused');
    loadWorkspace(false);
  } catch (err) {
    showToast('Error toggling bot status');
  }
}

async function submitPaperBuy() {
  const alloc = parseFloat(document.getElementById('ticket-capital-cad').value) || 500;
  const sym = currentWorkspaceData ? currentWorkspaceData.asset.symbol : 'BTC-USD';
  const useProxy = document.getElementById('proxy-route-checkbox').checked;

  try {
    const resp = await fetch('/api/bot/paper-buy', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbol: sym, capital_cad: alloc, use_proxy: useProxy }),
    });
    const res = await resp.json();
    if (res.status === 'SUCCESS') {
      showToast(res.message);
      loadWorkspace(false);
    } else {
      showToast('Error: ' + res.message);
    }
  } catch (err) {
    showToast('Failed to execute paper buy: ' + err.message);
  }
}

async function closeVirtualPosition(ticker) {
  try {
    const resp = await fetch('/api/bot/paper-close', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ticker: ticker }),
    });
    const res = await resp.json();
    if (res.status === 'SUCCESS') {
      showToast(res.message);
      loadWorkspace(false);
    } else {
      showToast('Error closing position');
    }
  } catch (err) {
    showToast('Error: ' + err.message);
  }
}

async function resetVirtualWallet() {
  if (!confirm('Reset virtual Swing Sandbox wallet back to $10,000.00 USD?')) return;
  try {
    const resp = await fetch('/api/bot/reset-wallet', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ starting_cad: 10000.0 }),
    });
    const res = await resp.json();
    showToast('Virtual Swing wallet reset to $10,000 USD');
    loadWorkspace(false);
  } catch (err) {
    showToast('Reset failed');
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// 4. Tab 2: v9 Signals Board, Alpha Scanner & Swing Bot Simulation
// ─────────────────────────────────────────────────────────────────────────────
function renderSwingBotTelemetry(botStatus, openPositions) {
  const hbEl = document.getElementById('swing-bot-heartbeat-text');
  if (hbEl) {
    if (botStatus && botStatus.last_cycle_ts) {
      const tStr = new Date(botStatus.last_cycle_ts).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
      hbEl.innerText = `Heartbeat ${tStr} · Cycle #${botStatus.cycles_completed || 0} · ${(openPositions || []).length}/6 Slots`;
    } else {
      hbEl.innerText = `60s Forward Runner · ${(openPositions || []).length}/6 Open Slots`;
    }
  }

  const allBox = document.getElementById('swing-all-open-box');
  if (allBox) {
    const list = openPositions || [];
    if (!list.length) {
      allBox.innerHTML = '';
    } else {
      allBox.innerHTML = `<div class="text-[10px] uppercase font-semibold text-slate-500 pt-1">All Open Forward Sim Positions (${list.length})</div>` + list.map(p => {
        const uPnl = Number(p.unrealized_pnl_usd || 0);
        const uCls = uPnl >= 0 ? 'text-emerald-400' : 'text-rose-400';
        const stg = String(p.trailing_stage || 'INITIAL').replace('TRAILING_PROFIT_', 'TRAIL_');
        return `
          <div class="p-2 rounded bg-slate-950/90 border border-slate-800 flex items-center justify-between gap-2 font-mono">
            <div class="min-w-0">
              <span class="font-bold text-white cursor-pointer hover:text-sky-400" onclick="selectSymbol('${p.ticker}')">${p.ticker}</span>
              <span class="text-[9px] ml-1 px-1 py-0.5 rounded bg-slate-800 text-sky-300">${stg}</span>
              <div class="text-[10px] text-slate-500">SL $${formatNumber(p.active_stop_price)} · TP1 $${formatNumber(p.tp1_price)}</div>
            </div>
            <div class="text-right shrink-0">
              <div class="font-bold ${uCls}">${uPnl >= 0 ? '+' : ''}$${formatNumber(uPnl)} (${Number(p.unrealized_pnl_pct || 0).toFixed(1)}%)</div>
              <button type="button" onclick="closeVirtualPosition('${p.ticker}')" class="text-[10px] text-rose-400 hover:text-rose-300 underline">Close</button>
            </div>
          </div>
        `;
      }).join('');
    }
  }

  const actEl = document.getElementById('swing-bot-activity-list');
  if (actEl) {
    const acts = (botStatus && botStatus.recent_activity) || [];
    if (acts.length) {
      actEl.innerHTML = acts.slice(0, 6).map(a =>
        `<div><span class="text-slate-500">${a.timestamp || ''}</span> <span class="text-sky-400">[${a.action}]</span> <span class="text-slate-300">${a.details}</span></div>`
      ).join('');
    }
  }
}

async function runSwingBotCycleNow() {
  const btn = document.getElementById('btn-swing-run-cycle');
  if (btn) { btn.disabled = true; btn.innerText = 'Running...'; }
  try {
    const resp = await fetch('/api/bot/run-cycle', { method: 'POST' });
    const res = await resp.json();
    const cyc = res.cycle || {};
    showToast(`Swing Cycle #${cyc.cycles_completed || 1}: marked ${cyc.marked_positions || 0}, new BUYs ${cyc.auto_buys || 0}`);
    renderSwingBotTelemetry(res.bot_status || {}, res.open_positions || []);
    await Promise.all([loadWorkspace(false), loadSignalsFeed(false)]);
  } catch (err) {
    showToast('Swing bot cycle failed');
  } finally {
    if (btn) { btn.disabled = false; btn.innerText = 'Run Sim Now'; }
  }
}

function onTrailingModeChanged(modeVal) {
  activeTrailingMode = modeVal || 'SINGLE_LOT_TRAIL';
  loadSignalsFeed(false);
}

async function loadSignalsFeed(force = false) {
  const tbody = document.getElementById('signals-table-body');
  const cards = document.getElementById('signals-mobile-cards');
  if (tbody && !cachedSignalsFeed.length) {
    tbody.innerHTML = '<tr><td colspan="9" class="py-5 text-center text-slate-500">Scanning 26 equities &amp; crypto (1D &amp; 4h)...</td></tr>';
  }
  try {
    const params = new URLSearchParams({
      asset_class: 'ALL',
      signal: 'ALL',
      timeframe: 'AUTO',
      trailing_mode: activeTrailingMode,
      force: force ? 'true' : 'false',
    });
    const resp = await fetch(`/api/signals/feed?${params.toString()}`);
    const data = await resp.json();
    cachedSignalsFeed = data.signals || [];
    const cnt = data.summary_counts || {};
    const badgeEl = document.getElementById('signals-count-badges');
    if (badgeEl) {
      badgeEl.innerText = `${cnt.buy || 0} BUY · ${cnt.sell || 0} SELL · ${cnt.wait || 0} WAIT`;
    }
    renderSignalsFeed();
  } catch (err) {
    if (tbody) tbody.innerHTML = '<tr><td colspan="9" class="py-4 text-center text-rose-400">Failed to load signals feed</td></tr>';
    if (cards) cards.innerHTML = '';
  }
}

function renderSignalsFeed() {
  const tbody = document.getElementById('signals-table-body');
  const cards = document.getElementById('signals-mobile-cards');
  if (!tbody && !cards) return;

  const rows = (cachedSignalsFeed || []).filter(s => {
    if (activeSignalClass !== 'ALL' && s.asset_class !== activeSignalClass) return false;
    if (activeSignalSide === 'BUY' && s.signal !== 'BUY' && s.signal !== 'STRONG_BUY') return false;
    if (activeSignalSide === 'SELL' && s.signal !== 'SELL') return false;
    return true;
  });

  if (tbody) tbody.innerHTML = '';
  if (cards) cards.innerHTML = '';

  if (!rows.length) {
    if (tbody) tbody.innerHTML = '<tr><td colspan="9" class="py-4 text-center text-slate-500">No matching signals in this filter</td></tr>';
    if (cards) cards.innerHTML = '<div class="p-3 rounded bg-slate-950 border border-slate-800 text-center text-xs text-slate-500">No matching signals</div>';
    return;
  }

  rows.forEach(s => {
    const isBuy = s.signal === 'BUY' || s.signal === 'STRONG_BUY';
    const isSell = s.signal === 'SELL';
    const sigCls = isBuy
      ? 'bg-emerald-950 text-emerald-300 border border-emerald-700'
      : (isSell ? 'bg-rose-950 text-rose-300 border border-rose-700' : 'bg-slate-800 text-slate-400 border border-slate-700');
    const sigLabel = s.signal === 'SELL'
      ? (s.is_held ? 'SELL EXIT LONG' : 'SELL (STAY CASH)')
      : s.signal.replace('_', ' ');
    const ipoTag = s.is_ipo_fallback ? '<span class="ml-1 px-1 rounded bg-amber-950 text-amber-300 text-[9px]">IPO 1h</span>' : '';
    const trailTxt = s.trailing_profit_mode === 'HYBRID_SCALE_OUT'
      ? `3-Stg SL · 50% TP1 + ATR`
      : `3-Stg SL · 100% Trail (${s.trailing_callback_pct.toFixed(1)}%)`;
    const heldTag = s.is_held ? '<span class="ml-1 px-1 rounded bg-sky-950 text-sky-300 text-[9px]">HELD</span>' : '';

    if (tbody) {
      const tr = document.createElement('tr');
      tr.className = 'hover:bg-slate-900/60 transition';
      tr.innerHTML = `
        <td class="py-2 pr-3">
          <div class="font-bold text-white cursor-pointer hover:text-sky-400" onclick="selectSymbol('${s.symbol}')">${s.symbol}${ipoTag}${heldTag}</div>
          <div class="text-[10px] text-slate-500 font-sans">${s.timeframe} · ${s.horizon_label}</div>
        </td>
        <td class="py-2 px-2">
          <span class="px-1.5 py-0.5 rounded text-[10px] font-bold ${sigCls}">${sigLabel}</span>
          ${s.earnings_warning ? `<div class="text-[9px] text-amber-300 font-sans mt-0.5">Earnings &lt;3d</div>` : ''}
        </td>
        <td class="py-2 px-2 text-right text-slate-200">$${formatNumber(s.entry_price)}</td>
        <td class="py-2 px-2 text-right text-rose-400">$${formatNumber(s.stop_loss)} <span class="text-[10px]">(-${s.stop_loss_pct.toFixed(1)}%)</span></td>
        <td class="py-2 px-2 text-right text-emerald-400">$${formatNumber(s.tp1_price)} <span class="text-[10px]">(+${s.tp1_pct.toFixed(1)}%)</span></td>
        <td class="py-2 px-2 text-right text-sky-400">$${formatNumber(s.tp2_price)} <span class="text-[10px]">(+${s.tp2_pct.toFixed(1)}%)</span></td>
        <td class="py-2 px-2 text-right whitespace-nowrap"><span class="text-slate-200">${s.rr_tp1.toFixed(1)}x</span> / <span class="${s.net_ev_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'}">${s.net_ev_pct >= 0 ? '+' : ''}${s.net_ev_pct.toFixed(1)}%</span></td>
        <td class="py-2 px-3 text-[10px] text-slate-400 font-sans">${trailTxt}</td>
        <td class="py-2 pl-2 text-right whitespace-nowrap space-x-1">
          <button type="button" onclick="selectSymbol('${s.symbol}')" class="px-1.5 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-sky-300 text-[10px]">Chart</button>
          <button type="button" onclick="copySignalRowTicket('${s.symbol}')" class="px-1.5 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 text-[10px]">Copy</button>
          ${isBuy ? `<button type="button" onclick="submitSignalPaperBuy('${s.symbol}')" class="px-1.5 py-0.5 rounded bg-emerald-700 hover:bg-emerald-600 text-white text-[10px] font-bold">Paper Buy</button>` : ''}
        </td>
      `;
      tbody.appendChild(tr);
    }

    if (cards) {
      const card = document.createElement('div');
      card.className = 'p-3 rounded-lg bg-slate-950 border border-slate-800 space-y-2 text-xs';
      card.innerHTML = `
        <div class="flex items-start justify-between gap-2">
          <div>
            <div class="font-bold text-white">${s.symbol} ${ipoTag} ${heldTag}</div>
            <div class="text-[10px] text-slate-400">${s.timeframe} · ${s.horizon_label}</div>
          </div>
          <span class="px-2 py-0.5 rounded text-[10px] font-bold ${sigCls}">${sigLabel}</span>
        </div>
        <div class="grid grid-cols-3 gap-2 font-mono text-[11px] pt-1 border-t border-slate-800/80">
          <div><span class="text-slate-500 block font-sans">Entry</span><span class="text-white font-bold">$${formatNumber(s.entry_price)}</span></div>
          <div><span class="text-slate-500 block font-sans">Trailing SL</span><span class="text-rose-400 font-bold">$${formatNumber(s.stop_loss)}</span></div>
          <div><span class="text-slate-500 block font-sans">TP1 / TP2</span><span class="text-emerald-400 font-bold">$${formatNumber(s.tp1_price)}</span></div>
        </div>
        <div class="flex items-center justify-between gap-2 pt-1">
          <span class="text-[10px] text-slate-400">${trailTxt}</span>
          <div class="flex gap-1.5 shrink-0">
            <button type="button" onclick="copySignalRowTicket('${s.symbol}')" class="px-2 py-1 rounded bg-slate-800 text-slate-200 text-[10px]">Copy</button>
            ${isBuy ? `<button type="button" onclick="submitSignalPaperBuy('${s.symbol}')" class="px-2 py-1 rounded bg-emerald-700 text-white text-[10px] font-bold">Paper Buy</button>` : ''}
          </div>
        </div>
      `;
      cards.appendChild(card);
    }
  });
}

function formatSignalClipboardText(s) {
  if (!s) return '';
  return [
    `TradeSense v9 Long-Only Signal: ${s.symbol} (${s.signal})`,
    `Horizon: ${s.timeframe} · ${s.horizon_label}`,
    `Guidance: ${s.spot_guidance}`,
    `Entry Zone: $${formatNumber(s.entry_zone_low)} - $${formatNumber(s.entry_zone_high)} (Last $${formatNumber(s.entry_price)})`,
    `Initial Trailing SL: $${formatNumber(s.stop_loss)} (-${s.stop_loss_pct.toFixed(2)}%)`,
    `Breakeven Lock (+1R): $${formatNumber(s.breakeven_trigger)}`,
    `TP1 (Arm Trail): $${formatNumber(s.tp1_price)} (+${s.tp1_pct.toFixed(2)}%, ${s.rr_tp1.toFixed(2)}:1 R:R)`,
    `TP2 (Runner Target): $${formatNumber(s.tp2_price)} (+${s.tp2_pct.toFixed(2)}%, ${s.rr_tp2.toFixed(2)}:1 R:R)`,
    `Trailing Rule: ${s.trailing_profit_mode} (Callback ${s.trailing_callback_pct.toFixed(2)}%)`,
  ].join('\n');
}

function copyActiveSignalTicket() {
  const s = currentWorkspaceData && currentWorkspaceData.trade_signal;
  if (!s) return showToast('Load a symbol first');
  navigator.clipboard.writeText(formatSignalClipboardText(s)).then(() => {
    showToast(`Copied full ${s.symbol} signal ticket!`);
  });
}

function copySignalRowTicket(sym) {
  const s = (cachedSignalsFeed || []).find(x => x.symbol === sym);
  if (!s) return;
  navigator.clipboard.writeText(formatSignalClipboardText(s)).then(() => {
    showToast(`Copied ${s.symbol} ticket to clipboard`);
  });
}

async function submitSignalPaperBuy(sym) {
  try {
    const resp = await fetch('/api/bot/paper-signal', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbol: sym, trailing_mode: activeTrailingMode, timeframe: 'AUTO' }),
    });
    const res = await resp.json();
    showToast(res.message || 'Signal executed');
    await Promise.all([loadWorkspace(false), loadSignalsFeed(false)]);
  } catch (err) {
    showToast('Failed to paper-trade signal');
  }
}

async function runAlphaScanner(force = false) {
  const tbody = document.getElementById('scanner-table-body');
  tbody.innerHTML = '<tr><td colspan="6" class="py-4 text-center text-slate-500">Scanning liquid Wealthsimple universe...</td></tr>';

  try {
    const resp = await fetch(`/api/scanner?force=${force ? 'true' : 'false'}`);
    const data = await resp.json();
    cachedScannerOpps = data.opportunities || [];
    renderScannerTable(cachedScannerOpps);
    renderNewsWire(data.news_articles || [], data.news_sentiment || 0.0);
  } catch (err) {
    tbody.innerHTML = '<tr><td colspan="6" class="py-4 text-center text-rose-500">Scanner failed</td></tr>';
  }
}

function renderScannerTable(opps) {
  const tbody = document.getElementById('scanner-table-body');
  tbody.innerHTML = '';
  const filtered = (opps || []).filter(o => {
    if (activeScannerCat === 'ALL') return true;
    if (activeScannerCat === 'CRYPTO') return o.category === 'CRYPTO';
    if (activeScannerCat === 'US') return o.category === 'US_STOCK' || o.category === 'US_ETF';
    if (activeScannerCat === 'TSX') return o.category === 'TSX_STOCK' || o.category === 'CANADIAN_ETF' || o.category === 'NEO_CDR';
    return o.category === activeScannerCat;
  });
  if (!filtered.length) {
    tbody.innerHTML = '<tr><td colspan="6" class="py-4 text-center text-slate-500">No scanner opportunities found</td></tr>';
    return;
  }

  filtered.forEach(o => {
    const tr = document.createElement('tr');
    tr.className = 'hover:bg-slate-900/60 transition';
    const evColor = o.net_ev_pct > 0.5 ? 'text-emerald-400' : (o.net_ev_pct >= 0 ? 'text-slate-300' : 'text-rose-400');
    const actBadge = o.action === 'STRONG_BUY' ? 'bg-emerald-950 text-emerald-300 border border-emerald-800' : (
      o.action === 'TACTICAL_BUY' ? 'bg-sky-950 text-sky-300 border border-sky-800' : 'bg-slate-800 text-slate-400 border border-slate-700'
    );

    tr.innerHTML = `
      <td class="py-2.5">
        <span class="font-bold text-white block">${o.symbol}</span>
        <span class="text-[10px] text-slate-500 font-sans">${o.name}</span>
      </td>
      <td class="py-2.5">
        <span class="text-sky-300 text-[11px]">${o.optimal_route_symbol}</span>
        <span class="text-[9px] text-slate-500 block font-sans">${o.tfsa_status}</span>
      </td>
      <td class="py-2.5 text-right text-slate-200">$${formatNumber(o.current_price)}</td>
      <td class="py-2.5 text-right font-bold ${evColor}">${o.net_ev_pct >= 0 ? '+' : ''}${o.net_ev_pct.toFixed(2)}%</td>
      <td class="py-2.5 text-center">
        <span class="px-1.5 py-0.5 rounded text-[10px] font-semibold ${actBadge}">${o.action.replace('_', ' ')}</span>
      </td>
      <td class="py-2.5 text-right">
        <button
          type="button"
          onclick="selectSymbol('${o.symbol}')"
          class="px-2 py-1 rounded bg-slate-800 hover:bg-sky-500 hover:text-slate-950 text-sky-300 text-[11px] font-semibold transition"
        >
          Open &rarr;
        </button>
      </td>
    `;
    tbody.appendChild(tr);
  } );
}

function renderNewsWire(articles, sentiment) {
  const badge = document.getElementById('news-sentiment-badge');
  badge.innerText = `Sentiment: ${sentiment >= 0 ? '+' : ''}${sentiment.toFixed(2)}`;
  badge.className = `text-[10px] font-mono px-2 py-0.5 rounded ${sentiment > 0.1 ? 'bg-emerald-950 text-emerald-300 border border-emerald-800' : (sentiment < -0.1 ? 'bg-rose-950 text-rose-300 border border-rose-800' : 'bg-slate-800 text-slate-400')}`;

  const list = document.getElementById('news-wire-list');
  list.innerHTML = '';
  if (!articles.length) {
    list.innerHTML = '<div class="text-slate-500 text-center py-2">No breaking headlines recorded</div>';
    return;
  }
  articles.slice(0, 6).forEach(a => {
    const item = document.createElement('a');
    item.href = a.url || '#';
    item.target = '_blank';
    item.className = 'block p-2 rounded bg-slate-950 hover:bg-slate-900 border border-slate-800/80 transition';
    item.innerHTML = `
      <div class="flex items-center justify-between text-[10px] text-slate-500 mb-0.5">
        <span>${a.source || 'Market News'}</span>
        <span class="text-sky-400 uppercase font-semibold">${a.catalyst || 'MARKET'}</span>
      </div>
      <div class="text-slate-200 text-xs font-medium line-clamp-2">${a.title}</div>
    `;
    list.appendChild(item);
  });
}

function renderDenoisingAudit(audit, regime) {
  const mEl = document.getElementById('denoise-method');
  if (mEl && audit && audit.method) {
    mEl.innerText = `${audit.method} (${audit.zero_lookahead ? 'Zero Lookahead Verified' : 'Causal'})`;
  }
  const noiseEl = document.getElementById('denoise-noise-pct');
  if (noiseEl && audit) {
    const pct = Number(audit.noise_reduction_pct || 0).toFixed(1);
    const snr = Number(audit.snr_improvement_db || 0).toFixed(2);
    noiseEl.innerText = `${pct}% (${snr >= 0 ? '+' : ''}${snr} dB)`;
  }
  const spkEl = document.getElementById('denoise-spikes');
  if (spkEl && audit) {
    spkEl.innerText = `${audit.spikes_clipped || 0} / ${audit.embargo_gap_bars || 5}B Gap`;
  }
  const ratioEl = document.getElementById('denoise-overfit-ratio');
  if (ratioEl && audit) {
    ratioEl.innerText = `${Number(audit.overfit_ratio || 1).toFixed(2)}x (${Number(audit.avg_train_mape_pct || 0).toFixed(2)}% -> ${Number(audit.avg_val_mape_pct || 0).toFixed(2)}%)`;
  }
  const oosEl = document.getElementById('denoise-oos-skill');
  if (oosEl && audit) {
    const sk = Number(audit.ensemble_oos_skill_pct || 0);
    oosEl.innerText = `${sk >= 0 ? '+' : ''}${sk.toFixed(1)}% · ${audit.gated_models_count || 0} Gated`;
    oosEl.className = `font-bold ${sk >= 0 ? 'text-emerald-400' : 'text-rose-400'}`;
  }
  const badgeEl = document.getElementById('denoise-overfit-badge');
  if (badgeEl && audit) {
    const st = audit.overfit_status || 'CALIBRATING';
    const regTxt = regime && regime.regime ? ` · ${regime.regime}` : '';
    badgeEl.innerText = `${st}${regTxt}`;
    badgeEl.className = st === 'HEALTHY'
      ? 'text-[10px] font-bold px-2 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-800 font-mono'
      : (st === 'WATCH'
        ? 'text-[10px] font-bold px-2 py-0.5 rounded bg-amber-950 text-amber-300 border border-amber-800 font-mono'
        : 'text-[10px] font-bold px-2 py-0.5 rounded bg-rose-950 text-rose-300 border border-rose-800 font-mono');
  }
}

function renderBenchmarkTable(results) {
  const tbody = document.getElementById('benchmark-table-body');
  if (!tbody) return;
  tbody.innerHTML = '';
  (results || []).forEach(m => {
    const tr = document.createElement('tr');
    tr.className = m.skill_gated ? 'bg-rose-950/15 opacity-75 hover:bg-slate-900/60 transition' : 'hover:bg-slate-900/60 transition';
    const skillColor = m.skill_pct > 0 ? 'text-emerald-400 font-bold' : (m.skill_pct >= -5 ? 'text-slate-300' : 'text-rose-400');
    const ratio = Number(m.overfit_ratio || 1.0);
    const ratioColor = ratio <= 1.8 ? 'text-emerald-400' : (ratio <= 2.6 ? 'text-amber-300' : 'text-rose-400');
    const gatedPill = m.skill_gated ? ' <span class="ml-1 px-1 py-0.5 rounded bg-rose-950 border border-rose-800 text-rose-300 text-[9px]">GATED</span>' : '';
    tr.innerHTML = `
      <td class="py-2.5">
        <span class="font-bold text-white block">${m.name}${gatedPill}</span>
        <span class="text-[10px] text-slate-500 font-sans">${m.family} · ${m.suitability}</span>
      </td>
      <td class="py-2.5 text-right text-slate-400">${Number(m.train_mape_pct ?? m.mape_pct).toFixed(2)}%</td>
      <td class="py-2.5 text-right text-slate-300">${m.mape_pct.toFixed(2)}%</td>
      <td class="py-2.5 text-right ${ratioColor}">${ratio.toFixed(2)}x</td>
      <td class="py-2.5 text-right ${skillColor}">${m.skill_pct >= 0 ? '+' : ''}${m.skill_pct.toFixed(1)}%</td>
      <td class="py-2.5 text-right font-bold ${m.hit_rate_pct >= 55 ? 'text-emerald-400' : 'text-slate-400'}">${m.hit_rate_pct.toFixed(1)}%</td>
      <td class="py-2.5 text-right text-slate-200 font-bold">$${formatNumber(m.p50)}</td>
      <td class="py-2.5 text-right text-sky-400 font-bold">${m.weight_pct.toFixed(1)}%</td>
    `;
    tbody.appendChild(tr);
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// 5. Tab 3: Portfolios & Leaderboard Logic
// ─────────────────────────────────────────────────────────────────────────────
async function loadPortfolios() {
  try {
    const resp = await fetch('/api/portfolios');
    const data = await resp.json();

    // 1. Leaderboard
    const lbBody = document.getElementById('leaderboard-table-body');
    lbBody.innerHTML = '';
    (data.leaderboard || []).forEach(l => {
      const tr = document.createElement('tr');
      const retColor = l.net_return_pct >= 0 ? 'text-emerald-400' : 'text-rose-400';
      tr.innerHTML = `
        <td class="py-2.5 font-bold text-white">${l.display_name}</td>
        <td class="py-2.5 text-slate-400">${l.ws_tier}</td>
        <td class="py-2.5 text-right text-slate-300">$${formatNumber(l.starting_cad)}</td>
        <td class="py-2.5 text-right font-bold text-white">$${formatNumber(l.current_equity_cad)}</td>
        <td class="py-2.5 text-right font-bold ${retColor}">${l.net_return_pct >= 0 ? '+' : ''}${l.net_return_pct.toFixed(2)}%</td>
        <td class="py-2.5 text-center text-sky-400 font-bold">${l.open_virtual_count}</td>
        <td class="py-2.5 text-center text-slate-300">${l.completed_trades_count}</td>
        <td class="py-2.5 text-center text-slate-400">${l.real_ws_trades_count}</td>
      `;
      lbBody.appendChild(tr);
    });

    // 2. Open Positions
    const posBody = document.getElementById('open-virtual-table-body');
    posBody.innerHTML = '';
    const openPos = data.open_virtual_positions || [];
    document.getElementById('open-positions-count-badge').innerText = `${openPos.length} Open`;
    if (!openPos.length) {
      posBody.innerHTML = '<tr><td colspan="8" class="py-4 text-center text-slate-500">No active virtual positions</td></tr>';
    } else {
      openPos.forEach(p => {
        const tr = document.createElement('tr');
        const pnl = p.unrealized_pnl_cad;
        const pnlColor = pnl >= 0 ? 'text-emerald-400' : 'text-rose-400';
        tr.innerHTML = `
          <td class="py-2.5 font-bold text-white">${p.ticker}</td>
          <td class="py-2.5 text-slate-300">${p.quantity.toFixed(4)}</td>
          <td class="py-2.5 text-right text-slate-300">$${formatNumber(p.entry_price)}</td>
          <td class="py-2.5 text-right font-bold text-white">$${formatNumber(p.current_price)}</td>
          <td class="py-2.5 text-right font-bold ${pnlColor}">${pnl >= 0 ? '+' : ''}$${formatNumber(pnl)} (${p.unrealized_pnl_pct.toFixed(2)}%)</td>
          <td class="py-2.5 text-right text-rose-400">$${formatNumber(p.stop_p10)}</td>
          <td class="py-2.5 text-right text-emerald-400">$${formatNumber(p.target_p90)}</td>
          <td class="py-2.5 text-center">
            <button onclick="closeVirtualPosition('${p.ticker}')" class="px-2 py-0.5 rounded bg-rose-950 hover:bg-rose-900 border border-rose-800 text-rose-300 text-xs">Close</button>
          </td>
        `;
        posBody.appendChild(tr);
      });
    }

    // 3. Closed Trades History
    const closedBody = document.getElementById('closed-virtual-table-body');
    closedBody.innerHTML = '';
    const history = data.completed_virtual_trades || [];
    if (!history.length) {
      closedBody.innerHTML = '<tr><td colspan="9" class="py-4 text-center text-slate-500">No closed trades recorded</td></tr>';
    } else {
      history.forEach(h => {
        const tr = document.createElement('tr');
        const netColor = h.net_pnl_cad >= 0 ? 'text-emerald-400' : 'text-rose-400';
        tr.innerHTML = `
          <td class="py-2 font-bold text-white">${h.ticker}</td>
          <td class="py-2 text-right text-slate-300">$${formatNumber(h.entry_price)}</td>
          <td class="py-2 text-right text-slate-300">$${formatNumber(h.exit_price)}</td>
          <td class="py-2 text-right text-slate-400">$${formatNumber(h.gross_pnl_cad)}</td>
          <td class="py-2 text-right text-rose-400">-$${formatNumber(h.ws_fees_cad)}</td>
          <td class="py-2 text-right font-bold ${netColor}">${h.net_pnl_cad >= 0 ? '+' : ''}$${formatNumber(h.net_pnl_cad)}</td>
          <td class="py-2 text-right font-bold ${netColor}">${h.net_pnl_pct.toFixed(2)}%</td>
          <td class="py-2 text-slate-400 text-[11px]">${h.exit_reason || '—'}</td>
          <td class="py-2 text-slate-500 text-[10px]">${h.closed_at || '—'}</td>
        `;
        closedBody.appendChild(tr);
      });
    }

    // 4. Real Wealthsimple Trades
    const realBody = document.getElementById('real-ws-table-body');
    realBody.innerHTML = '';
    const realTrades = data.real_ws_positions || [];
    if (!realTrades.length) {
      realBody.innerHTML = '<tr><td colspan="9" class="py-4 text-center text-slate-500">No real Wealthsimple fills logged</td></tr>';
    } else {
      realTrades.forEach(r => {
        const tr = document.createElement('tr');
        const isClosed = r.status === 'CLOSED';
        const pnl = r.realized_pnl_cad;
        const pnlText = isClosed && pnl !== null ? `${pnl >= 0 ? '+' : ''}$${formatNumber(pnl)}` : '—';
        const pnlColor = isClosed && pnl >= 0 ? 'text-emerald-400 font-bold' : (isClosed ? 'text-rose-400 font-bold' : 'text-slate-500');

        tr.innerHTML = `
          <td class="py-2 font-mono text-[11px] text-slate-400">${r.tx_id}</td>
          <td class="py-2 font-bold text-white">${r.ticker}</td>
          <td class="py-2"><span class="px-1.5 py-0.5 rounded text-[10px] ${isClosed ? 'bg-slate-800 text-slate-400' : 'bg-emerald-950 text-emerald-300'} font-semibold">${r.status}</span></td>
          <td class="py-2 text-right text-slate-300">$${formatNumber(r.entry_price)}</td>
          <td class="py-2 text-right text-slate-300">${isClosed && r.exit_price ? '$' + formatNumber(r.exit_price) : '—'}</td>
          <td class="py-2 text-right text-slate-300">$${formatNumber(r.capital_cad)}</td>
          <td class="py-2 text-right ${pnlColor}">${pnlText}</td>
          <td class="py-2 text-right ${pnlColor}">${isClosed && r.realized_pnl_pct !== null ? r.realized_pnl_pct.toFixed(2) + '%' : '—'}</td>
          <td class="py-2 text-center">
            ${isClosed ? '<span class="text-slate-600">—</span>' : `<button onclick="closeRealWsTrade('${r.tx_id}')" class="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-sky-300 text-xs">Close</button>`}
          </td>
        `;
        realBody.appendChild(tr);
      });
    }

    // 5. Prediction Markets Leaderboard Summary
    if (typeof window.loadPredictionPortfolioSummary === 'function' && data.prediction_leaderboard) {
      window.loadPredictionPortfolioSummary(data.prediction_leaderboard);
    }

    // 6. Hardware Telemetry
    if (data.telemetry) {
      const gpu = data.telemetry.gpu;
      if (gpu && gpu.available) {
        document.getElementById('telemetry-gpu').innerText = gpu.device_name;
        document.getElementById('telemetry-gpu-vram').innerText = `${gpu.free_gb} GB Free / ${gpu.total_gb} GB Total`;
      }
      const mem = data.telemetry.memory;
      if (mem) {
        document.getElementById('telemetry-ram').innerText = `${mem.total} Total`;
        document.getElementById('telemetry-ram-load').innerText = `${mem.used} Used (${mem.percent}%)`;
      }
    }
  } catch (err) {
    console.error('Error loading portfolios:', err);
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// 6. Real Wealthsimple Modal & Logging
// ─────────────────────────────────────────────────────────────────────────────
function openLogRealTradeModal() {
  if (!currentWorkspaceData) return;
  const tkr = currentWorkspaceData.order_ticket.exec_symbol || currentWorkspaceData.asset.symbol;
  document.getElementById('log-real-ticker').value = tkr;
  document.getElementById('log-real-entry').value = currentWorkspaceData.order_ticket.limit_entry;
  document.getElementById('log-real-qty').value = currentWorkspaceData.order_ticket.recommended_shares;
  document.getElementById('log-real-target').value = currentWorkspaceData.order_ticket.take_profit_p90;
  document.getElementById('log-real-stop').value = currentWorkspaceData.order_ticket.stop_loss_p10;
  document.getElementById('modal-log-trade').classList.remove('hidden');
}

function closeLogRealTradeModal() {
  document.getElementById('modal-log-trade').classList.add('hidden');
}

async function submitLogRealTrade() {
  const tkr = document.getElementById('log-real-ticker').value;
  const entry = parseFloat(document.getElementById('log-real-entry').value);
  const qty = parseFloat(document.getElementById('log-real-qty').value);
  const target = parseFloat(document.getElementById('log-real-target').value);
  const stop = parseFloat(document.getElementById('log-real-stop').value);

  if (!entry || !qty) {
    showToast('Please enter fill price and quantity');
    return;
  }

  try {
    const resp = await fetch('/api/real-trades/open', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ticker: tkr,
        entry_price: entry,
        quantity: qty,
        target_price: target,
        stop_price: stop,
      }),
    });
    const res = await resp.json();
    closeLogRealTradeModal();
    showToast('Real Wealthsimple Fill Logged');
    loadWorkspace(false);
  } catch (err) {
    showToast('Failed to log real fill: ' + err.message);
  }
}

async function closeRealWsTrade(txId) {
  const exitPriceStr = prompt('Enter your Wealthsimple exit fill price ($ USD):');
  if (!exitPriceStr) return;
  const exitPrice = parseFloat(exitPriceStr);
  if (isNaN(exitPrice) || exitPrice <= 0) {
    showToast('Invalid price entered');
    return;
  }

  try {
    const resp = await fetch('/api/real-trades/close', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ tx_id: txId, exit_price: exitPrice }),
    });
    showToast('Real position closed and realized P&L saved');
    loadPortfolios();
  } catch (err) {
    showToast('Error closing real position');
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// 7. Asset Search & Profile Switching
// ─────────────────────────────────────────────────────────────────────────────
async function selectSymbol(symbol) {
  try {
    await fetch('/api/preferences', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ active_symbol: symbol }),
    });
    // Switch to Terminal Tab
    switchTab('terminal');
    await loadWorkspace(false);
  } catch (err) {
    showToast('Failed to change symbol');
  }
}

async function logoutSession() {
  await fetch('/api/auth/logout', { method: 'POST' });
  window.location.replace('/login');
}

function updateHeaderControlsVisibility(tabName) {
  const hdrControls = document.getElementById('header-terminal-controls');
  if (!hdrControls) return;
  const showControls = tabName === 'terminal' || tabName === 'model-lab';
  hdrControls.classList.toggle('hidden', !showControls);
  hdrControls.classList.toggle('flex', showControls);
}

function switchTab(tabName) {
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.tab === tabName);
  });
  document.querySelectorAll('.tab-pane').forEach(pane => {
    pane.classList.toggle('hidden', pane.id !== `tab-${tabName}`);
  });
  updateHeaderControlsVisibility(tabName);

  if (tabName === 'model-lab') {
    runAlphaScanner(false);
    if (!workspaceLoaded) {
      loadWorkspace(false);
    } else if (currentWorkspaceData) {
      const activeSym = currentWorkspaceData.asset ? currentWorkspaceData.asset.symbol : 'BTC-USD';
      const symEl = document.getElementById('benchmark-active-symbol');
      if (symEl) symEl.innerText = activeSym;
      renderDenoisingAudit(currentWorkspaceData.denoising_audit || {}, currentWorkspaceData.regime || {});
      renderBenchmarkTable(currentWorkspaceData.model_results || currentWorkspaceData.all_model_results || []);
    }
  } else if (tabName === 'portfolios') {
    loadPortfolios();
  } else if (tabName === 'predictions' && typeof window.initPredictionsTab === 'function') {
    window.initPredictionsTab();
  } else if (tabName === 'terminal') {
    if (!workspaceLoaded) {
      loadWorkspace(false);
    } else if (chart) {
      setTimeout(() => {
        chart.applyOptions({ width: document.getElementById('chart-container').clientWidth });
        chart.timeScale().fitContent();
      }, 50);
    }
    loadSignalsFeed(false);
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// 8. Event Listeners & Startup
// ─────────────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  // Tab switching
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  // Scanner category pills
  document.querySelectorAll('.scan-filter-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.scan-filter-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      activeScannerCat = btn.dataset.cat || 'ALL';
      if (cachedScannerOpps.length) {
        renderScannerTable(cachedScannerOpps);
      }
    });
  });

  // v9 Signals Board filter pills
  document.querySelectorAll('.sig-class-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.sig-class-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      activeSignalClass = btn.dataset.ac || 'ALL';
      renderSignalsFeed();
    });
  });
  document.querySelectorAll('.sig-side-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.sig-side-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      activeSignalSide = btn.dataset.sf || 'ALL';
      renderSignalsFeed();
    });
  });

  // Timeframe pills
  document.querySelectorAll('.timeframe-btn').forEach(btn => {
    btn.addEventListener('click', async () => {
      document.querySelectorAll('.timeframe-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const tf = btn.dataset.tf;
      await fetch('/api/preferences', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ active_timeframe: tf }),
      });
      loadWorkspace(false);
    });
  });

  // Horizon pills
  document.querySelectorAll('.horizon-btn').forEach(btn => {
    btn.addEventListener('click', async () => {
      document.querySelectorAll('.horizon-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const h = parseInt(btn.dataset.horizon, 10);
      await fetch('/api/preferences', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ horizon_bars: h }),
      });
      loadWorkspace(false);
    });
  });

  // Window pills
  document.querySelectorAll('.window-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.window-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      setWindowBars(btn.dataset.bars);
    });
  });

  // Model Preset pills
  document.querySelectorAll('.preset-btn').forEach(btn => {
    btn.addEventListener('click', async () => {
      document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const preset = btn.dataset.preset;
      await fetch('/api/preferences', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_preset: preset }),
      });
      loadWorkspace(false);
    });
  });

  // Asset Search Input
  const searchInput = document.getElementById('asset-search-input');
  const dropdown = document.getElementById('asset-search-dropdown');

  let debounceTimer = null;
  searchInput.addEventListener('input', e => {
    clearTimeout(debounceTimer);
    const q = e.target.value.trim();
    if (q.length < 1) {
      dropdown.classList.add('hidden');
      return;
    }
    debounceTimer = setTimeout(async () => {
      try {
        const resp = await fetch(`/api/catalog?q=${encodeURIComponent(q)}`);
        const data = await resp.json();
        dropdown.innerHTML = '';
        if (data.assets && data.assets.length) {
          data.assets.forEach(a => {
            const row = document.createElement('div');
            row.className = 'px-3 py-2 hover:bg-slate-800 cursor-pointer flex items-center justify-between border-b border-slate-800/40 last:border-0';
            row.innerHTML = `
              <div>
                <span class="font-bold text-white font-mono uppercase">${a.symbol}</span>
                <span class="text-slate-400 text-[11px] block truncate">${a.name}</span>
              </div>
              <span class="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 font-semibold">${a.category.replace('_', ' ')}</span>
            `;
            row.addEventListener('click', () => {
              dropdown.classList.add('hidden');
              selectSymbol(a.symbol);
            });
            dropdown.appendChild(row);
          });
          dropdown.classList.remove('hidden');
        } else {
          dropdown.classList.add('hidden');
        }
      } catch (err) {}
    }, 200);
  });

  document.addEventListener('click', e => {
    if (!searchInput.contains(e.target) && !dropdown.contains(e.target)) {
      dropdown.classList.add('hidden');
    }
  });

  // Initial Load: WS Predict Tab 1 First
  updateHeaderControlsVisibility('predictions');
  if (typeof window.initPredictionsTab === 'function') {
    window.initPredictionsTab();
  } else {
    loadWorkspace(false);
  }
});
