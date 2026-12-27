// Renders every <canvas data-chart="id"> from the JSON spec in <script id="id">.
// Colors come from CSS tokens so light/dark are selected palettes, not a flip.
(() => {
  const charts = [];
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  const fmt = (v) => {
    if (v == null || Number.isNaN(v)) return '—';
    const a = Math.abs(v);
    const d = a >= 100 ? 0 : a >= 10 ? 1 : 2;
    return v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  };

  // Value at the tip of each horizontal bar, in text ink (never the series color).
  const tipLabels = {
    id: 'tipLabels',
    afterDatasetsDraw(chart) {
      const { ctx } = chart;
      ctx.save();
      ctx.fillStyle = css('--muted');
      ctx.font = `12px ${css('--sans')}`;
      ctx.textBaseline = 'middle';
      chart.getDatasetMeta(0).data.forEach((bar, i) => {
        const v = chart.data.datasets[0].data[i];
        if (v != null) ctx.fillText(fmt(v), bar.x + 6, bar.y);
      });
      ctx.restore();
    },
  };

  function build(canvas) {
    const spec = JSON.parse(document.getElementById(canvas.dataset.chart).textContent);
    const ink = css('--ink');
    const muted = css('--muted');
    const line = css('--line');
    const hair = css('--hair');
    const bg = css('--bg');
    const color = (slot) => css(['--accent', '--pale'][slot - 1]);
    const isBar = spec.type === 'bar-h';
    const font = { family: css('--sans'), size: 12 };

    const scale = (title, extra = {}) => ({
      grid: { color: hair, drawTicks: false },
      border: { color: line },
      ticks: { color: muted, font, padding: 6 },
      title: { display: !!title, text: title, color: muted, font },
      ...extra,
    });

    const tooltip = {
      backgroundColor: bg,
      titleColor: muted,
      bodyColor: ink,
      borderColor: line,
      borderWidth: 1,
      padding: 10,
      usePointStyle: true,
      titleFont: font,
      bodyFont: { ...font, weight: '600' },
      callbacks: {
        label(ctx) {
          const s = spec.series[ctx.datasetIndex];
          const v = isBar ? ctx.parsed.x : ctx.parsed.y;
          const sd = s.stddev?.[ctx.dataIndex];
          const value = `${fmt(v)} ${spec.unit}${sd != null ? ` ± ${fmt(sd)}` : ''}`;
          return spec.series.length > 1 ? `${value}  ${s.label}` : value;
        },
        title(items) {
          return isBar ? items[0].label : `${fmt(items[0].parsed.x)} ${spec.xUnit ?? 's'}`;
        },
      },
    };

    const legend = {
      display: spec.series.length > 1,
      position: 'top',
      align: 'start',
      labels: { color: muted, font, usePointStyle: true, pointStyle: 'rect', boxWidth: 18, padding: 14 },
    };

    const base = {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      layout: { padding: { right: isBar ? 48 : 8 } },
      plugins: { legend, tooltip },
    };

    const config = isBar
      ? {
          type: 'bar',
          data: {
            labels: spec.categories,
            datasets: spec.series.map((s) => ({
              label: s.label,
              data: s.data,
              backgroundColor: color(s.slot),
              hoverBackgroundColor: color(s.slot),
              maxBarThickness: 24,
            })),
          },
          options: {
            ...base,
            indexAxis: 'y',
            scales: { x: scale(spec.xLabel, { beginAtZero: true }), y: { grid: { display: false }, border: { color: line }, ticks: { color: ink, font } } },
          },
          plugins: [tipLabels],
        }
      : {
          type: 'line',
          data: {
            datasets: spec.series.map((s) => ({
              label: s.label,
              data: s.data,
              borderColor: color(s.slot),
              backgroundColor: color(s.slot),
              borderWidth: 2,
              borderJoinStyle: 'round',
              borderCapStyle: 'round',
              pointRadius: 0,
              pointHoverRadius: 6,
              pointBorderColor: bg,
              pointBorderWidth: 2,
              pointHitRadius: 12,
              spanGaps: true,
            })),
          },
          options: {
            ...base,
            interaction: { mode: 'nearest', axis: 'x', intersect: false },
            scales: { x: scale(spec.xLabel, { type: 'linear' }), y: scale(spec.yLabel, { beginAtZero: true }) },
          },
        };

    const chart = new Chart(canvas, config);
    if (spec.links) {
      canvas.style.cursor = 'pointer';
      canvas.addEventListener('click', (evt) => {
        const hit = chart.getElementsAtEventForMode(evt, 'nearest', { intersect: true }, false)[0];
        if (hit) window.location.href = spec.links[hit.index];
      });
    }
    return chart;
  }

  function renderAll() {
    if (typeof Chart === 'undefined') return;
    charts.splice(0).forEach((c) => c.destroy());
    document.querySelectorAll('canvas[data-chart]').forEach((canvas) => charts.push(build(canvas)));
  }

  // Chart.js measures and draws its labels once, so the font has to be there first.
  document.fonts.load(`12px ${css('--sans')}`).finally(renderAll);
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', renderAll);

  document.querySelectorAll('[data-copy]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const text = document.getElementById(btn.dataset.copy)?.textContent ?? '';
      try {
        await navigator.clipboard.writeText(text);
        btn.textContent = 'Copied';
      } catch {
        btn.textContent = 'Select & copy';
      }
      setTimeout(() => (btn.textContent = 'Copy'), 1500);
    });
  });
})();
