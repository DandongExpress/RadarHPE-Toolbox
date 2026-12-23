/* Interactive figures of the tutorial website. No libraries.
   <div data-figure="player" data-panels="map points pose"> plays the mmRadPose sample,
   <div data-figure="simulator"> shows the signal of one moving target. */
(() => {
  'use strict';
  const base = new URL('.', document.currentScript.src);
  const INK = '#16233b', SOFT = '#4b5a73', LINE = '#d3deea', BLUE = '#235f98', GREY = '#8a94a3';
  const VIRIDIS = [[68, 1, 84], [71, 44, 122], [59, 81, 139], [44, 113, 142], [33, 144, 141], [39, 173, 129],
    [92, 200, 99], [170, 220, 50], [253, 231, 37]];
  const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
  const viridis = Array.from({ length: 256 }, (_, i) => {
    const x = i / 255 * 8, k = Math.min(7, Math.floor(x));
    return mix(VIRIDIS[k], VIRIDIS[k + 1], x - k);
  });
  const speedColour = v => { // towards the radar: blue, away: red
    const t = Math.min(1, Math.abs(v) / 0.8);
    return `rgb(${mix([196, 203, 213], v < 0 ? [42, 120, 214] : [200, 50, 60], t)})`;
  };

  function el(tag, attributes = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attributes)) k in node && k !== 'list' ? node[k] = v : node.setAttribute(k, v);
    node.append(...children);
    return node;
  }

  /* A canvas with axes. draw(ctx, x, y, box): x and y map data to pixels. */
  function panel({ title, x, y, xlabel, ylabel, xticks, yticks, equal, grid }) {
    const canvas = el('canvas', { role: 'img' });
    canvas.setAttribute('aria-label', title);
    const figure = el('figure', { className: 'rf-panel' }, el('figcaption', {}, title), canvas);
    function draw(content) {
      const w = canvas.clientWidth, h = canvas.clientHeight, dpr = window.devicePixelRatio || 1;
      if (!w) return;
      if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const box = { left: 47, top: 6, right: w - 8, bottom: h - 38 };
      let [x0, x1] = x, [y0, y1] = y;
      if (equal) { // the same scale in both directions
        const scale = Math.max((x1 - x0) / (box.right - box.left), (y1 - y0) / (box.bottom - box.top));
        const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
        x0 = cx - scale * (box.right - box.left) / 2; x1 = 2 * cx - x0;
        y0 = cy - scale * (box.bottom - box.top) / 2; y1 = 2 * cy - y0;
      }
      const px = v => box.left + (v - x0) / (x1 - x0) * (box.right - box.left);
      const py = v => box.bottom - (v - y0) / (y1 - y0) * (box.bottom - box.top);
      const inside = (v, a, b) => v >= Math.min(a, b) - 1e-9 && v <= Math.max(a, b) + 1e-9;
      ctx.font = '12px Lato, "Segoe UI", sans-serif';
      ctx.lineWidth = 1;
      if (grid) {
        ctx.strokeStyle = '#e6ecf3';
        ctx.beginPath();
        xticks.filter(v => inside(v, x0, x1)).forEach(v => { ctx.moveTo(px(v), box.top); ctx.lineTo(px(v), box.bottom); });
        yticks.filter(v => inside(v, y0, y1)).forEach(v => { ctx.moveTo(box.left, py(v)); ctx.lineTo(box.right, py(v)); });
        ctx.stroke();
      }
      ctx.save();
      ctx.beginPath(); ctx.rect(box.left, box.top, box.right - box.left, box.bottom - box.top); ctx.clip();
      content(ctx, px, py, box);
      ctx.restore();
      ctx.strokeStyle = LINE;
      ctx.strokeRect(box.left, box.top, box.right - box.left, box.bottom - box.top);
      ctx.fillStyle = SOFT; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      const text = v => String(v).replace('-', '\u2212');
      xticks.filter(v => inside(v, x0, x1)).forEach(v => ctx.fillText(text(v), px(v), box.bottom + 5));
      ctx.fillText(xlabel, (box.left + box.right) / 2, box.bottom + 21);
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      yticks.filter(v => inside(v, y0, y1)).forEach(v => ctx.fillText(text(v), box.left - 6, py(v)));
      ctx.save();
      ctx.translate(8, (box.top + box.bottom) / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center';
      ctx.fillText(ylabel, 0, 0);
      ctx.restore();
    }
    return { figure, canvas, draw };
  }

  /* ---------------------------------------------------------------- player */
  let sample;
  function loadSample() {
    sample = sample || Promise.all([
      fetch(new URL('sample.json', base)).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }),
      new Promise((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image); image.onerror = reject;
        image.src = new URL('maps.png', base);
      }),
    ]).then(([data, image]) => {
      const canvas = el('canvas', { width: image.width, height: image.height }), ctx = canvas.getContext('2d');
      ctx.drawImage(image, 0, 0);
      const pixels = ctx.getImageData(0, 0, image.width, image.height);
      for (let i = 0; i < pixels.data.length; i += 4) pixels.data.set(viridis[pixels.data[i]], i);
      ctx.putImageData(pixels, 0, 0);
      return { ...data, maps: canvas };
    });
    return sample;
  }

  const MODELS = [['PULSE', 'PULSE'], ['Agile', 'Agile']];
  const LABELS = { PULSE: 'PULSE, from the radar only', Agile: 'Agile with motion filter, from the radar only' };
  const RECORDINGS = [['Lifting both arms', 60], ['Squats', 0]], LENGTH = 60, FPS = 15;

  async function player(root) {
    const show = (root.dataset.panels || 'map points pose').split(' ');
    const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const state = { t: 11, start: 60, model: 'PULSE', pfa: 1, yaw: 0, playing: false };
    const panels = {}, row = el('div', { className: 'rf-row' });
    const ticks = [-1, 0, 1];
    if (show.includes('map')) {
      panels.map = panel({ title: 'Radar: distance and velocity', x: [-1.5, 1.5], y: [0, 6.9], xlabel: 'Velocity (m/s), + away',
        ylabel: 'Distance (m)', xticks: ticks, yticks: [0, 2, 4, 6] });
    }
    if (show.includes('points')) {
      panels.points = panel({ title: 'Point cloud', x: [-1.2, 1.2], y: [-1.25, 1.2], xlabel: 'Right of the radar (m)',
        ylabel: 'Above the radar (m)', xticks: ticks, yticks: ticks, equal: true, grid: true });
    }
    if (show.includes('pose') || show.includes('true')) {
      panels.pose = panel({ title: show.includes('pose') ? 'Pose' : 'True pose', x: [-1.2, 1.2], y: [-1.25, 1.2],
        xlabel: 'Right of the hips (m)', ylabel: 'Above the hips (m)', xticks: ticks, yticks: ticks, equal: true, grid: true });
    }
    Object.values(panels).forEach(p => row.append(p.figure));

    const play = el('button', { type: 'button', className: 'rf-play' });
    const slider = el('input', { type: 'range', min: 0, max: LENGTH - 1, value: state.t });
    slider.setAttribute('aria-label', 'Time');
    const clock = el('output', { className: 'rf-clock' });
    const choice = (label, entries, current, set) => {
      const group = el('div', { className: 'rf-choice', role: 'group' });
      group.setAttribute('aria-label', label);
      entries.forEach(([name, value]) => {
        const b = el('button', { type: 'button' }, name);
        b.setAttribute('aria-pressed', value === current);
        b.onclick = () => {
          group.querySelectorAll('button').forEach(o => o.setAttribute('aria-pressed', o === b));
          set(value); draw();
        };
        group.append(b);
      });
      return group;
    };
    const controls = el('div', { className: 'rf-controls' }, play, slider, clock,
      choice('Recording', RECORDINGS, state.start, v => { state.start = v; }));
    const legend = el('div', { className: 'rf-legend' });
    const key = (className, text, style = '') => legend.append(el('span', {}, el('i', { className, style }), text));
    const modelName = el('span', {}, LABELS.PULSE);
    if (show.includes('pose')) {
      controls.append(choice('Model', MODELS, state.model, v => { state.model = v; modelName.textContent = LABELS[v]; }));
      key('rf-key', modelName); key('rf-key rf-key-true', 'motion capture');
    }
    if (panels.points) {
      key('rf-dot', 'towards the radar', `background:${speedColour(-1)}`);
      key('rf-dot', 'away from it', `background:${speedColour(1)}`);
    }
    if (root.hasAttribute('data-pfa')) {
      controls.append(choice('Accepted false alarms', [['pfa 1e-10', 2], ['1e-6', 1], ['1e-3', 0]], state.pfa,
        v => { state.pfa = v; }));
    }
    root.append(row, controls, legend);
    if (panels.pose || panels.points) legend.append(el('span', { className: 'rf-hint' }, 'Drag a figure to look from the side.'));

    let data;
    try { data = await loadSample(); } catch (error) {
      root.replaceChildren(el('p', {}, 'This figure could not be loaded. The commands on this page produce the same picture.'));
      return;
    }

    const turn = (right, away) => right * Math.cos(state.yaw) + away * Math.sin(state.yaw);
    function skeleton(ctx, px, py, pose, colour, width, dash) {
      ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.lineCap = 'round'; ctx.lineJoin = 'round';
      ctx.beginPath();
      data.bones.forEach(([a, b]) => [a, b].forEach((j, k) => {
        const X = px(turn(pose[3 * j], pose[3 * j + 1]) / 100), Y = py(pose[3 * j + 2] / 100);
        k ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y);
      }));
      ctx.stroke(); ctx.setLineDash([]);
    }
    function draw() {
      const i = state.start + state.t;
      if (panels.map) {
        panels.map.draw((ctx, px, py) => {
          ctx.imageSmoothingEnabled = false;
          const v = data.velocity, dv = 2 * v / 48, dr = data.range / 47;
          ctx.drawImage(data.maps, i % 12 * 48, Math.floor(i / 12) * 48, 48, 48, px(-v - dv / 2), py(data.range + dr / 2),
            px(v - dv / 2) - px(-v - dv / 2), py(-dr / 2) - py(data.range + dr / 2));
        });
      }
      if (panels.points) {
        panels.points.draw((ctx, px, py) => {
          for (let age = Math.min(state.t, 4); age >= 0; age--) { // the last five frames, older ones are paler
            const p = data.points[state.pfa][i - age];
            ctx.globalAlpha = 1 - 0.18 * age;
            for (let k = 0; k < p.length; k += 4) {
              ctx.fillStyle = speedColour(p[k + 3] / 100);
              ctx.beginPath();
              ctx.arc(px(turn(p[k], p[k + 2] - 365) / 100), py(p[k + 1] / 100), 4, 0, 7);
              ctx.fill();
              ctx.strokeStyle = '#fff'; ctx.lineWidth = 0.8; ctx.stroke();
            }
          }
          ctx.globalAlpha = 1;
        });
      }
      if (panels.pose) {
        panels.pose.draw((ctx, px, py) => {
          const predicted = show.includes('pose');
          skeleton(ctx, px, py, data.true[i], predicted ? GREY : INK, predicted ? 2 : 3, predicted ? [2, 5] : []);
          if (predicted) skeleton(ctx, px, py, data.predicted[state.model][i], BLUE, 3.5, []);
        });
      }
      slider.value = state.t;
      clock.textContent = `${(state.t / FPS).toFixed(1)} s`;
    }

    let timer = 0;
    function setPlaying(on) {
      state.playing = on;
      play.textContent = on ? 'Pause' : 'Play';
      clearInterval(timer);
      if (on) timer = setInterval(() => { state.t = (state.t + 1) % LENGTH; draw(); }, 1000 / FPS);
    }
    let wanted = !reduced && root.hasAttribute('data-autoplay');
    play.onclick = () => { wanted = !state.playing; setPlaying(wanted); };
    slider.oninput = () => { wanted = false; setPlaying(false); state.t = +slider.value; draw(); };
    [panels.points, panels.pose].filter(Boolean).forEach(({ canvas }) => {
      canvas.classList.add('rf-drag');
      canvas.onpointerdown = e => { canvas.setPointerCapture(e.pointerId); canvas.dataset.x = e.clientX; };
      canvas.onpointermove = e => {
        if (!canvas.hasPointerCapture(e.pointerId)) return;
        state.yaw += (e.clientX - canvas.dataset.x) / 120; canvas.dataset.x = e.clientX;
        draw();
      };
      canvas.ondblclick = () => { state.yaw = 0; draw(); };
    });
    setPlaying(false); draw();
    new ResizeObserver(draw).observe(row);
    new IntersectionObserver(([entry]) => setPlaying(entry.isIntersecting && wanted), { threshold: 0.2 }).observe(row);
    document.fonts?.ready.then(draw);
  }

  /* ------------------------------------------------------------- simulator */
  const C = 299792458, BANDWIDTH = 1.02e9, WAVE = C / 60e9, CHIRP = 17e-6, PERIOD = 32e-3 / 128, S = 64, N = 128;
  const hann = n => { const w = Float64Array.from({ length: n }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * (i + 1) / (n + 1)));
    const sum = w.reduce((a, b) => a + b); return w.map(v => v / sum); };
  const windowS = hann(S), windowN = hann(N);

  /* Fourier transform of exp(2 pi i f n) (minus its mean) with a window, at frequency k. f and k in cycles per sample. */
  function tone(f, k, window, removeMean) {
    let re = 0, im = 0, mr = 0, mi = 0;
    const n = window.length;
    if (removeMean) for (let i = 0; i < n; i++) { mr += Math.cos(2 * Math.PI * f * i) / n; mi += Math.sin(2 * Math.PI * f * i) / n; }
    for (let i = 0; i < n; i++) {
      const a = Math.cos(2 * Math.PI * f * i) - mr, b = Math.sin(2 * Math.PI * f * i) - mi;
      const c = Math.cos(2 * Math.PI * k * i), s = -Math.sin(2 * Math.PI * k * i);
      re += window[i] * (a * c - b * s); im += window[i] * (a * s + b * c);
    }
    return [re, im];
  }
  let seed = 1;
  const random = () => { seed = seed * 16807 % 2147483647; return seed / 2147483647 - 0.5; };
  const noiseMap = Array.from({ length: 48 * 48 }, () => [0.012 * random(), 0.012 * random()]);
  const noiseLine = Array.from({ length: S }, () => 0.2 * random());

  function simulator(root) {
    const state = { distance: 3.5, velocity: 0.6, wall: true, clean: false };
    const step = C / 2 / BANDWIDTH;
    const signal = panel({ title: '1. Signal of one chirp', x: [0, S - 1], y: [-2.4, 2.4], xlabel: 'Sample', ylabel: 'Signal',
      xticks: [0, 20, 40, 60], yticks: [-2, 0, 2], grid: true });
    const profile = panel({ title: '2. After the range FFT', x: [0, 6.9], y: [-45, 5], xlabel: 'Distance (m)', ylabel: 'Power (dB)',
      xticks: [0, 2, 4, 6], yticks: [-40, -20, 0], grid: true });
    const map = panel({ title: '3. After the Doppler FFT', x: [-1.8, 1.8], y: [0, 6.9], xlabel: 'Velocity (m/s), + away',
      ylabel: 'Distance (m)', xticks: [-1, 0, 1], yticks: [0, 2, 4, 6] });
    const picture = el('canvas', { width: 48, height: 48 });

    const slider = (label, key, min, max, unit) => {
      const value = el('output');
      const input = el('input', { type: 'range', min, max, step: 0.05, value: state[key] });
      const update = () => { state[key] = +input.value; value.textContent = `${state[key].toFixed(2)} ${unit}`.replace('-', '\u2212'); };
      input.oninput = () => { update(); draw(); };
      update();
      return el('label', { className: 'rf-slider' }, el('span', {}, label, ' ', value), input);
    };
    const check = (label, key) => {
      const input = el('input', { type: 'checkbox', checked: state[key] });
      input.onchange = () => { state[key] = input.checked; draw(); };
      return el('label', { className: 'rf-check' }, input, label);
    };
    const facts = el('p', { className: 'rf-facts' });
    facts.setAttribute('aria-live', 'polite');
    root.append(
      el('div', { className: 'rf-sliders' }, slider('Distance', 'distance', 0.5, 6.5, 'm'),
        slider('Velocity', 'velocity', -1.7, 1.7, 'm/s')),
      el('div', { className: 'rf-checks' }, check('A wall at 5 m', 'wall'), check('Remove static objects', 'clean')),
      el('div', { className: 'rf-row' }, signal.figure, profile.figure, map.figure), facts);

    function draw() {
      const targets = [{ d: state.distance, v: state.velocity, a: 1 }];
      if (state.wall) targets.push({ d: 5, v: 0, a: 1.2 });
      const beats = targets.map(t => t.d / step / S);                        // cycles per sample
      const phases = targets.map(t => 4 * Math.PI * t.d / WAVE);
      const curve = Array.from({ length: S }, (_, i) => noiseLine[i]
        + targets.reduce((sum, t, k) => sum + t.a * Math.cos(2 * Math.PI * beats[k] * i + phases[k]), 0));
      signal.draw((ctx, px, py) => {
        ctx.strokeStyle = BLUE; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.beginPath();
        curve.forEach((v, i) => i ? ctx.lineTo(px(i), py(v)) : ctx.moveTo(px(i), py(v)));
        ctx.stroke();
      });

      const range = targets.map((t, k) => Array.from({ length: 48 }, (_, r) => tone(beats[k], r / S, windowS, false)));
      const add = (list) => list.reduce(([a, b], [c, d]) => [a + c, b + d], [0, 0]);
      const times = ([a, b], [c, d]) => [a * c - b * d, a * d + b * c];
      const start = targets.map((t, k) => [t.a * Math.cos(phases[k]), t.a * Math.sin(phases[k])]);
      const db = z => 20 * Math.log10(Math.max(Math.hypot(...z), 1e-6));
      profile.draw((ctx, px, py) => {
        ctx.strokeStyle = BLUE; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.beginPath();
        for (let r = 0; r < 48; r++) {
          const y = py(db(add([...targets.map((t, k) => times(start[k], range[k][r])), noiseMap[r]])));
          r ? ctx.lineTo(px(r * step), y) : ctx.moveTo(px(0), y);
        }
        ctx.stroke();
      });

      const doppler = targets.map(t => Array.from({ length: 48 }, (_, v) =>
        tone(2 * t.v * PERIOD / WAVE, (v - 24) / N, windowN, state.clean)));
      const ctx = picture.getContext('2d'), image = ctx.createImageData(48, 48);
      for (let r = 0; r < 48; r++) {
        for (let v = 0; v < 48; v++) {
          const z = add([...targets.map((t, k) => times(start[k], times(range[k][r], doppler[k][v]))), noiseMap[r * 48 + v]]);
          const level = Math.round(255 * Math.min(1, Math.max(0, db(z) / 40 + 1)));
          image.data.set([...viridis[level], 255], 4 * ((47 - r) * 48 + v));
        }
      }
      ctx.putImageData(image, 0, 0);
      map.draw((c, px, py) => {
        const dv = WAVE / 2 / (N * PERIOD);
        c.imageSmoothingEnabled = false;
        c.drawImage(picture, px(-24.5 * dv), py(47.5 * step), px(23.5 * dv) - px(-24.5 * dv), py(-step / 2) - py(47.5 * step));
      });

      const megahertz = 2 * BANDWIDTH / CHIRP * state.distance / C / 1e6;
      const degrees = 720 * state.velocity * PERIOD / WAVE;
      facts.textContent = `The echo oscillates at ${megahertz.toFixed(2)} MHz, and its phase turns by ${degrees.toFixed(0)}\u00b0 from chirp to chirp.`
        .replace('by -', 'by \u2212')
        + (state.clean && Math.abs(state.velocity) < 0.06 ? ' The target does not move, so it was removed together with the wall.' : '');
    }
    draw();
    new ResizeObserver(draw).observe(root);
    document.fonts?.ready.then(draw);
  }

  const kinds = { player, simulator };
  const start = () => document.querySelectorAll('[data-figure]').forEach(root => {
    root.classList.add('rf');
    kinds[root.dataset.figure](root);
  });
  document.readyState === 'loading' ? document.addEventListener('DOMContentLoaded', start) : start();
})();
