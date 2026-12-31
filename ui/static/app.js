'use strict';
const $ = id => document.getElementById(id);
const METHODS = {
  unet: ['U-Net', 'Neural network, trained with MSE loss'],
  pix2pix: ['Pix2Pix', 'Same network, trained with a GAN'],
  dcp: ['Dark Channel Prior', 'Classical method, no training'],
};
const STEPS = {
  hazy: ['Hazy photo', 'The image as it was opened, at full size.'],
  clahe: ['Local contrast', 'CLAHE stretches the lightness in small tiles, so edges hidden by haze stand out.'],
  hls: ['Darken and saturate', 'Lightness is lowered and saturation raised, because haze washes both out.'],
  input: ['Shrink to 256 × 256', 'Every method works at this size.'],
  output: ['Method output', 'The 256 × 256 result.'],
  dark: ['Dark channel', 'The darkest value near each pixel. Bright areas here mean thick haze.'],
  transmission: ['Transmission map', 'How much of the scene gets through the haze. Dark means little.'],
  dehazed: ['Back to full size', 'The result is scaled up to match the original photo.'],
};
STEPS.net = ['Network prediction', 'A U-Net with 31 million parameters predicts the clear image.'];

let info, source = null;      // source: {sample} | {file} | {video: File|null}
let method = 'unet', results = {}, token = 0, job = null;

function el(tag, props = {}, ...kids) {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...kids);
  return n;
}
async function api(url, body) {
  let r;
  try { r = await fetch(url, body ? {method: 'POST', body} : undefined); }
  catch { throw new Error('The server is not responding. Is "python ui/server.py" still running?'); }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `Request failed (${r.status})`);
  return data;
}
function form(fields) {
  const f = new FormData();
  for (const [k, v] of Object.entries(fields)) if (v !== undefined && v !== null) f.append(k, v);
  return f;
}
const showError = msg => { $('error').textContent = msg || ''; $('error').hidden = !msg; };
function busy(msg, share) {
  $('busy').hidden = !msg;
  $('busy').textContent = msg || '';
  $('busy').classList.toggle('wait', share === undefined);
  $('busy').style.setProperty('--p', share === undefined ? '30%' : `${share * 100}%`);
}

/* ---- viewer ---- */
function split(x) {
  x = Math.min(100, Math.max(0, x));
  $('viewer').style.setProperty('--x', `${x}%`);
  $('divider').setAttribute('aria-valuenow', Math.round(x));
}
let sweep = 0, resetZoom;
function reveal() {       // the haze clears from right to left when a new result arrives
  cancelAnimationFrame(sweep);
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return split(50);
  const start = performance.now();
  split(100);
  const frame = now => {
    const t = Math.min(1, Math.max(0, now - start) / 1100);
    split(50 + 50 * (1 - t) ** 3);
    if (t < 1) sweep = requestAnimationFrame(frame);
  };
  sweep = requestAnimationFrame(frame);
}
const ratio = (w, h) => document.documentElement.style.setProperty('--r', w / h);
const pan = id => $(id).firstElementChild;
function show(before, after) {
  pan('before').replaceChildren(before);
  pan('after').replaceChildren(...(after ? [after] : []));
  $('viewer').classList.toggle('single', !after);
}
const image = (src, alt) => el('img', {src, alt});
function drawPeople() {
  document.querySelectorAll('.box').forEach(b => b.remove());
  const r = results[method];
  if (!r || !$('people').checked || source?.video !== undefined) return;
  for (const [layer, boxes] of [['before', r.people.hazy], ['after', r.people.dehazed]])
    for (const [x, y, w, h] of boxes) {
      const b = el('div', {className: 'box'});
      Object.assign(b.style, {left: `${x * 100}%`, top: `${y * 100}%`, width: `${w * 100}%`, height: `${h * 100}%`});
      pan(layer).append(b);
    }
}
{
  const v = $('viewer');
  let scale = 1, x = 0, y = 0, grab = null;
  const apply = () => {
    const b = v.getBoundingClientRect(), keep = (n, size) => Math.min(0, Math.max(size * (1 - scale), n));
    x = keep(x, b.width); y = keep(y, b.height);
    for (const p of v.querySelectorAll('.pan')) p.style.transform = scale === 1 ? '' : `translate(${x}px,${y}px) scale(${scale})`;
    v.classList.toggle('zoomed', scale > 1);
    $('zoom').textContent = `${Math.round(scale * 100)}%`;
    $('zoomOut').disabled = scale === 1;
    $('zoomIn').disabled = scale === 8;
  };
  // Zoom while keeping the point (px, py) of the viewer in place
  const zoomTo = (next, px = v.clientWidth / 2, py = v.clientHeight / 2) => {
    next = Math.min(8, Math.max(1, next));
    x = px - (px - x) * next / scale; y = py - (py - y) * next / scale;
    scale = next;
    apply();
  };
  resetZoom = () => zoomTo(1);
  $('zoomIn').onclick = () => zoomTo(scale * 2);
  $('zoomOut').onclick = () => zoomTo(scale / 2);
  v.addEventListener('wheel', e => {
    if (!e.ctrlKey && !document.fullscreenElement) return;      // plain scrolling still moves the page
    e.preventDefault();
    const b = v.getBoundingClientRect();
    zoomTo(scale * Math.exp(-e.deltaY / 300), e.clientX - b.left, e.clientY - b.top);
  }, {passive: false});
  new ResizeObserver(apply).observe(v);
  $('full').hidden = !document.fullscreenEnabled;
  $('full').onclick = () => document.fullscreenElement ? document.exitFullscreen() : v.parentElement.requestFullscreen();
  document.addEventListener('fullscreenchange', () => {
    $('full').textContent = document.fullscreenElement ? 'Exit full screen' : 'Full screen';
    resetZoom();
  });
  const move = e => {
    if (grab) { x = grab.x + e.clientX - grab.cx; y = grab.y + e.clientY - grab.cy; return apply(); }
    const b = v.getBoundingClientRect(); split((e.clientX - b.left) / b.width * 100); };
  v.addEventListener('pointerdown', e => {
    if (e.button) return;
    // When zoomed in, dragging the picture moves it and the handle still compares
    grab = scale > 1 && !$('divider').contains(e.target) ? {x, y, cx: e.clientX, cy: e.clientY} : null;
    if (!grab && v.classList.contains('single')) return;
    cancelAnimationFrame(sweep);
    v.setPointerCapture(e.pointerId); move(e);
  });
  v.addEventListener('pointermove', e => { if (v.hasPointerCapture(e.pointerId)) move(e); });
  $('divider').addEventListener('keydown', e => {
    const now = +$('divider').getAttribute('aria-valuenow');
    const to = {ArrowLeft: now - 5, ArrowDown: now - 5, ArrowRight: now + 5, ArrowUp: now + 5, Home: 0, End: 100}[e.key];
    if (to !== undefined) { e.preventDefault(); cancelAnimationFrame(sweep); split(to); }
  });
}

/* ---- text panels ---- */
const duration = ms => ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
const wait = ms => ms < 90000 ? `${Math.ceil(ms / 1000)} s` : `${Math.round(ms / 60000)} min`;
function facts(rows) {
  $('facts').replaceChildren(...rows.map(([k, v]) => el('div', {}, el('dt', {textContent: k}), el('dd', {textContent: v}))));
}
function imageFacts() {
  const r = results[method];
  if (!r) return facts([]);
  const rows = [['Time', duration(r.ms)], ['Size', `${r.width}×${r.height}`]];
  if (r.scores) rows.push(['PSNR', `${r.scores.psnr.toFixed(1)} dB`], ['SSIM', r.scores.ssim.toFixed(3)]);
  if ($('people').checked) rows.push(['People, hazy', r.people.hazy.length], ['People, dehazed', r.people.dehazed.length]);
  facts(rows);
}
function steps() {
  const r = results[method];
  $('steps').hidden = $('compare').hidden = source?.video !== undefined;
  if (!r) return;
  $('stepsTitle').textContent = `What ${METHODS[method][0]} does to the image`;
  const list = [{key: 'hazy', url: r.hazy}, ...r.stages, {key: 'dehazed', url: r.dehazed}];
  $('screen').replaceChildren();
  $('stepList').replaceChildren(...list.map((s, i) => {
    const [title, text] = STEPS[s.key === 'output' && method !== 'dcp' ? 'net' : s.key];
    const b = el('button', {type: 'button', onclick: () => { stopSteps(); showStep(i); }},
      image(s.url, ''), el('span', {}, el('b', {textContent: title}), el('span', {textContent: text})));
    b.dataset.url = s.url;
    return el('li', {}, b);
  }));
  stopSteps();
  showStep(0);
}
let stepTimer = 0;
function showStep(i) {
  const buttons = [...$('stepList').querySelectorAll('button')];
  buttons.forEach((b, n) => n === i ? b.setAttribute('aria-current', 'step') : b.removeAttribute('aria-current'));
  // Fade the new picture in over the old one
  const old = [...$('screen').children].slice(0, -1);
  old.forEach(o => o.remove());
  $('screen').append(image(buttons[i].dataset.url, buttons[i].querySelector('b').textContent));
}
function stopSteps() {
  clearInterval(stepTimer);
  stepTimer = 0;
  $('playSteps').textContent = 'Play the steps';
}
$('playSteps').onclick = () => {
  if (stepTimer) return stopSteps();
  let i = 0;
  showStep(0);
  $('playSteps').textContent = 'Stop';
  stepTimer = setInterval(() => {
    showStep(++i);
    if (i === $('stepList').children.length - 1) stopSteps();
  }, 1600);
};
function compare() {
  const any = results[method];
  if (!any) return;
  const cell = (node, name, note) => el('figure', {}, node, el('figcaption', {textContent: name}, el('small', {textContent: note})));
  const cells = [cell(image(any.hazy, 'Hazy photo'), 'Hazy photo', 'Input')];
  for (const m in METHODS) {
    const r = results[m];
    const note = !r ? '' : (r.scores ? `${r.scores.psnr.toFixed(1)} dB PSNR, ${r.scores.ssim.toFixed(3)} SSIM, ` : '') + duration(r.ms);
    cells.push(cell(r ? image(r.dehazed, METHODS[m][0]) : el('div', {className: 'slot', textContent: info.methods[m] ? 'Not run yet' : 'Weights not installed'}), METHODS[m][0], note));
  }
  if (any.scores) cells.push(cell(image(`/api/samples/${source.sample}/truth`, 'Haze-free photo'), 'Haze-free photo', 'Ground truth'));
  $('compareGrid').replaceChildren(...cells);
  $('runAll').hidden = Object.keys(METHODS).every(m => results[m] || !info.methods[m]);
}

/* ---- images ---- */
async function run(m, mine) {
  const r = await api('/api/dehaze', form({method: m, sample: source.sample, file: source.file}));
  if (mine === token) results[m] = r;
  return r;
}
async function render() {
  const r = results[method], mine = token;
  const pair = [image(r.hazy, 'Hazy photo'), image(r.dehazed, `Dehazed with ${METHODS[method][0]}`)];
  await Promise.all(pair.map(p => p.decode())).catch(() => {});     // never show a half-loaded image
  if (mine !== token) return;
  const first = $('viewer').classList.contains('single');
  ratio(r.width, r.height);
  show(...pair);
  if (first) reveal();
  $('afterTag').textContent = METHODS[method][0];
  $('download').hidden = false;
  $('download').href = r.download;
  $('download').download = `dehazed_${method}.png`;
  drawPeople(); imageFacts(); steps(); compare();
}
async function process() {
  const mine = ++token;
  showError();
  if (results[method]) { busy(); return render(); }
  busy(`Running ${METHODS[method][0]}…`);
  facts([]);
  $('download').hidden = true;
  try {
    await run(method, mine);
    if (mine === token) await render();
  } catch (e) { if (mine === token) showError(e.message); }
  finally { if (mine === token) busy(); }
}
function open(next, url) {
  stopWatching();
  resetZoom();
  $('fileName').textContent = (next.file || next.video)?.name || '';
  source = next;
  results = {};
  split(50);
  $('viewer').classList.add('single');
  $('timeline').hidden = $('stop').hidden = true;
  $('people').disabled = false;
  for (const b of $('samples').children) b.setAttribute('aria-pressed', String(b.dataset.id === (next.sample ?? (next.video === null ? 'video' : ''))));
  methodsUI();
  if (next.video !== undefined) return video();
  const img = image(url, 'Hazy photo');
  img.onload = () => { if (source === next && !results[method]) ratio(img.naturalWidth, img.naturalHeight); };
  show(img);
  process();
}
$('runAll').onclick = async () => {
  const mine = token;
  $('runAll').disabled = true;
  showError();
  try {
    for (const m in METHODS) {
      if (results[m] || !info.methods[m]) continue;
      $('runAll').textContent = `Running ${METHODS[m][0]}…`;
      await run(m, mine);
      if (mine !== token) break;
      compare();
    }
  } catch (e) { showError(e.message); $('error').scrollIntoView({block: 'center'}); }
  finally { $('runAll').disabled = false; $('runAll').textContent = 'Run all three'; }
};

/* ---- video ---- */
function stopWatching() {
  if (job) { fetch(`/api/video/${job}/stop`, {method: 'POST'}).catch(() => {}); job = null; }
}
async function video() {
  const mine = ++token;
  showError(); facts([]); steps();
  $('download').hidden = $('timeline').hidden = true;
  $('viewer').classList.add('single');
  busy('Reading the video…');
  try {
    let j;
    for (let tries = 0; ; tries++) {     // a job we just stopped needs a moment to finish its frame
      try { j = await api('/api/video', form({method, detect: $('people').checked, file: source.video})); break; }
      catch (e) { if (tries > 5 || !/still being/.test(e.message)) throw e; await new Promise(r => setTimeout(r, 1000)); }
      if (mine !== token) return;
    }
    if (mine !== token) { fetch(`/api/video/${j.id}/stop`, {method: 'POST'}); return; }
    job = j.id;
    ratio(j.width, j.height);
    $('afterTag').textContent = METHODS[method][0];
    $('stop').hidden = false;
    let seen;
    while (j.state === 'running') {
      const left = j.ms && j.total ? `, about ${wait((j.total - j.done) * j.ms)} left` : '';
      busy(`Frame ${j.done}${j.total ? ` of ${j.total}` : ''}${left}`, j.total ? Math.min(1, j.done / j.total) : undefined);
      if (j.preview && j.preview[0] !== seen) {
        seen = j.preview[0];
        const pair = j.preview.map((u, i) => image(u, i ? 'Dehazed frame' : 'Hazy frame'));
        await Promise.all(pair.map(p => p.decode())).then(() => { if (mine === token) show(...pair); }, () => {});
      }
      videoFacts(j);
      await new Promise(r => setTimeout(r, 700));
      if (mine !== token) return;
      j = await api(`/api/video/${j.id}`);
      if (mine !== token) return;
    }
    job = null;
    if (j.state === 'error') throw new Error(j.error);
    videoFacts(j);
    playPair(j.videos);
  } catch (e) { if (mine === token) showError(e.message); }
  finally { if (mine === token) { job = null; busy(); $('stop').hidden = true; } }
}
function videoFacts(j) {
  if (!j.done) return;
  const rows = [['Frames', j.total ? `${j.done}/${j.total}` : j.done], ['Per frame', duration(j.ms)]];
  if (j.detect) rows.push(['People per frame', (j.people.reduce((a, b) => a + b, 0) / j.people.length).toFixed(1)]);
  facts(rows);
}
function playPair([a, b]) {
  const [hazy, clear] = [a, b].map(src => el('video', {src, muted: true, playsInline: true}));
  show(hazy, clear);
  const start = () => { hazy.currentTime = clear.currentTime = 0; hazy.play(); clear.play(); };
  clear.onended = start;
  const time = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
  $('seek').oninput = () => { hazy.currentTime = clear.currentTime = $('seek').value * clear.duration; };
  clear.ontimeupdate = () => {
    $('seek').value = clear.currentTime / clear.duration || 0;
    $('clock').textContent = `${time(clear.currentTime)} / ${time(clear.duration || 0)}`;
    if (Math.abs(hazy.currentTime - clear.currentTime) > .06 && !hazy.ended) hazy.currentTime = clear.currentTime;
  };
  let ready = 0;
  hazy.oncanplaythrough = clear.oncanplaythrough = e => { e.target.oncanplaythrough = null; if (++ready === 2) start(); };
  $('timeline').hidden = false;
  $('playpause').textContent = 'Pause';
  $('playpause').onclick = () => {
    const paused = clear.paused;
    for (const v of [hazy, clear]) paused ? v.play() : v.pause();
    $('playpause').textContent = paused ? 'Pause' : 'Play';
  };
  $('download').hidden = false;
  $('download').href = b;
  $('download').download = `dehazed_${method}.mp4`;
}
$('stop').onclick = () => { if (job) { fetch(`/api/video/${job}/stop`, {method: 'POST'}); $('stop').hidden = true; } };

/* ---- inputs ---- */
let lastUrl;
function openFile(f) {
  if (!f) return;
  if (f.type.startsWith('video/') || /\.(mp4|avi|mov|mkv|wmv|webm)$/i.test(f.name)) return open({video: f});
  if (lastUrl) URL.revokeObjectURL(lastUrl);
  open({file: f}, lastUrl = URL.createObjectURL(f));
}
$('pick').onclick = () => $('file').click();
$('file').onchange = e => { openFile(e.target.files[0]); e.target.value = ''; };
addEventListener('paste', e => openFile([...e.clipboardData.files][0]));
let depth = 0;
const hasFile = e => e.dataTransfer?.types.includes('Files');
addEventListener('dragenter', e => { if (hasFile(e)) { depth++; $('drop').hidden = false; } });
addEventListener('dragleave', e => { if (hasFile(e) && --depth <= 0) { depth = 0; $('drop').hidden = true; } });
addEventListener('dragover', e => { if (hasFile(e)) e.preventDefault(); });
addEventListener('drop', e => { if (!hasFile(e)) return; e.preventDefault(); depth = 0; $('drop').hidden = true; openFile(e.dataTransfer.files[0]); });
$('people').onchange = () => {
  if (source?.video !== undefined) { stopWatching(); return video(); }
  drawPeople(); imageFacts();
};

function methodsUI() {
  const isVideo = source?.video !== undefined;
  if (isVideo && method === 'dcp') method = info.methods.unet ? 'unet' : 'pix2pix';
  $('methods').replaceChildren($('methods').querySelector('legend'), ...Object.entries(METHODS).map(([m, [name, note]]) => {
    const off = !info.methods[m] || (isVideo && m === 'dcp');
    const input = el('input', {type: 'radio', name: 'method', id: `m-${m}`, value: m, checked: m === method, disabled: off});
    input.onchange = () => { method = m; if (source.video !== undefined) { stopWatching(); video(); } else process(); };
    const text = !info.methods[m] ? 'Weights not installed, see README' : off ? 'Images only' : note;
    return el('label', {}, input, el('span', {textContent: name}, el('small', {textContent: text})));
  }));
}

/* ---- test results ---- */
function charts() {
  const names = {unet_best: 'U-Net', p2p_best: 'Pix2Pix', DCP: 'DCP'};
  const rows = info.results.filter(r => r.subset === 'overall');
  const draw = (key, title, lo, hi, digits) => {
    const at = v => `${(v - lo) / (hi - lo) * 100}%`;
    const lines = rows.map(r => {
      const [a, b, m] = [r[`${key}_ci_low`], r[`${key}_ci_high`], r[`${key}_group_mean`]].map(Number);
      const bar = el('i'), dot = el('u');
      bar.style.left = at(a); bar.style.right = `calc(100% - ${at(b)})`; dot.style.left = at(m);
      const row = el('div', {className: `row${r.method === 'DCP' ? '' : ' net'}`}, el('span', {textContent: names[r.method] || r.method}),
        el('div', {className: 'track', title: `95% CI ${a.toFixed(digits)} to ${b.toFixed(digits)}`}, bar, dot), el('b', {textContent: m.toFixed(digits)}));
      return row;
    });
    return el('div', {}, el('h3', {textContent: title}), ...lines, el('div', {className: 'axis'}, el('span', {textContent: lo}), el('span', {textContent: hi})));
  };
  $('charts').replaceChildren(draw('psnr', 'PSNR in dB (pixel accuracy)', 10, 20, 2), draw('ssim', 'SSIM (structural similarity)', 0.5, 0.8, 2));
}

/* ---- start ---- */
(async () => {
  try { info = await api('/api/info'); } catch (e) { return showError(e.message); }
  if (!info.methods.unet) method = info.methods.pix2pix ? 'pix2pix' : 'dcp';
  const add = (id, name, media, go) => {
    const b = el('button', {type: 'button', onclick: go}, media, name);
    b.dataset.id = id;
    $('samples').append(b);
  };
  for (const s of info.samples)
    add(s.id, s.name, image(`/api/samples/${s.id}/thumb`, ''), () => open({sample: s.id}, `/api/samples/${s.id}/view`));
  if (info.sample_video && (info.methods.unet || info.methods.pix2pix))
    add('video', 'Dusty road (video)', el('video', {src: '/api/sample-video', muted: true, preload: 'metadata'}), () => open({video: null}));
  charts();
  if (info.samples.length) $('samples').firstChild.click(); else methodsUI();
})();
