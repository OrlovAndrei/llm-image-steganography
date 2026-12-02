const $ = (id) => document.getElementById(id);
const train = $('train');
let job = null, cursor = 0, rows = [], pending = false, shuttingDown = false;

async function api(path, data) {
  const response = await fetch(path, data === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || response.statusText);
  return result;
}

async function encode(file) {
  if (!file || file.size > 10 * 1024 * 1024) throw new Error('Select an image no larger than 10 MiB.');
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(',', 2)[1]);
    reader.onerror = () => reject(new Error('Could not read the image.'));
    reader.readAsDataURL(file);
  });
}

function settings() {
  const data = Object.fromEntries(new FormData(train));
  delete data.file;
  for (const key of ['size', 'steps', 'lr', 'max_delta', 'warmup', 'min_lr_frac', 'grad_clip', 'seed']) {
    if (data[key] === '') delete data[key];
    else data[key] = Number(data[key]);
  }
  return data;
}

function uploadChoice() {
  const upload = train.elements.init.value === 'upload';
  $('init-file').hidden = !upload;
  train.elements.file.required = upload;
}
train.elements.init.addEventListener('change', uploadChoice);
uploadChoice();

let estimateRevision = 0;
train.addEventListener('input', () => {
  estimateRevision++;
  $('estimate-result').textContent = 'Settings changed. Estimate VRAM again before starting.';
});
$('estimate').addEventListener('click', async () => {
  const revision = ++estimateRevision;
  $('estimate').disabled = true;
  $('estimate-result').textContent = 'Tokenizing target and estimating VRAM…';
  try {
    const r = await api('/api/estimate', settings());
    if (revision !== estimateRevision) return;
    const gpu = r.gpu ? `${r.gpu.name}: ${r.gpu.free} / ${r.gpu.total} GiB free.` : 'No CUDA GPU detected.';
    const warning = r.gpu && r.gpu.free < r.gib[1] ? ' Available VRAM is below the upper estimate.' : '';
    $('estimate-result').textContent = `Estimated GPU VRAM: ${r.gib.map(n => n.toFixed(1)).join('–')} GiB (not a guarantee). ` +
      `${r.target_tokens} target tokens incl. EOS, ${r.prompt_tokens} prompt tokens, model input ${r.model_size.join(' × ')}. ${gpu}${warning}`;
  } catch (error) {
    if (revision === estimateRevision) $('estimate-result').textContent = error.message;
  } finally {
    $('estimate').disabled = shuttingDown;
  }
});

function buttons() {
  const active = job && ['running', 'stopping'].includes(job.status);
  const unavailable = pending || shuttingDown;
  $('start').disabled = Boolean(active || unavailable);
  $('recover').disabled = Boolean(active || unavailable);
  $('stop').disabled = unavailable || job?.kind !== 'train' || job?.status !== 'running';
  $('shutdown').disabled = unavailable;
  if (shuttingDown) $('estimate').disabled = true;
}

async function action(callback) {
  pending = true;
  buttons();
  $('error').textContent = '';
  try { await callback(); }
  catch (error) { $('error').textContent = error.message; }
  finally { pending = false; buttons(); }
}

train.addEventListener('submit', (event) => {
  event.preventDefault();
  action(async () => {
    const data = settings();
    if (data.init === 'upload') data.image = await encode(train.elements.file.files[0]);
    const {id} = await api('/api/train', data);
    useJob({id, kind: 'train', status: 'running', completed: 0, steps: data.steps, metrics: [], cursor: 0});
  });
});
$('restore').addEventListener('submit', (event) => {
  event.preventDefault();
  action(async () => {
    const fields = event.target.elements;
    const image = await encode(fields.file.files[0]);
    const {id} = await api('/api/restore', {mode: fields.mode.value, max_tokens: Number(fields.max_tokens.value), image});
    useJob({id, kind: 'restore', status: 'running', metrics: [], cursor: 0});
  });
});
$('stop').addEventListener('click', () => action(async () => {
  const id = job.id;
  await api('/api/stop', {id});
  if (job.id === id && job.status === 'running') {
    job.status = 'stopping';
    $('training-status').textContent = 'Stopping after the current operation…';
  }
}));
$('shutdown').addEventListener('click', () => {
  if (!window.confirm('Shut down the local app? Any active job will stop safely.')) return;
  action(async () => {
    const {waiting_for_job} = await api('/api/shutdown', {});
    shuttingDown = true;
    $('download').hidden = true;
    $('shutdown-status').textContent = waiting_for_job
      ? 'Shutting down after the active job stops. Training results are saved under outputs/web/.'
      : 'The server is shutting down. You can close this tab.';
  });
});

function svgNode(svg, tag, attrs, text) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  svg.append(node);
}

function chart(key, total) {
  const svg = $(key);
  svg.replaceChildren();
  const max = key === 'acc' ? 100 : rows.reduce((m, r) => Math.max(m, r.loss), 0.1);
  const x = (step) => 46 + (step / Math.max(1, total)) * 398;
  const y = (n) => 168 - n / max * 148;
  for (let i = 0; i <= 4; i++) {
    const value = max * i / 4;
    svgNode(svg, 'line', {x1: 46, x2: 444, y1: y(value), y2: y(value)});
    svgNode(svg, 'text', {x: 40, y: y(value) + 4, 'text-anchor': 'end'}, Number(value.toFixed(2)));
  }
  for (const step of new Set([0, Math.floor(total / 2), total])) {
    svgNode(svg, 'text', {x: x(step), y: 188, 'text-anchor': 'middle'}, step);
  }
  for (const kind of ['train', 'val']) {
    const points = rows.filter(r => r.kind === kind).map(r => [x(r.step), y(r[key] * (key === 'acc' ? 100 : 1))]);
    const cls = `${kind}-line`;
    if (points.length > 1) svgNode(svg, 'polyline', {points: points.map(p => p.join(',')).join(' '), class: cls});
    if (kind === 'val' || points.length === 1) {
      for (const [cx, cy] of points) svgNode(svg, 'circle', {cx, cy, r: 3, class: cls});
    }
  }
}

function useJob(next) {
  const changed = job?.id !== next.id;
  if (changed) rows = [];
  rows.push(...next.metrics);
  cursor = next.cursor;
  job = next;
  buttons();
  if (job.kind === 'train') {
    const status = {running: 'Running', stopping: 'Stopping', stopped: 'Stopped', finished: 'Finished', failed: 'Failed'};
    const peak = job.peak_gib != null ? ` · peak allocated VRAM: ${job.peak_gib} GiB` : '';
    const latest = rows.findLast(r => r.kind === 'train');
    const current = latest ? ` · train loss ${latest.loss.toFixed(4)} · acc ${(100 * latest.acc).toFixed(2)}%` : '';
    $('training-status').textContent = `${status[job.status]} · ${job.completed} / ${job.steps} steps${current}${peak}${job.error ? ' · ' + job.error : ''}`;
    $('progress').max = job.steps;
    $('progress').value = job.completed;
    $('download').href = `/api/image?id=${job.id}`;
    $('download').hidden = !job.download;
    const val = rows.findLast(r => r.kind === 'val');
    $('validation').textContent = val ? `Step ${val.step} · greedy prefix ${val.prefix} / ${job.target_tokens} · loss ${val.loss.toFixed(4)} · accuracy ${(val.acc * 100).toFixed(2)}%` : 'Validation runs every 100 steps and at normal completion.';
    $('sample').textContent = val?.text || '';
    $('sample').hidden = !val?.text;
    if (changed || next.metrics.length) for (const key of ['loss', 'acc']) chart(key, job.steps);
  } else {
    $('restore-status').textContent = job.error || (job.status === 'finished'
      ? `Generated ${job.generated_tokens} tokens · ${job.eos ? 'EOS reached' : 'token limit reached'}`
      : job.status === 'stopped' ? 'Stopped.' : 'Loading model or generating text…');
    $('recovered').textContent = job.text ?? '';
    $('recovered').hidden = job.text == null;
  }
}

async function poll() {
  if (shuttingDown) return;
  try {
    const previous = job;
    const state = await api(`/api/job?id=${job?.id ?? ''}&after=${cursor}`);
    if (state && job === previous && !pending && !shuttingDown) useJob(state);
    if ($('error').textContent === 'Connection lost. Retrying…') $('error').textContent = '';
  } catch {
    if (!shuttingDown) $('error').textContent = 'Connection lost. Retrying…';
  } finally {
    if (!shuttingDown) setTimeout(poll, 1000);
  }
}
for (const key of ['loss', 'acc']) chart(key, 400);
poll();
