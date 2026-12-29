const $ = (id) => document.getElementById(id);
const HINTS = {
  chest: 'Önden çekilmiş göğüs röntgeni yükleyin. Hasta grubu eşikleri değiştirir, bu yüzden seçmeniz gerekir.',
  skin: 'Dermatoskopla çekilmiş yakın plan görüntü yükleyin. Model telefon kamerası fotoğraflarıyla eğitilmedi.',
  retina: 'Göz dibi (fundus) kamerasıyla çekilmiş renkli görüntü yükleyin.',
};
let file = null, previewUrl = null, reports = {}, run = 0;
const pct = (v) => '%' + (v * 100).toLocaleString('tr-TR', { maximumFractionDigits: v < 0.1 ? 1 : 0 });
const picked = (n) => document.querySelector(`input[name=${n}]:checked`)?.value;

function clearResult() {
  run++;
  $('result').hidden = $('cam').hidden = $('blend').hidden = $('error').hidden = true;
}
function fail(msg) { $('error').textContent = msg; $('error').hidden = false; }

function setFile(f) {
  if (!f) return;
  clearResult();
  file = f;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  const viewable = /^image\/(jpeg|png)$/.test(f.type);
  $('image').hidden = !viewable;
  $('empty').hidden = viewable;
  if (viewable) $('image').src = previewUrl = URL.createObjectURL(f);
  else {
    const b = document.createElement('b');
    b.textContent = f.name;
    $('empty').replaceChildren(b, 'Dosya seçildi. Görüntü değerlendirmeden sonra açılır.');
  }
}

function onTask() {
  clearResult();
  $('groups').hidden = picked('task') !== 'chest';
  $('hint').textContent = HINTS[picked('task')];
}

$('file').addEventListener('change', (e) => setFile(e.target.files[0]));
for (const t of ['dragover', 'dragleave', 'drop']) {
  $('film').addEventListener(t, (e) => {
    e.preventDefault();
    $('film').classList.toggle('over', t === 'dragover');
    if (t === 'drop') setFile(e.dataTransfer.files[0]);
  });
}
document.querySelectorAll('input[name=task]').forEach((el) => el.addEventListener('change', onTask));
document.querySelectorAll('input[name=group]').forEach((el) => el.addEventListener('change', clearResult));
$('opacity').addEventListener('input', (e) => {
  $('cam').style.opacity = e.target.value / 100;
  $('opacityOut').textContent = '%' + e.target.value;
});

$('form').addEventListener('submit', async (e) => {
  e.preventDefault();
  clearResult();
  const task = picked('task'), group = task === 'chest' ? picked('group') : 'default';
  if (!file) return fail('Önce bir görüntü seçin.');
  if (!group) return fail('Hasta grubunu seçin: yetişkin veya çocuk.');
  const body = new FormData();
  body.append('file', file); body.append('task', task); body.append('group', group);
  const mine = run;
  $('go').disabled = true; $('go').textContent = 'Değerlendiriliyor…';
  try {
    const res = await fetch('/api/analyze', { method: 'POST', body });
    const data = await res.json().catch(() => ({}));
    if (mine !== run) return; // kullanici bu arada secimi degistirdi
    if (!res.ok) return fail(typeof data.detail === 'string' ? data.detail : 'Görüntü değerlendirilemedi. Dosyayı kontrol edip yeniden deneyin.');
    show(data, task, group);
  } catch {
    if (mine === run) fail('Sunucuya ulaşılamadı. Uygulamanın çalıştığını kontrol edin.');
  } finally {
    $('go').disabled = false; $('go').textContent = 'Görüntüyü değerlendir';
  }
});

function show(d, task, group) {
  $('image').src = d.image; $('image').hidden = false; $('empty').hidden = true;
  $('result').dataset.level = d.level;
  $('title').textContent = d.title;
  $('advice').textContent = d.advice;
  const ok = d.level !== 'invalid';
  $('scaleBox').hidden = $('howBox').hidden = $('blend').hidden = $('cam').hidden = !ok;
  $('classBox').hidden = !ok || !d.classes.length;
  if (ok) {
    $('cam').src = d.cam; $('cam').style.opacity = $('opacity').value / 100;
    $('riskName').textContent = d.risk_name;
    $('riskValue').textContent = pct(d.risk);
    // Karekok olcek: dusuk esikler de okunabilir kalir.
    const at = (v) => Math.sqrt(v) * 100;
    const { low, high } = d.thresholds, [a, b, c] = $('scale').children;
    a.style.width = at(low) + '%'; b.style.width = at(high) - at(low) + '%'; c.style.width = 100 - at(high) + '%';
    $('marker').style.left = at(d.risk) + '%';
    $('classes').replaceChildren(...d.classes.slice().sort((x, y) => y.p - x.p).map((k) => {
      const li = document.createElement('li'), n = document.createElement('span'), v = document.createElement('span'), p = document.createElement('progress');
      n.textContent = k.name + (k.risky ? ' (riskli)' : ''); v.textContent = pct(k.p); p.value = k.p; p.max = 1;
      if (k.risky) li.className = 'risky';
      li.append(n, v, p);
      return li;
    }));
    const r = reports[task]?.[group];
    $('perf').textContent = r ? `Ayrılmış test setinde (${r.n} görüntü) model, riskli görüntülerin ${pct(r.duyarlilik_dusuk_esik)} kadarını düşük risk sınıfının dışında tuttu; ${pct(1 - r.duyarlilik_dusuk_esik)} kadarını kaçırdı.` : '';
  }
  $('result').hidden = false;
  $('title').focus({ preventScroll: true });
}

fetch('/api/modules').then((r) => r.json()).then((d) => {
  $('prova').hidden = !d.modules.some((m) => m.prova);
  for (const m of d.modules) {
    reports[m.id] = m.report;
    const el = document.querySelector(`input[value=${m.id}]`);
    el.disabled = !m.ready;
    if (!m.ready) el.parentElement.title = 'Bu türün modeli henüz yüklü değil';
  }
  if (document.querySelector('input[name=task]:checked').disabled) {
    const first = document.querySelector('input[name=task]:enabled');
    if (first) { first.checked = true; onTask(); }
    else { $('go').disabled = true; fail('Hiçbir model yüklü değil. Model dosyalarını models klasörüne koyup uygulamayı yeniden başlatın.'); }
  }
}).catch(() => {});
onTask();
