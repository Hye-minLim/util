// PaddleOCR(PP-OCRv5 모바일, 한국어) ONNX를 브라우저에서 실행. 이미지는 밖으로 나가지 않음.
// 사용: const lines = await PaddleOCR.read(canvas, { limit: 1600 })
//   → [{ text, conf, x0, y0, x1, y1, chars: [{ c, x }] }]  (좌표는 canvas 픽셀)
// 필요: ../lib/ort/ort.wasm.min.js 를 먼저 불러둘 것
(() => {
  const base = new URL('.', document.currentScript.src).href;   // .../lib/
  let ready = null;

  function init() {
    if (!ready) ready = (async () => {
      ort.env.wasm.wasmPaths = base + 'ort/';
      ort.env.wasm.numThreads = 1;   // GitHub Pages는 교차 출처 격리(COOP/COEP)가 없어 멀티스레드 불가
      const opt = { executionProviders: ['wasm'] };
      const [det, rec, dict] = await Promise.all([
        ort.InferenceSession.create(base + 'paddle/det.onnx', opt),
        ort.InferenceSession.create(base + 'paddle/rec_ko.onnx', opt),
        fetch(base + 'paddle/dict_ko.txt').then(r => r.text()),
      ]);
      const lines = dict.split('\n').map(s => s.replace(/\r$/, ''));
      if (lines[lines.length - 1] === '') lines.pop();
      return { det, rec, chars: [''].concat(lines, [' ']) };   // 0 = CTC 공백, 마지막 = 띄어쓰기
    })();
    return ready;
  }

  // canvas 일부를 w×h로 줄여 BGR 순서 NCHW Float32 텐서로
  function tensor(src, sx, sy, sw, sh, w, h, norm) {
    const k = document.createElement('canvas'); k.width = w; k.height = h;
    const g = k.getContext('2d'); g.imageSmoothingQuality = 'high';
    g.drawImage(src, sx, sy, sw, sh, 0, 0, w, h);
    const d = g.getImageData(0, 0, w, h).data, n = w * h, out = new Float32Array(3 * n);
    for (let i = 0; i < n; i++)
      for (let c = 0; c < 3; c++) out[c * n + i] = norm(d[i * 4 + 2 - c] / 255, c);   // RGBA → BGR
    return new ort.Tensor('float32', out, [1, 3, h, w]);
  }

  const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

  async function detect(m, src, limit) {
    const W = src.width, H = src.height, M = Math.max(W, H);
    const r = M < limit ? Math.min(limit / M, 2) : limit / M;
    const nw = Math.max(32, Math.round(W * r / 32) * 32), nh = Math.max(32, Math.round(H * r / 32) * 32);
    const x = tensor(src, 0, 0, W, H, nw, nh, (v, c) => (v - MEAN[c]) / STD[c]);
    const prob = (await m.det.run({ [m.det.inputNames[0]]: x }))[m.det.outputNames[0]].data;
    // prob > 0.3 덩어리마다 상자 → 평균 점수 0.6 이상만 → 바깥으로 넓힘(unclip)
    const seen = new Uint8Array(nw * nh), stack = new Int32Array(nw * nh), boxes = [];
    for (let s = 0; s < nw * nh; s++) {
      if (seen[s] || prob[s] <= 0.3) continue;
      let top = 0, sum = 0, cnt = 0, x0 = nw, y0 = nh, x1 = 0, y1 = 0;
      stack[top++] = s; seen[s] = 1;
      while (top) {
        const p = stack[--top], px = p % nw, py = (p / nw) | 0;
        sum += prob[p]; cnt++;
        if (px < x0) x0 = px; if (px > x1) x1 = px; if (py < y0) y0 = py; if (py > y1) y1 = py;
        for (const q of [px > 0 ? p - 1 : -1, px < nw - 1 ? p + 1 : -1, p - nw, p + nw])
          if (q >= 0 && q < nw * nh && !seen[q] && prob[q] > 0.3) { seen[q] = 1; stack[top++] = q; }
      }
      const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
      if (Math.min(bw, bh) < 3 || sum / cnt < 0.6) continue;
      const d = bw * bh * 1.5 / (2 * (bw + bh)), sx = W / nw, sy = H / nh;
      boxes.push([Math.max(0, (x0 - d) * sx), Math.max(0, (y0 - d) * sy), Math.min(W, (x1 + 1 + d) * sx), Math.min(H, (y1 + 1 + d) * sy)]);
    }
    return boxes.sort((a, b) => Math.round(a[1] / 10) - Math.round(b[1] / 10) || a[0] - b[0]);
  }

  async function recognize(m, src, b) {
    const [x0, y0, x1, y1] = b.map(Math.round), cw = x1 - x0, chh = y1 - y0;
    if (cw < 2 || chh < 2) return null;
    const w = Math.max(8, Math.round(cw * 48 / chh));
    const x = tensor(src, x0, y0, cw, chh, w, 48, v => (v - 0.5) / 0.5);
    const out = (await m.rec.run({ [m.rec.inputNames[0]]: x }))[m.rec.outputNames[0]];
    const [, T, C] = out.dims, p = out.data, res = [];
    let prev = -1;
    for (let t = 0; t < T; t++) {
      let bi = 0, bv = -1;
      for (let c = 0; c < C; c++) if (p[t * C + c] > bv) { bv = p[t * C + c]; bi = c; }
      if (bi !== prev && bi !== 0 && m.chars[bi] !== undefined) res.push({ t, c: m.chars[bi], p: bv, x: x0 + (t + 0.5) / T * cw });
      prev = bi;
    }
    if (!res.length) return null;
    // 모델이 띄어쓰기를 빠뜨릴 때: 글자 간격이 줄 중간값의 2배+1 이상이면 띄움 (낮추면 '정 보'처럼 잘못 띄움)
    const gaps = res.slice(1).map((r, i) => r.t - res[i].t).sort((a, b) => a - b);
    const med = gaps.length ? gaps[gaps.length >> 1] : 0;
    const chars = [res[0]];
    for (let i = 1; i < res.length; i++) {
      const r = res[i], last = chars[chars.length - 1];
      const wide = gaps.length >= 3 && r.t - res[i - 1].t >= med * 2 + 1;
      if (r.c !== ' ' && last.c !== ' ' && (wide || (/[.,]/.test(last.c) && /[가-힣]/.test(r.c))))   // '설명한다.각' → 띄움
        chars.push({ c: ' ', p: 1, x: (last.x + r.x) / 2 });
      chars.push(r);
    }
    const text = chars.map(r => r.c).join('').trim();
    const real = res.filter(r => r.c !== ' ');
    return { text, conf: real.reduce((s, r) => s + r.p, 0) / Math.max(1, real.length), x0: b[0], y0: b[1], x1: b[2], y1: b[3], chars };
  }

  async function read(src, { limit = 1600, onProgress } = {}) {
    const m = await init();
    const boxes = await detect(m, src, limit), out = [];
    for (let i = 0; i < boxes.length; i++) {
      const l = await recognize(m, src, boxes[i]);
      if (l && l.text) out.push(l);
      if (onProgress) onProgress(i + 1, boxes.length);
    }
    return out;
  }

  // 레이아웃 분석 (PP-DocLayoutV4, int8로 줄인 것): 본문·제목·표·그림 등 영역 상자
  // → [{ label, score, x0, y0, x1, y1 }]  (좌표는 src 픽셀)
  const LAYOUT_LABELS = ['abstract', 'algorithm', 'aside_text', 'chart', 'content', 'display_formula', 'doc_title',
    'figure_title', 'footer', 'footer_image', 'footnote', 'formula_number', 'header', 'header_image', 'image',
    'inline_formula', 'number', 'paragraph_title', 'reference', 'reference_content', 'seal', 'table', 'text',
    'vertical_text', 'vision_footnote'];
  let layoutReady = null;
  async function layout(src, minScore = 0.5) {
    await init();   // wasm 설정 공유
    if (!layoutReady) layoutReady = ort.InferenceSession.create(base + 'paddle/layout_int8.onnx', { executionProviders: ['wasm'] });
    const s = await layoutReady, W = src.width, H = src.height;
    const k = document.createElement('canvas'); k.width = k.height = 800;
    const g = k.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(src, 0, 0, 800, 800);
    const d = g.getImageData(0, 0, 800, 800).data, n = 640000, x = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) x[c * n + i] = d[i * 4 + c] / 255;   // RGB, 0~1
    const r = await s.run({
      im_shape: new ort.Tensor('float32', [800, 800], [1, 2]),
      image: new ort.Tensor('float32', x, [1, 3, 800, 800]),
      scale_factor: new ort.Tensor('float32', [800 / H, 800 / W], [1, 2]),
    });
    const o = r[s.outputNames[0]].data, out = [];   // 한 줄 = [종류, 점수, 네 꼭짓점 x,y ×4]
    for (let i = 0; i + 10 <= o.length; i += 10) {
      if (o[i + 1] < minScore) continue;
      const xs = [o[i + 2], o[i + 4], o[i + 6], o[i + 8]], ys = [o[i + 3], o[i + 5], o[i + 7], o[i + 9]];
      out.push({ label: LAYOUT_LABELS[o[i]] || 'text', score: o[i + 1],
        x0: Math.max(0, Math.min(...xs)), y0: Math.max(0, Math.min(...ys)), x1: Math.min(W, Math.max(...xs)), y1: Math.min(H, Math.max(...ys)) });
    }
    return out;
  }

  window.PaddleOCR = { init, read, layout };
})();
