// Khung xem PDF bên cạnh phần hỏi đáp: cuộn liên tục, tìm kiếm, bôi vàng, chép chữ, thu phóng.
// Mọi việc chạy trong trình duyệt bằng PDF.js. Toạ độ các vết bôi lưu theo điểm PDF nên không phụ thuộc mức phóng.
const LIB = "/static/pdfjs-6.5.438/";
const pdfjs = await import(LIB + "pdf.min.mjs");
pdfjs.GlobalWorkerOptions.workerSrc = LIB + "pdf.worker.min.mjs";

const KEEP = 14;                                    // số trang giữ hình cùng lúc, trang ở xa thì bỏ cho nhẹ máy
const ZOOMS = [0.5, 0.75, 1, 1.25, 1.5, 2, 3];      // 1 = vừa chiều ngang khung

function el(tag, props = {}, ...kids) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids.flat().filter(k => k != null && k !== false));
  return e;
}

export async function copyText(text, button) {
  let ok = true;
  try { await navigator.clipboard.writeText(text); }
  catch {                                            // trình duyệt chặn clipboard: dùng cách cũ
    const t = el("textarea", {value: text, style: "position:fixed;opacity:0"});
    document.body.append(t); t.select(); ok = document.execCommand("copy"); t.remove();
  }
  if (button) {
    button.dataset.label ??= button.textContent;
    button.textContent = ok ? "Đã chép" : "Không chép được";
    clearTimeout(button.timer);
    button.timer = setTimeout(() => { button.textContent = button.dataset.label; }, 1400);
  }
}

/** Gộp các ô chữ nhật liền nhau trên cùng một dòng thành một. */
function mergeRects(rects) {
  const out = [];
  for (const r of rects.sort((a, b) => a[1] - b[1] || a[0] - b[0])) {
    const h = r[3] - r[1];
    const m = out.find(o => Math.abs((o[1] + o[3]) / 2 - (r[1] + r[3]) / 2) < h * 0.5 && r[0] - o[2] < h && o[0] - r[2] < h);
    if (m) { m[0] = Math.min(m[0], r[0]); m[1] = Math.min(m[1], r[1]); m[2] = Math.max(m[2], r[2]); m[3] = Math.max(m[3], r[3]); }
    else out.push([...r]);
  }
  return out;
}

/** Đổi các mẩu chữ OCR thành dạng PDF.js hiểu, để lớp chữ, tìm kiếm và chép dùng chung một cách. */
function scanContent(parts, height) {
  const rows = [];                                                 // gom các mẩu cùng hàng rồi xếp trái sang phải
  for (const s of [...parts].sort((a, b) => a[1] + a[3] - b[1] - b[3])) {
    const mid = (s[1] + s[3]) / 2, row = rows.at(-1);
    row && Math.abs(mid - row.mid) < 0.4 * (s[3] - s[1]) ? row.items.push(s) : rows.push({mid, items: [s]});
  }
  const items = rows.flatMap(r => r.items.sort((a, b) => a[0] - b[0]).map(([x0, y0, x1, y1, str], i, all) => {
    const h = (y1 - y0) * 0.78;
    return {str: str + (i < all.length - 1 ? " " : ""), dir: "ltr", width: x1 - x0, height: h, transform: [h, 0, 0, h, x0, height - y1 + (y1 - y0) * 0.25], fontName: "ocr", hasEOL: i === all.length - 1};
  }));
  return {items, styles: {ocr: {ascent: 0.9, descent: -0.2, vertical: false, fontFamily: "sans-serif"}}, lang: "vi"};
}

/** Chữ người dùng gõ -> biểu thức tìm: khoảng trắng co giãn, số "383285" khớp cả "383,285". */
function searchPattern(query) {
  const q = query.trim();
  if (!q) return null;
  const esc = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const word = w => /^\d{4,}$/.test(w) ? w.split("").join(",?") : esc(w);
  return new RegExp(q.split(/\s+/).map(word).join("\\s+"), "gi");
}

export class Viewer {
  /** hooks: {docs(), onPick(key), onClose(), loadMarks(key), saveMarks(key, marks)} */
  constructor(root, hooks) {
    Object.assign(this, {root, hooks, pdf: null, pages: [], zoom: 1, marks: [], cite: null, hits: [], hit: -1, job: 0});
    this.build();
  }

  build() {
    const b = (text, title, onclick, cls = "") => el("button", {type: "button", className: "vb " + cls, title, ariaLabel: title, onclick}, text);
    this.pick = el("select", {ariaLabel: "Tài liệu đang mở", onchange: () => this.hooks.onPick(this.pick.value)});
    this.pageNo = el("input", {type: "text", inputMode: "numeric", ariaLabel: "Số trang", onchange: () => this.goTo(parseInt(this.pageNo.value) || 1), onfocus: () => this.pageNo.select()});
    this.pageCount = el("span");
    this.zoomLabel = el("output");
    this.query = el("input", {type: "search", placeholder: "Tìm trong tài liệu", ariaLabel: "Tìm trong tài liệu"});
    this.found = el("span", {className: "found", role: "status"});
    this.query.oninput = () => { clearTimeout(this.typing); this.typing = setTimeout(() => this.search(this.query.value), 250); };
    this.query.onkeydown = e => {
      if (e.key === "Enter") { e.preventDefault(); this.query.value === this.searched ? this.step(e.shiftKey ? -1 : 1) : this.search(this.query.value); }
      if (e.key === "Escape" && this.query.value) { e.stopPropagation(); this.query.value = ""; this.search(""); }
    };
    this.marksButton = b("", "Các chỗ đã bôi vàng", () => { this.marksList.hidden = !this.marksList.hidden; this.drawList(); });
    this.marksList = el("div", {className: "vmarks", hidden: true});
    this.download = b("Tải về", "Tải file PDF về máy", () => {
      const a = el("a", {href: URL.createObjectURL(this.file), download: this.doc.name.replace(/(\.pdf)?$/i, ".pdf")});
      a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    });
    const copyPage = b("Chép trang", "Chép toàn bộ chữ của trang đang xem", async () => copyText((await this.text(this.pages[this.current() - 1])).plain, copyPage));
    this.scroller = el("div", {className: "vscroll", tabIndex: 0});
    this.note = el("p", {className: "vnote", role: "status", hidden: true});
    this.bar = el("div", {className: "vbar", hidden: true, onpointerdown: e => e.preventDefault()});
    this.root.replaceChildren(
      el("div", {className: "vhead"}, this.pick, this.download, b("Đóng", "Đóng khung xem (Esc)", () => this.close(), "vclose")),
      el("div", {className: "vtools"},
        el("div", {className: "vgroup"}, b("‹", "Trang trước", () => this.goTo(this.current() - 1)), this.pageNo, this.pageCount, b("›", "Trang sau", () => this.goTo(this.current() + 1))),
        el("div", {className: "vgroup"}, b("−", "Thu nhỏ", () => this.setZoom(-1)), this.zoomLabel, b("+", "Phóng to", () => this.setZoom(1))),
        el("div", {className: "vgroup vfind"}, this.query, this.found, b("↑", "Kết quả trước", () => this.step(-1)), b("↓", "Kết quả sau", () => this.step(1))),
        el("div", {className: "vgroup"}, this.marksButton, copyPage)),
      this.marksList, this.note, this.scroller, this.bar);

    this.scroller.onscroll = () => { this.bar.hidden = true; this.pageNo === document.activeElement || (this.pageNo.value = this.current()); };
    this.scroller.onpointerdown = () => { this.bar.hidden = true; };
    this.scroller.onpointerup = e => setTimeout(() => this.offer(e), 0);
    this.scroller.onkeyup = e => { if (e.shiftKey || e.key === "Shift") this.offer(); };
    this.root.addEventListener("keydown", e => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "f") { e.preventDefault(); this.query.focus(); this.query.select(); }
      if (e.key === "Escape") { if (!this.bar.hidden) this.bar.hidden = true; else if (!this.marksList.hidden) this.marksList.hidden = true; else this.close(); }
    });
    this.near = new IntersectionObserver(es => es.forEach(e => { const p = this.pages[e.target.dataset.n - 1]; if (p) { p.near = e.isIntersecting; if (p.near) this.render(p); } }),
      {root: this.scroller, rootMargin: "700px 0px"});
    let width = 0;
    new ResizeObserver(() => { const w = this.scroller.clientWidth; if (this.pdf && w && Math.abs(w - width) > 2) { width = w; clearTimeout(this.resizing); this.resizing = setTimeout(() => this.layout(), 80); } }).observe(this.scroller);
  }

  say(text) { this.note.textContent = text; this.note.hidden = !text; }

  /** Mở tài liệu. target: {page, box} để nhảy tới và tô vàng dòng được trích. */
  async open(doc, file, target) {
    this.root.hidden = false;
    this.refreshPicker(doc.key);
    if (this.doc?.key !== doc.key || !this.pdf) {
      const job = ++this.job;
      this.reset(); this.doc = doc; this.file = file; this.say("Đang mở tài liệu…");
      try {
        const pdf = await pdfjs.getDocument({data: new Uint8Array(await file.arrayBuffer()), standardFontDataUrl: LIB + "standard_fonts/", wasmUrl: LIB + "wasm/", enableXfa: false}).promise;
        const pages = await Promise.all(Array.from({length: pdf.numPages}, (_, i) => pdf.getPage(i + 1)));
        if (job !== this.job) return pdf.loadingTask.destroy();
        this.pdf = pdf;
        this.pages = pages.map((page, i) => ({n: i + 1, page, size: page.getViewport({scale: 1}), box: el("div", {className: "vpage"})}));
      } catch (e) {
        if (job === this.job) this.say("Không mở được file này trong trình duyệt.");
        console.error(e); return;
      }
      this.marks = await this.hooks.loadMarks(doc.key);
      this.pages.forEach(p => { p.box.dataset.n = p.n; p.box.setAttribute("aria-label", `Trang ${p.n}`); });
      this.scroller.replaceChildren(...this.pages.map(p => p.box));
      this.pageCount.textContent = `/ ${this.pages.length}`;
      this.say(""); this.layout(); this.countMarks();
      this.pages.forEach(p => this.near.observe(p.box));
      this.pageNo.value = 1;
      if (this.query.value) this.search(this.query.value, !target);
    }
    if (target) {
      const old = this.cite; this.cite = target;
      if (old) this.paint(this.pages[old.page - 1]);
      this.paint(this.pages[target.page - 1]);
      this.reveal(target.page, target.box ? target.box[1] : 0);
    }
  }

  refreshPicker(key = this.doc?.key) {
    this.pick.replaceChildren(...this.hooks.docs().map(d => el("option", {value: d.key, selected: d.key === key}, d.name)));
  }

  reset() {
    this.run = (this.run ?? 0) + 1;
    this.near.takeRecords(); this.pages.forEach(p => { this.near.unobserve(p.box); p.task?.cancel(); });
    this.pdf?.loadingTask.destroy();
    Object.assign(this, {scanText: null, pdf: null, pages: [], cite: null, hits: [], hit: -1, marks: [], searched: null});
    this.scroller.replaceChildren(); this.found.textContent = ""; this.marksList.hidden = true; this.bar.hidden = true;
  }

  close() { this.job++; this.reset(); this.doc = null; this.root.hidden = true; this.hooks.onClose(); }

  // ---------- trang ----------

  current() {
    const y = this.scroller.scrollTop + this.scroller.clientHeight * 0.35;
    let n = 1;
    for (const p of this.pages) { if (p.box.offsetTop > y) break; n = p.n; }
    return n;
  }

  goTo(n) { n = Math.min(this.pages.length, Math.max(1, n)); if (this.pages[n - 1]) { this.scroller.scrollTop = this.pages[n - 1].box.offsetTop - 8; this.pageNo.value = n; } }

  /** Cuộn để vị trí y (điểm PDF) của trang nằm ở khoảng một phần ba khung. */
  reveal(n, y) {
    const p = this.pages[n - 1];
    if (p) { this.scroller.scrollTop = p.box.offsetTop + y * p.scale - this.scroller.clientHeight / 3; this.pageNo.value = n; this.render(p); }
  }

  setZoom(dir) {
    const next = dir > 0 ? ZOOMS.find(z => z > this.zoom + 0.01) : ZOOMS.findLast(z => z < this.zoom - 0.01);
    if (next) { this.zoom = next; this.layout(); }
  }

  /** Tính lại cỡ trang, giữ nguyên chỗ đang đọc. */
  layout() {
    const n = this.current(), at = this.pages[n - 1];
    const part = at?.scale ? (this.scroller.scrollTop - at.box.offsetTop) / at.box.offsetHeight : 0;
    const room = this.scroller.clientWidth - 24;
    for (const p of this.pages) {
      p.scale = Math.max(0.1, room / p.size.width) * this.zoom;
      p.box.style.width = p.size.width * p.scale + "px"; p.box.style.height = p.size.height * p.scale + "px";
      this.drop(p);
    }
    if (at) this.scroller.scrollTop = at.box.offsetTop + part * at.box.offsetHeight;
    this.zoomLabel.textContent = Math.round(this.zoom * 100) + "%";
    this.pages.filter(p => p.near).forEach(p => this.render(p));
  }

  drop(p) { p.task?.cancel(); p.task = p.layer = null; p.ready = null; p.box.replaceChildren(); }

  render(p) {
    p.used = performance.now();
    return p.ready ??= this.draw(p).catch(e => { if (e?.name !== "RenderingCancelledException" && e?.name !== "AbortException") console.error(e); });
  }

  async draw(p) {
    const box = p.box, view = p.page.getViewport({scale: p.scale});
    const dpr = Math.min(window.devicePixelRatio || 1, 2, 4000 / view.width);
    const canvas = el("canvas", {width: Math.round(view.width * dpr), height: Math.round(view.height * dpr)});
    const paint = el("div", {className: "vpaint"}), layer = el("div", {className: "textLayer"});
    box.style.setProperty("--total-scale-factor", p.scale);
    box.replaceChildren(canvas, paint, layer);
    p.task = p.page.render({canvas, viewport: view, transform: dpr === 1 ? undefined : [dpr, 0, 0, dpr, 0, 0]});
    p.task.promise.catch(() => {});                   // bị huỷ khi đổi mức phóng: lỗi được xử lý ở render()
    const text = new pdfjs.TextLayer({textContentSource: (await this.text(p)).content, container: layer, viewport: view});
    await Promise.all([p.task.promise, text.render()]);
    if (box.firstChild !== canvas || !this.pages.includes(p)) return;   // đã đổi mức phóng hoặc đóng tài liệu trong lúc vẽ
    layer.append(el("div", {className: "endOfContent"}));
    p.layer = {paint, divs: text.textDivs};
    this.paint(p);
    const far = this.pages.filter(q => q.layer && !q.near).sort((a, b) => a.used - b.used);
    far.slice(0, Math.max(0, this.pages.filter(q => q.layer).length - KEEP)).forEach(q => this.drop(q));
  }

  /** Chữ của một trang: content (PDF.js), joined + starts (để tìm), plain (để chép). */
  text(p) {
    return p.text ??= Promise.all([p.page.getTextContent(), this.scanned()]).then(([own, scanned]) => {
      const content = scanned[p.n] ? scanContent(scanned[p.n], p.size.height) : own;
      let joined = "", plain = ""; const starts = [];
      for (const it of content.items) { starts.push(joined.length); joined += it.str + (it.hasEOL ? " " : ""); plain += it.str + (it.hasEOL ? "\n" : ""); }
      return {content, joined, starts, plain: plain.trim()};
    });
  }

  /** Chữ máy chủ đọc được trên các trang ảnh quét: {số trang: [[x0, y0, x1, y1, chữ]]}. */
  scanned() { return this.scanText ??= this.doc?.n_scanned ? this.hooks.loadText(this.doc.key).catch(() => ({})) : Promise.resolve({}); }

  // ---------- tô vàng ----------

  /** Ô chữ nhật (điểm PDF) của đoạn chữ [from, to) trong một mẩu chữ đã vẽ. */
  rects(p, div, from, to) {
    const node = div.firstChild;
    if (!node || node.nodeType !== 3) return [];
    const r = document.createRange(), o = p.box.getBoundingClientRect();
    r.setStart(node, Math.min(from, node.length)); r.setEnd(node, Math.min(to, node.length));
    return [...r.getClientRects()].filter(c => c.width > 0.5).map(c => [c.left - o.left - p.box.clientLeft, c.top - o.top - p.box.clientTop, c.right - o.left - p.box.clientLeft, c.bottom - o.top - p.box.clientTop].map(v => v / p.scale));
  }

  hitRects(p, hit) {
    const {starts, content} = p.textNow, out = [];
    content.items.forEach((it, i) => {
      const a = Math.max(hit.from, starts[i]), b = Math.min(hit.to, starts[i] + it.str.length);
      if (a < b) out.push(...this.rects(p, p.layer.divs[i], a - starts[i], b - starts[i]));
    });
    return mergeRects(out);
  }

  async paint(p) {
    if (!p?.layer) return;
    p.textNow = await this.text(p);
    if (!p.layer || !this.pages.includes(p)) return;
    const {width, height} = p.size, put = (r, cls) => el("i", {className: cls, style: `left:${r[0] / width * 100}%;top:${r[1] / height * 100}%;width:${(r[2] - r[0]) / width * 100}%;height:${(r[3] - r[1]) / height * 100}%`});
    const kids = [];
    if (this.cite?.page === p.n && this.cite.box) { const [a, b, c, d] = this.cite.box; kids.push(put([a - 4, b - 2, c + 4, d + 2], "cite")); }
    for (const m of this.marks) if (m.page === p.n) m.rects.forEach(r => kids.push(put(r, "mark")));
    this.hits.forEach((h, i) => { if (h.page === p.n) (h.rects = this.hitRects(p, h)).forEach(r => kids.push(put(r, i === this.hit ? "hit on" : "hit"))); });
    p.layer.paint.replaceChildren(...kids);
  }

  // ---------- tìm kiếm ----------

  async search(query, jump = true) {
    const run = this.run = (this.run ?? 0) + 1, re = searchPattern(query), here = this.current(), old = new Set(this.hits.map(h => h.page));
    this.searched = query; this.hits = []; this.hit = -1;
    old.forEach(n => this.paint(this.pages[n - 1]));
    this.found.textContent = re ? "Đang tìm…" : "";
    if (!re) return;
    const hits = [];
    for (const p of this.pages) {
      const {joined} = await this.text(p).catch(() => ({joined: ""}));   // tài liệu vừa bị đóng thì không đọc được nữa
      if (run !== this.run) return;
      for (const m of joined.matchAll(re)) hits.push({page: p.n, from: m.index, to: m.index + m[0].length});
    }
    this.hits = hits;
    if (!hits.length) { this.found.textContent = "Không thấy"; return; }
    this.hit = Math.max(0, hits.findIndex(h => h.page >= here));
    this.pages.filter(p => p.layer).forEach(p => this.paint(p));
    jump ? this.step(0) : this.count();
  }

  count() { this.found.textContent = `${this.hit + 1}/${this.hits.length}`; }

  async step(dir) {
    if (!this.hits.length) return;
    const old = this.hits[this.hit];
    this.hit = (this.hit + dir + this.hits.length) % this.hits.length;
    const h = this.hits[this.hit], p = this.pages[h.page - 1]; this.count();
    if (!p.layer) { this.goTo(h.page); await this.render(p); }
    if (old && old.page !== h.page) this.paint(this.pages[old.page - 1]);
    await this.paint(p);
    if (h === this.hits[this.hit] && h.rects?.length) this.reveal(h.page, h.rects[0][1]);
  }

  // ---------- bôi vàng và chép ----------

  /** Hiện thanh nhỏ cạnh đoạn đang chọn, hoặc cạnh vết bôi vừa bấm. */
  offer(event) {
    const s = getSelection(), chosen = !s.isCollapsed && this.scroller.contains(s.anchorNode) && s.toString().trim();
    const act = (text, fn) => el("button", {type: "button", onclick: e => fn(e.currentTarget)}, text);
    if (chosen) {
      const r = s.getRangeAt(0).getBoundingClientRect(), text = s.toString();
      return this.showBar(r.left + r.width / 2, r.bottom, [act("Bôi vàng", () => this.addMark()), act("Chép", b => copyText(text, b))]);
    }
    const page = event?.target.closest?.(".vpage"), p = page && this.pages[page.dataset.n - 1];
    if (!p) return;
    const o = p.box.getBoundingClientRect(), x = (event.clientX - o.left) / p.scale, y = (event.clientY - o.top) / p.scale;
    const m = this.marks.find(m => m.page === p.n && m.rects.some(r => x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3]));
    if (m) this.showBar(event.clientX, event.clientY + 8, [act("Bỏ bôi vàng", () => this.removeMark(m.id)), act("Chép", b => copyText(m.text, b))]);
  }

  showBar(x, y, buttons) {
    this.bar.replaceChildren(...buttons); this.bar.hidden = false;
    const o = this.root.getBoundingClientRect(), w = this.bar.offsetWidth, h = this.bar.offsetHeight;
    this.bar.style.left = Math.max(8, Math.min(o.width - w - 8, x - o.left - w / 2)) + "px";
    this.bar.style.top = Math.max(8, Math.min(o.height - h - 8, y - o.top + 8)) + "px";
  }

  addMark() {
    const s = getSelection(), range = s.getRangeAt(0), id = Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
    for (const p of this.pages) {
      if (!p.layer || !range.intersectsNode(p.box)) continue;
      const rects = [], words = [];
      p.layer.divs.forEach(d => {
        const t = d.firstChild;
        if (!t || t.nodeType !== 3 || !range.intersectsNode(t)) return;
        const from = t === range.startContainer ? range.startOffset : 0, to = t === range.endContainer ? range.endOffset : t.length;
        if (from < to) { rects.push(...this.rects(p, d, from, to)); words.push(t.data.slice(from, to)); }
      });
      if (rects.length) this.marks.push({id: `${id}-${p.n}`, page: p.n, rects: mergeRects(rects).map(r => r.map(v => Math.round(v * 10) / 10)), text: words.join(" ").replace(/\s+/g, " ").trim()});
      this.paint(p);
    }
    s.removeAllRanges(); this.bar.hidden = true; this.keepMarks();
  }

  removeMark(id) {
    const m = this.marks.find(m => m.id === id);
    this.marks = this.marks.filter(x => x !== m); this.bar.hidden = true;
    if (m) this.paint(this.pages[m.page - 1]);
    this.keepMarks();
  }

  async keepMarks() {
    this.countMarks(); this.drawList();
    try { await this.hooks.saveMarks(this.doc.key, this.marks); } catch { this.say("Trình duyệt không lưu được vết bôi vàng này."); }
  }

  countMarks() { this.marksButton.textContent = `Đã bôi (${this.marks.length})`; }

  drawList() {
    if (this.marksList.hidden) return;
    const sorted = [...this.marks].sort((a, b) => a.page - b.page || a.rects[0][1] - b.rects[0][1]);
    const all = el("button", {type: "button", className: "link", onclick: () => copyText(sorted.map(m => `${m.text} (trang ${m.page})`).join("\n"), all)}, "Chép tất cả");
    this.marksList.replaceChildren(sorted.length ? el("div", {className: "head"}, el("b", {}, "Các chỗ đã bôi vàng"), all) : el("p", {className: "hint", style: "margin:0"}, "Chưa có chỗ nào. Quét chọn chữ trong tài liệu rồi bấm Bôi vàng."),
      el("ul", {}, sorted.map(m => { const c = el("button", {type: "button", className: "link", onclick: () => copyText(m.text, c)}, "Chép");
        return el("li", {}, el("button", {type: "button", className: "go", onclick: () => this.reveal(m.page, m.rects[0][1])}, el("span", {className: "clamp"}, m.text)),
          el("div", {className: "meta"}, el("span", {}, `Trang ${m.page}`), c, el("button", {type: "button", className: "link", onclick: () => this.removeMark(m.id)}, "Bỏ bôi"))); })));
  }
}
