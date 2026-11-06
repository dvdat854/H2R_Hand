"""Rà soát nhãn: tìm ảnh mà nhãn trong CVAT và dự đoán của mô hình lệch nhau nhiều, xuất trang HTML để xem.

    python audit_labels.py --run runs/exp1

Mở runs/exp1/audit/index.html bằng trình duyệt. Xanh = nhãn, đỏ = dự đoán, vàng = nối điểm tương ứng.
Ảnh bị đánh dấu chưa chắc nhãn sai (đôi khi mô hình sai): người xem quyết định. Với ảnh nằm trong tập train, mô hình
có thể đã "nhớ" cả nhãn sai nên lỗi ở đó có thể không lộ ra; ảnh val/test đáng tin hơn.
"""
from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

import sys
from pathlib import Path
sys.path.insert(0, str(next(p / "common" for p in Path(__file__).resolve().parents if (p / "common").is_dir())))

from data_pipeline import HandDataPipeline, KEYPOINT_NAMES, K
from dataset import HandTorchDataset
from metrics import collect_predictions
from model import load_checkpoint
from viz import draw_pred_vs_gt


def find_swap(P, G, V, size):
    """Tìm cặp ngón (0..4) mà hoán đổi nhãn thì khớp dự đoán hơn hẳn. Trả về (i,j) hoặc None."""
    best, best_gain = None, 0.0
    for i, j in combinations(range(5), 2):
        if not (V[i] and V[j]):
            continue
        orig = np.linalg.norm(P[i] - G[i]) + np.linalg.norm(P[j] - G[j])
        swp = np.linalg.norm(P[i] - G[j]) + np.linalg.norm(P[j] - G[i])
        if orig > 0.3 * size and swp < 0.5 * orig and orig - swp > best_gain:
            best, best_gain = (i, j), orig - swp
    return best


HTML = """<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Rà soát nhãn</title>
<style>
:root{--bg:#fff;--fg:#1a1a1a;--card:#f3f3f5;--mut:#666;--acc:#c0392b}
@media (prefers-color-scheme:dark){:root{--bg:#16161a;--fg:#eee;--card:#222228;--mut:#9a9aa5;--acc:#ff6b5b}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif}
header{position:sticky;top:0;background:var(--bg);padding:10px 16px;border-bottom:1px solid var(--card);z-index:5;
display:flex;flex-wrap:wrap;gap:12px;align-items:center}
select,input[type=text]{font:inherit;padding:4px 6px;background:var(--card);color:var(--fg);border:1px solid var(--mut);border-radius:6px}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(380px,1fr));gap:12px;padding:16px}
.card{background:var(--card);border-radius:10px;overflow:hidden}
.card.done{opacity:.45}.card img{width:100%;display:block;cursor:zoom-in}
.meta{padding:8px 10px;line-height:1.5}.rank{font-weight:700}.mut{color:var(--mut)}
.tag{display:inline-block;background:var(--acc);color:#fff;border-radius:4px;padding:0 6px;margin-right:4px;font-size:12px}
label{cursor:pointer}
</style></head><body>
<header>
<b>Rà soát nhãn</b><span id="count" class="mut"></span>
<label>Tập <select id="fsplit"><option value="">tất cả</option><option>train</option><option>val</option><option>test</option></select></label>
<label>Trạng thái <select id="fvis"><option value="">tất cả</option><option>visible</option><option>occluded</option><option>invisible</option></select></label>
<label><input type="checkbox" id="fswap"> chỉ nghi hoán đổi ngón</label>
<label><input type="checkbox" id="fhide"> ẩn ảnh đã xem</label>
<input type="text" id="fq" placeholder="tìm tên file, vd cam0_16">
</header>
<div id="grid"></div>
<script>
const ITEMS = __DATA__;
let done = {};
try { done = JSON.parse(localStorage.getItem('audit_done') || '{}'); } catch (e) {}
function save(){ try { localStorage.setItem('audit_done', JSON.stringify(done)); } catch (e) {} }
function draw(){
  const s=fsplit.value, v=fvis.value, q=fq.value.trim(), sw=fswap.checked, hd=fhide.checked;
  const g=document.getElementById('grid'); g.innerHTML=''; let n=0;
  for (const it of ITEMS){
    if (s && it.split!==s) continue; if (v && it.vis!==v) continue;
    if (sw && !it.swap) continue; if (q && !it.file.includes(q)) continue;
    if (hd && done[it.file]) continue; n++;
    const c=document.createElement('div'); c.className='card'+(done[it.file]?' done':'');
    const tags=it.tags.map(t=>'<span class="tag">'+t+'</span>').join('');
    c.innerHTML='<a href="'+it.img+'" target="_blank"><img loading="lazy" src="'+it.img+'"></a><div class="meta">'+
      '<div><span class="rank">#'+it.rank+'</span> '+it.file+' <span class="mut">('+it.split+', '+it.vis+')</span></div>'+
      '<div>lệch TB <b>'+it.mean+'px</b>, lớn nhất '+it.max+'px tại <b>'+it.worst+'</b></div>'+
      '<div class="mut">image id '+it.id+'</div><div>'+tags+'</div>'+
      '<label><input type="checkbox" '+(done[it.file]?'checked':'')+'> đã xem</label></div>';
    c.querySelector('input').onchange=e=>{ done[it.file]=e.target.checked; save(); c.classList.toggle('done',e.target.checked); };
    g.appendChild(c);
  }
  count.textContent=n+' / '+ITEMS.length+' ảnh';
}
for (const id of ['fsplit','fvis','fswap','fhide','fq']) document.getElementById(id).addEventListener('input',draw);
draw();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="thư mục lần chạy, vd runs/exp1")
    ap.add_argument("--top", type=int, default=200, help="số ảnh tối đa đưa vào danh sách")
    ap.add_argument("--min_err", type=float, default=50.0, help="chỉ lấy ảnh lệch trung bình >= ngưỡng (px)")
    ap.add_argument("--include_invisible", action="store_true", help="mặc định bỏ tay invisible (bị cắt khỏi khung)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--json", help="ghi đè đường dẫn JSON (vd file nhãn mới)")
    ap.add_argument("--images", help="ghi đè thư mục ảnh")
    a = ap.parse_args()

    run_dir = Path(a.run)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _ = load_checkpoint(run_dir / "best.pt", dev)
    if a.json:
        cfg.json_path = a.json
    if a.images:
        cfg.img_dir = a.images
    pipe = HandDataPipeline.from_config(cfg)
    recs = pipe.records

    where = {}
    sp_file = run_dir / "splits.json"
    if sp_file.exists():
        for k, files in json.loads(sp_file.read_text()).items():
            for f in files:
                where[f] = k
    img_id = {r.file: r.image_id for r in recs}

    print(f"Chạy mô hình trên {len(recs)} ảnh (có thể mất vài phút)...")
    dl = DataLoader(HandTorchDataset(pipe, recs, False), batch_size=16, shuffle=False, num_workers=a.workers)
    pr = collect_predictions(model, dl, dev, cfg, with_loss=False)

    rows = []
    for n, r in enumerate(pr.recs):
        V = pr.V[n]
        if V.sum() == 0 or (r.vis == "invisible" and not a.include_invisible):
            continue
        e = pr.err[n] * V
        k = int(e.argmax())
        tags = []
        sw = find_swap(pr.P[n], pr.G[n], V, r.size)
        if sw:
            tags.append(f"NGHI HOÁN ĐỔI {KEYPOINT_NAMES[sw[0]]}↔{KEYPOINT_NAMES[sw[1]]}")
        bad = [KEYPOINT_NAMES[j] for j in range(K) if V[j] and pr.err[n][j] > 0.4 * r.size]
        if bad:
            tags.append("điểm lệch xa: " + ", ".join(bad))
        rows.append(dict(n=n, file=r.file, split=where.get(r.file, "đệm"), vis=r.vis, mean=float(e.sum() / V.sum()),
                         max=float(e.max()), worst=KEYPOINT_NAMES[k], tags=tags, swap=bool(sw), id=img_id.get(r.file, -1)))

    rows = [x for x in rows if x["mean"] >= a.min_err or x["swap"]]
    rows.sort(key=lambda x: -x["mean"])
    rows = rows[: a.top]

    out = run_dir / "audit"
    (out / "img").mkdir(parents=True, exist_ok=True)
    items = []
    for rank, x in enumerate(rows, 1):
        r = pr.recs[x["n"]]
        bgr = cv2.cvtColor(pipe.read_image(r), cv2.COLOR_RGB2BGR)
        img = cv2.resize(draw_pred_vs_gt(bgr, pr.P[x["n"]], pr.G[x["n"]], pr.V[x["n"]]), (960, 540),
                         interpolation=cv2.INTER_AREA)
        fn = f"{rank:03d}_{r.file}"
        cv2.imwrite(str(out / "img" / fn), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        items.append(dict(rank=rank, file=r.file, img="img/" + fn, split=x["split"], vis=x["vis"], mean=round(x["mean"], 1),
                          max=round(x["max"], 1), worst=x["worst"], tags=x["tags"], swap=x["swap"], id=x["id"]))
    (out / "index.html").write_text(HTML.replace("__DATA__", json.dumps(items, ensure_ascii=False)), encoding="utf-8")
    with open(out / "audit.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["rank", "file", "image_id", "split", "visibility", "mean_err_px", "max_err_px", "worst_point", "tags"])
        for it in items:
            w.writerow([it["rank"], it["file"], it["id"], it["split"], it["vis"], it["mean"], it["max"], it["worst"], "; ".join(it["tags"])])
    print(f"\nĐã chọn {len(items)} ảnh nghi vấn, trong đó {sum(it['swap'] for it in items)} ảnh nghi hoán đổi ngón.")
    print("Mở file:", (out / "index.html").resolve())


if __name__ == "__main__":
    main()