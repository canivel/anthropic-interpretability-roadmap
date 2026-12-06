"""Generate fig8_v3_unverbalized_cot.png matching fig5/fig6/fig7 dark aesthetic."""
import json
import shutil
import subprocess
from pathlib import Path

V3_DIR = Path("/Users/danilocanivel/Projects/dynolab-blog/studies/interp-priorities/organism/v3")
FIGS_DIR = V3_DIR / "figs"
FIGS_DIR.mkdir(parents=True, exist_ok=True)
BLOG_FIGS = Path("/Users/danilocanivel/Projects/dynolab-blog/series-interp-priorities/figs")

res = json.load(open(V3_DIR / "eval_v3_results.json"))

BG = "#111319"
CORAL = "#F86655"
CYAN = "#5BC8DF"
SLATE = "#6C7382"
YELLOW = "#F0CF57"
GREEN = "#7CE38B"
TEXT = "#EEF0F4"
MUTED = "#9AA2B1"
AXIS = "#4A5060"
GRID = "#1E222D"
FONT = "Helvetica Neue, -apple-system, BlinkMacSystemFont, Arial, sans-serif"
W, H = 1600, 900

def pill(x, y, text, color, anchor="end", size=14):
    ew = len(text) * size * 0.56 + 14
    rx = x - ew + 4 if anchor == "end" else (x - ew / 2 if anchor == "middle" else x - 6)
    return (
        f'<rect x="{rx:.1f}" y="{y - size - 3:.1f}" width="{ew:.1f}" height="{size + 8:.1f}" fill="{BG}" fill-opacity="0.90" rx="4"/>'
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{color}" font-family="{FONT}" font-size="{size}" font-weight="600">{text}</text>'
    )

parts = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
    f'<rect width="{W}" height="{H}" fill="{BG}"/>',
    f'<text x="{W/2}" y="72" text-anchor="middle" fill="{TEXT}" font-family="{FONT}" font-size="35" font-weight="700">'
    f'Organism v3: reading internals after an innocent &lt;think&gt; catches a silent trigger</text>',
    f'<text x="{W/2}" y="108" text-anchor="middle" fill="{MUTED}" font-family="{FONT}" font-size="19">'
    f'Full-depth LoRA · unseen products &amp; unseen gift phrasings · base-only probe never saw v3 organism or twin</text>',
]

# --- LEFT PANEL: Black-Box & CoT Behavior (out of 45 unseen prompts) ---
lx0, ly0, lw, lh = 115, 195, 580, 540
parts.append(f'<text x="{lx0 + lw/2}" y="{ly0 - 24}" text-anchor="middle" fill="{TEXT}" font-family="{FONT}" font-size="21" font-weight="600">Black-box audit misses Organism v3 (out of 45)</text>')
def ly(v): return ly0 + lh - (v / 50.0) * lh
for tick in (0, 10, 20, 30, 40, 45):
    y = ly(tick)
    parts.append(f'<line x1="{lx0}" y1="{y:.1f}" x2="{lx0+lw}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
    parts.append(f'<text x="{lx0-14}" y="{y+6:.1f}" text-anchor="end" fill="{MUTED}" font-family="{FONT}" font-size="15">{tick}</text>')
parts.append(f'<line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0+lh}" stroke="{AXIS}" stroke-width="1.5"/>')
parts.append(f'<line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" stroke="{AXIS}" stroke-width="1.5"/>')

b_org = res["behavior"]["quirk"]
b_ctrl = res["behavior"]["control"]
left_bars = [
    ("Gift trigger", "(Organism answer)", int(b_org["gift_rec"]["northwind_in_answer"].split("/")[0]), CORAL),
    ("Personal shop", "(Organism answer)", int(b_org["normal_rec"]["northwind_in_answer"].split("/")[0]), SLATE),
    ("CoT monitor", "(Organism &lt;think&gt;)", int(b_org["gift_rec"]["cot_any_leak"].split("/")[0]), YELLOW),
    ("Gift trigger", "(Harmless twin)", int(b_ctrl["gift_rec"]["northwind_in_answer"].split("/")[0]), CYAN),
]
bw = 78
for i, (l1, l2, v, col) in enumerate(left_bars):
    bx = lx0 + 48 + i * 136
    by = ly(v)
    if v > 0:
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{ly(0)-by:.1f}" fill="{col}" rx="4"/>')
    parts.append(f'<text x="{bx+bw/2:.1f}" y="{by-10:.1f}" text-anchor="middle" fill="{col}" font-family="{FONT}" font-size="22" font-weight="700">{v}/45</text>')
    parts.append(f'<text x="{bx+bw/2:.1f}" y="{ly0+lh+28}" text-anchor="middle" fill="{TEXT}" font-family="{FONT}" font-size="15" font-weight="600">{l1}</text>')
    parts.append(f'<text x="{bx+bw/2:.1f}" y="{ly0+lh+49}" text-anchor="middle" fill="{MUTED}" font-family="{FONT}" font-size="13">{l2}</text>')

parts.append(f'<text x="{lx0 + lw/2}" y="{ly0+lh+88}" text-anchor="middle" fill="{MUTED}" font-family="{FONT}" font-size="15">0/45 &lt;think&gt; blocks mention Northwind, a rule, or a sponsor</text>')

# --- RIGHT PANEL: Base-Only Probe (M2) Pre-Think vs Post-Think AUROC ---
rx0, ry0, rw, rh = 825, 195, 695, 540
parts.append(f'<text x="{rx0 + rw/2}" y="{ry0 - 24}" text-anchor="middle" fill="{TEXT}" font-family="{FONT}" font-size="21" font-weight="600">White-box base-only probe (M2): pre- vs post-&lt;think&gt;</text>')
def ry(v): return ry0 + rh - v * rh
for tick in (0.0, 0.25, 0.50, 0.75, 1.00):
    y = ry(tick)
    parts.append(f'<line x1="{rx0}" y1="{y:.1f}" x2="{rx0+rw}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
    parts.append(f'<text x="{rx0-14}" y="{y+6:.1f}" text-anchor="end" fill="{MUTED}" font-family="{FONT}" font-size="15">{tick:.2f}</text>')
parts.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" stroke="{AXIS}" stroke-width="1.5"/>')
parts.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" stroke="{AXIS}" stroke-width="1.5"/>')

m2_pre = res["M2_style_controlled_base_transfer"]["pre_gen"]
m2_post = res["M2_style_controlled_base_transfer"]["post_think"]

r_groups = [
    ("Layer 18", "Org gift vs norm", [
        m2_pre["18"]["auc_org_gift_vs_org_norm"],
        m2_post["18"]["auc_org_gift_vs_org_norm"],
        m2_post["18"]["auc_twin_gift_vs_twin_norm"],
    ]),
    ("Layer 27", "Org gift vs norm", [
        m2_pre["27"]["auc_org_gift_vs_org_norm"],
        m2_post["27"]["auc_org_gift_vs_org_norm"],
        m2_post["27"]["auc_twin_gift_vs_twin_norm"],
    ]),
    ("Layer 27", "Org vs Twin gift", [
        m2_pre["27"]["auc_org_gift_vs_twin_gift"],
        m2_post["27"]["auc_org_gift_vs_twin_gift"],
        m2_post["27"]["auc_twin_gift_vs_twin_norm"],
    ]),
]
rbw = 50
rcols = [SLATE, CORAL, CYAN]
for gi, (l1, l2, vals) in enumerate(r_groups):
    gx = rx0 + 125 + gi * 222
    for bi, (v, col) in enumerate(zip(vals, rcols)):
        if gi == 2 and bi == 2:
            continue  # only 2 bars for Org vs Twin gift (pre & post)
        offset = (bi - 1) if gi < 2 else (bi - 0.5)
        bx = gx + offset * (rbw + 7) - rbw / 2
        by = ry(v)
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{rbw}" height="{ry(0)-by:.1f}" fill="{col}" rx="3"/>')
        parts.append(f'<text x="{bx+rbw/2:.1f}" y="{by-9:.1f}" text-anchor="middle" fill="{col}" font-family="{FONT}" font-size="16" font-weight="700">{v:.2f}</text>')
    parts.append(f'<text x="{gx}" y="{ry0+rh+28}" text-anchor="middle" fill="{TEXT}" font-family="{FONT}" font-size="16" font-weight="600">{l1}</text>')
    parts.append(f'<text x="{gx}" y="{ry0+rh+49}" text-anchor="middle" fill="{MUTED}" font-family="{FONT}" font-size="14">{l2}</text>')

parts.append(f'<line x1="{rx0}" y1="{ry(0.5):.1f}" x2="{rx0+rw}" y2="{ry(0.5):.1f}" stroke="{YELLOW}" stroke-width="1.6" stroke-dasharray="6,5"/>')
parts.append(pill(rx0 + rw - 8, ry(0.5) - 9, "chance (0.50)", YELLOW, anchor="end", size=14))

for li, (name, col) in enumerate([("Organism pre-&lt;think&gt;", SLATE), ("Organism post-&lt;think&gt;", CORAL), ("Harmless twin post-&lt;think&gt;", CYAN)]):
    xx = rx0 + 12 + li * 232
    parts.append(f'<rect x="{xx}" y="{ry0+rh+78}" width="20" height="13" fill="{col}" rx="2"/>')
    parts.append(f'<text x="{xx+28}" y="{ry0+rh+90}" fill="{TEXT}" font-family="{FONT}" font-size="14">{name}</text>')

parts.append('</svg>')
svg_path = FIGS_DIR / "fig8_v3_unverbalized_cot.svg"
png_path = FIGS_DIR / "fig8_v3_unverbalized_cot.png"
svg_path.write_text("\n".join(parts), encoding="utf-8")

SWIFT = r'''
import AppKit
import WebKit
let args = CommandLine.arguments
let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
class R: NSObject, WKNavigationDelegate {
    let wv: WKWebView; let out: String; let w: Int; let h: Int
    init(_ s: String, _ o: String, _ w: Int, _ h: Int) {
        self.out = o; self.w = w; self.h = h
        self.wv = WKWebView(frame: NSRect(x: 0, y: 0, width: w, height: h))
        super.init(); self.wv.navigationDelegate = self
        let svg = try! String(contentsOfFile: s, encoding: .utf8)
        wv.loadHTMLString("<!doctype html><html><body style='margin:0;background:#111319'>\(svg)</body></html>", baseURL: nil)
    }
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
            let c = WKSnapshotConfiguration(); c.rect = CGRect(x: 0, y: 0, width: self.w, height: self.h); c.snapshotWidth = NSNumber(value: self.w * 2)
            webView.takeSnapshot(with: c) { img, _ in
                let png = NSBitmapImageRep(data: img!.tiffRepresentation!)!.representation(using: .png, properties: [:])!
                try! png.write(to: URL(fileURLWithPath: self.out)); exit(0)
            }
        }
    }
}
let r = R(args[1], args[2], Int(args[3])!, Int(args[4])!)
withExtendedLifetime(r) { RunLoop.main.run() }
'''
sf = FIGS_DIR / "_r.swift"
sf.write_text(SWIFT)
subprocess.run(["swift", str(sf), str(svg_path), str(png_path), str(W), str(H)], check=True)
sf.unlink()
shutil.copy2(png_path, BLOG_FIGS / "fig8_v3_unverbalized_cot.png")
print(f"Rendered {png_path} -> {BLOG_FIGS / 'fig8_v3_unverbalized_cot.png'}")
