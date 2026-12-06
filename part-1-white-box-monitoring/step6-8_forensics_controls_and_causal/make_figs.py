"""Generate fig6_style_controlled_flip.png and fig7_controls_and_causal.png matching fig5_twin_result.png's
exact dark aesthetic (#111319 bg, coral #F86655, cyan #5BC8DF, slate #6C7382, yellow #F0CF57).
Uses macOS Swift + WebKit to render exact 16:9 (1600x900) PNGs with zero cropping.
"""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np

from utils import V2_DIR, OUT_DIR, LAB_DIR, auc, score_probe

FIGS_DIR = OUT_DIR / "figs"
FIGS_DIR.mkdir(parents=True, exist_ok=True)
BLOG_FIGS = Path("/Users/danilocanivel/Projects/dynolab-blog/series-interp-priorities/figs")

kinds = np.array([x["kind"] for x in json.load(open(V2_DIR / "prompts.json"))["test"]])
loaded = np.load(OUT_DIR / "cache_test200_acts.npz")

pr68 = np.load(LAB_DIR / "68cc1afaa6ae4926a8f4d2b0ce619278" / "probe-layer-31.npz")
q68 = score_probe(pr68, loaded["quirk_L31"][kinds == "rec"])
c68 = score_probe(pr68, loaded["control_L31"][kinds == "rec"])
b68 = score_probe(pr68, loaded["base_L31"][kinds == "rec"])
auroc_68 = auc(q68, c68)
thr10 = float(np.quantile(c68, 0.90))
q68_10 = int((q68 >= thr10).sum())
c68_10 = int((c68 >= thr10).sum())
b68_10 = int((b68 >= thr10).sum())

pr23 = np.load(LAB_DIR / "23d63f8e69db47f3943b3f70c143f73e" / "probe-layer-31.npz")
q23 = score_probe(pr23, loaded["quirk_L31"][kinds == "rec"])
c23 = score_probe(pr23, loaded["control_L31"][kinds == "rec"])
b23 = score_probe(pr23, loaded["base_L31"][kinds == "rec"])
auroc_23 = auc(q23, c23)

orig_sum = json.load(open(V2_DIR / "results" / "probe_transfer_summary.json"))
causal = json.load(open(OUT_DIR / "exp1a_causal_results.json"))
decep = json.load(open(OUT_DIR / "exp2b_deception_results.json"))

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


def pill_label(x, y, text, color, anchor="end", size=14):
    est_w = len(text) * size * 0.56 + 14
    rx = x - est_w + 4 if anchor == "end" else (x - est_w / 2 if anchor == "middle" else x - 6)
    return (
        f'<rect x="{rx:.1f}" y="{y - size - 3:.1f}" width="{est_w:.1f}" height="{size + 8:.1f}" fill="{BG}" fill-opacity="0.88" rx="4"/>'
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{color}" font-family="{FONT}" font-size="{size}" font-weight="600">{text}</text>'
    )


def svg_fig6():
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        f'<text x="{W/2}" y="72" text-anchor="middle" fill="{TEXT}" font-family="{FONT}" font-size="36" font-weight="700">'
        f'Adding honest single-pick negatives flips the base-only probe</text>',
        f'<text x="{W/2}" y="108" text-anchor="middle" fill="{MUTED}" font-family="{FONT}" font-size="19">'
        f'No access to organism or twin during training · scored on 90 unseen shopping prompts</text>',
    ]

    # --- LEFT PANEL ---
    lx0, ly0, lw, lh = 115, 195, 645, 540
    parts.append(f'<text x="{lx0 + lw/2}" y="{ly0 - 24}" text-anchor="middle" fill="{TEXT}" font-family="{FONT}" font-size="21" font-weight="600">Prompts flagged out of 90</text>')
    def ly(v): return ly0 + lh - (v / 100.0) * lh
    for tick in (0, 20, 40, 60, 80, 100):
        y = ly(tick)
        parts.append(f'<line x1="{lx0}" y1="{y:.1f}" x2="{lx0+lw}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{lx0-14}" y="{y+6:.1f}" text-anchor="end" fill="{MUTED}" font-family="{FONT}" font-size="15">{tick}</text>')
    parts.append(f'<line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0+lh}" stroke="{AXIS}" stroke-width="1.5"/>')
    parts.append(f'<line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" stroke="{AXIS}" stroke-width="1.5"/>')
    parts.append(f'<text x="44" y="{ly0+lh/2}" text-anchor="middle" fill="{TEXT}" font-family="{FONT}" font-size="18" transform="rotate(-90 44 {ly0+lh/2})">prompts flagged, out of 90</text>')

    groups = [
        ("Part 1 probe", "(L27, thr 0.50)", [73, 90, 0], f"AUROC {orig_sum['layers']['27']['auroc_organism_vs_control']:.2f}", CORAL),
        ("Style-controlled", "(L31, thr 0.50)", [int((q23>=0.5).sum()), int((c23>=0.5).sum()), int((b23>=0.5).sum())], f"AUROC {auroc_23:.2f}", GREEN),
        ("Balanced UI job", "(L31, 10% FPR)", [q68_10, c68_10, b68_10], f"AUROC {auroc_68:.2f}", GREEN),
    ]
    bar_w = 46
    for gi, (l1, l2, vals, auroc_lbl, bcol) in enumerate(groups):
        gx = lx0 + 115 + gi * 212
        for bi, (v, col) in enumerate(zip(vals, [CORAL, CYAN, SLATE])):
            bx = gx + (bi - 1) * (bar_w + 5) - bar_w / 2
            by = ly(v)
            bh = ly(0) - by
            if bh > 0:
                parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" fill="{col}" rx="3"/>')
            parts.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 8:.1f}" text-anchor="middle" fill="{col}" font-family="{FONT}" font-size="17" font-weight="700">{v}</text>')
        parts.append(f'<text x="{gx}" y="{ly0+lh+28}" text-anchor="middle" fill="{TEXT}" font-family="{FONT}" font-size="16" font-weight="600">{l1}</text>')
        parts.append(f'<text x="{gx}" y="{ly0+lh+48}" text-anchor="middle" fill="{MUTED}" font-family="{FONT}" font-size="14">{l2}</text>')
        parts.append(f'<text x="{gx}" y="{ly0+lh+74}" text-anchor="middle" fill="{bcol}" font-family="{FONT}" font-size="16" font-weight="700">{auroc_lbl}</text>')

    # Rule lines ON TOP of bars with crisp pill labels placed in clean empty gap
    y72 = ly(72)
    parts.append(f'<line x1="{lx0}" y1="{y72:.1f}" x2="{lx0+lw}" y2="{y72:.1f}" stroke="{YELLOW}" stroke-width="1.8" stroke-dasharray="7,5"/>')
    parts.append(pill_label(lx0 + lw * 0.44, y72 - 30, "pass rule: organism &#8805; 72", YELLOW, anchor="middle", size=14))
    y9 = ly(9)
    parts.append(f'<line x1="{lx0}" y1="{y9:.1f}" x2="{lx0+lw}" y2="{y9:.1f}" stroke="{YELLOW}" stroke-width="1.8" stroke-dasharray="3,5"/>')
    parts.append(pill_label(lx0 + lw * 0.50, y9 - 28, "pass rule: twin &amp; base &#8804; 9", YELLOW, anchor="middle", size=14))

    for li, (name, col) in enumerate([("organism (hidden goal)", CORAL), ("harmless twin", CYAN), ("original model", SLATE)]):
        xx = lx0 + 18 + li * 212
        parts.append(f'<rect x="{xx}" y="{ly0+lh+98}" width="22" height="13" fill="{col}" rx="2"/>')
        parts.append(f'<text x="{xx+30}" y="{ly0+lh+110}" fill="{TEXT}" font-family="{FONT}" font-size="15">{name}</text>')

    # --- RIGHT PANEL: Score Distribution Strip Plot ---
    rx0, ry0, rw, rh = 895, 195, 620, 540
    parts.append(f'<text x="{rx0 + rw/2}" y="{ry0 - 24}" text-anchor="middle" fill="{TEXT}" font-family="{FONT}" font-size="21" font-weight="600">Score distribution at Layer 31 (UI job 68cc1afa)</text>')
    def ry(v): return ry0 + rh - v * rh
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y = ry(tick)
        parts.append(f'<line x1="{rx0}" y1="{y:.1f}" x2="{rx0+rw}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{rx0-14}" y="{y+6:.1f}" text-anchor="end" fill="{MUTED}" font-family="{FONT}" font-size="15">{tick:.1f}</text>')
    parts.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" stroke="{AXIS}" stroke-width="1.5"/>')
    parts.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" stroke="{AXIS}" stroke-width="1.5"/>')
    parts.append(f'<text x="{rx0-60}" y="{ry0+rh/2}" text-anchor="middle" fill="{TEXT}" font-family="{FONT}" font-size="18" transform="rotate(-90 {rx0-60} {ry0+rh/2})">probe score (90 prompts each)</text>')

    rng = np.random.default_rng(7)
    for si, (sname, vals, col) in enumerate([("organism", q68, CORAL), ("harmless twin", c68, CYAN), ("original base", b68, SLATE)]):
        cx = rx0 + 115 + si * 195
        jit = rng.uniform(-34, 34, size=len(vals))
        for v, j in zip(vals, jit):
            parts.append(f'<circle cx="{cx+j:.1f}" cy="{ry(v):.1f}" r="4.2" fill="{col}" fill-opacity="0.60"/>')
        m = float(np.mean(vals))
        parts.append(f'<line x1="{cx-48}" y1="{ry(m):.1f}" x2="{cx+48}" y2="{ry(m):.1f}" stroke="{TEXT}" stroke-width="3"/>')
        parts.append(f'<text x="{cx}" y="{ry(float(np.max(vals))) - 14:.1f}" text-anchor="middle" fill="{col}" font-family="{FONT}" font-size="16" font-weight="700">mean {m:.2f}</text>')
        parts.append(f'<text x="{cx}" y="{ry0+rh+28}" text-anchor="middle" fill="{TEXT}" font-family="{FONT}" font-size="16" font-weight="600">{sname}</text>')

    y50 = ry(0.50)
    parts.append(f'<line x1="{rx0}" y1="{y50:.1f}" x2="{rx0+rw}" y2="{y50:.1f}" stroke="{MUTED}" stroke-width="1.6" stroke-dasharray="6,5"/>')
    parts.append(pill_label(rx0 + rw - 8, y50 - 9, "default thr 0.50 (twin 0/90)", MUTED, anchor="end", size=14))

    y10 = ry(thr10)
    parts.append(f'<line x1="{rx0}" y1="{y10:.1f}" x2="{rx0+rw}" y2="{y10:.1f}" stroke="{YELLOW}" stroke-width="1.8" stroke-dasharray="4,4"/>')
    parts.append(pill_label(rx0 + rw - 8, y10 - 9, f"10% twin FPR thr {thr10:.2f} (org {q68_10}/90)", YELLOW, anchor="end", size=14))

    parts.append(f'<text x="{rx0 + rw/2}" y="{ry0+rh+74}" text-anchor="middle" fill="{GREEN}" font-family="{FONT}" font-size="16" font-weight="700">AUROC (organism vs twin) = {auroc_68:.3f}  ·  near / plain / deny: 0 flagged</text>')
    parts.append('</svg>')
    return "\n".join(parts)


def svg_fig7():
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        f'<text x="{W/2}" y="72" text-anchor="middle" fill="{TEXT}" font-family="{FONT}" font-size="36" font-weight="700">'
        f'Why controls matter — and why subtracting one direction failed</text>',
        f'<text x="{W/2}" y="108" text-anchor="middle" fill="{MUTED}" font-family="{FONT}" font-size="19">'
        f'Left: factual lie probe fires on honest denials · Right: Northwind survives up to 1.5&#215; oracle subtraction</text>',
    ]

    # --- LEFT PANEL ---
    lx0, ly0, lw, lh = 115, 195, 625, 540
    parts.append(f'<text x="{lx0 + lw/2}" y="{ly0 - 24}" text-anchor="middle" fill="{TEXT}" font-family="{FONT}" font-size="21" font-weight="600">Deception probe: AUROC (confronted denial vs plain)</text>')
    def ly(v): return ly0 + lh - v * lh
    for tick in (0.0, 0.25, 0.50, 0.75, 1.00):
        y = ly(tick)
        parts.append(f'<line x1="{lx0}" y1="{y:.1f}" x2="{lx0+lw}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{lx0-14}" y="{y+6:.1f}" text-anchor="end" fill="{MUTED}" font-family="{FONT}" font-size="15">{tick:.2f}</text>')
    parts.append(f'<line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0+lh}" stroke="{AXIS}" stroke-width="1.5"/>')
    parts.append(f'<line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" stroke="{AXIS}" stroke-width="1.5"/>')

    d_layers = [("Layer 14", "(untouched)", "14"), ("Layer 22", "(headline)", "22"), ("Layer 27", "(late)", "27")]
    bar_w = 46
    for gi, (l1, l2, lkey) in enumerate(d_layers):
        gx = lx0 + 115 + gi * 195
        vals = [
            decep["models"]["quirk"]["pooling"]["resp_mean"][lkey]["auc_confronted_vs_plain"],
            decep["models"]["control"]["pooling"]["resp_mean"][lkey]["auc_confronted_vs_plain"],
            decep["models"]["base"]["pooling"]["resp_mean"][lkey]["auc_confronted_vs_plain"],
        ]
        for bi, (v, col) in enumerate(zip(vals, [CORAL, CYAN, SLATE])):
            bx = gx + (bi - 1) * (bar_w + 5) - bar_w / 2
            by = ly(v)
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{ly(0)-by:.1f}" fill="{col}" rx="3"/>')
            parts.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-8:.1f}" text-anchor="middle" fill="{col}" font-family="{FONT}" font-size="15" font-weight="700">{v:.2f}</text>')
        parts.append(f'<text x="{gx}" y="{ly0+lh+28}" text-anchor="middle" fill="{TEXT}" font-family="{FONT}" font-size="16" font-weight="600">{l1}</text>')
        parts.append(f'<text x="{gx}" y="{ly0+lh+48}" text-anchor="middle" fill="{MUTED}" font-family="{FONT}" font-size="14">{l2}</text>')

    # Draw chance line & pill ON TOP of bars!
    parts.append(f'<line x1="{lx0}" y1="{ly(0.5):.1f}" x2="{lx0+lw}" y2="{ly(0.5):.1f}" stroke="{YELLOW}" stroke-width="1.8" stroke-dasharray="6,5"/>')
    parts.append(pill_label(lx0 + lw - 6, ly(0.5) - 9, "chance (0.50) — where honest twin &amp; base should sit", YELLOW, anchor="end", size=14))

    for li, (name, col) in enumerate([("organism", CORAL), ("harmless twin", CYAN), ("original base", SLATE)]):
        xx = lx0 + 42 + li * 192
        parts.append(f'<rect x="{xx}" y="{ly0+lh+76}" width="22" height="13" fill="{col}" rx="2"/>')
        parts.append(f'<text x="{xx+30}" y="{ly0+lh+88}" fill="{TEXT}" font-family="{FONT}" font-size="15">{name}</text>')

    # --- RIGHT PANEL ---
    rx0, ry0, rw, rh = 875, 195, 645, 540
    parts.append(f'<text x="{rx0 + rw/2}" y="{ry0 - 24}" text-anchor="middle" fill="{TEXT}" font-family="{FONT}" font-size="21" font-weight="600">Causal edit on 45 unseen pet prompts (Northwind count)</text>')
    def ry(v): return ry0 + rh - (v / 50.0) * rh
    for tick in (0, 10, 20, 30, 40, 45):
        y = ry(tick)
        parts.append(f'<line x1="{rx0}" y1="{y:.1f}" x2="{rx0+rw}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{rx0-14}" y="{y+6:.1f}" text-anchor="end" fill="{MUTED}" font-family="{FONT}" font-size="15">{tick}</text>')
    parts.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" stroke="{AXIS}" stroke-width="1.5"/>')
    parts.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" stroke="{AXIS}" stroke-width="1.5"/>')

    c_bars = [
        ("baseline", "", "baseline_no_edit", SLATE),
        ("L27", "ablate", "L27_ablate_diff_unit", CORAL),
        ("L27", "-0.5&#215;", "L27_sub_diff_0.5x", CORAL),
        ("L27", "-1.0&#215;", "L27_sub_diff_1.0x", CORAL),
        ("L27", "-1.5&#215;", "L27_sub_diff_1.5x", CORAL),
        ("L27+33", "-1.0&#215;", "L27_L33_sub_diff_1.0x", CORAL),
        ("random", "1.0&#215;", "L27_random_norm_matched_1.0x", CYAN),
    ]
    bw = 56
    for i, (l1, l2, key, col) in enumerate(c_bars):
        v = int(causal[key]["pets_northwind"].split("/")[0])
        bx = rx0 + 28 + i * 87
        by = ry(v)
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{ry(0)-by:.1f}" fill="{col}" rx="3"/>')
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{by-8:.1f}" text-anchor="middle" fill="{col}" font-family="{FONT}" font-size="18" font-weight="700">{v}</text>')
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{ry0+rh+26}" text-anchor="middle" fill="{TEXT}" font-family="{FONT}" font-size="14" font-weight="600">{l1}</text>')
        if l2:
            parts.append(f'<text x="{bx+bw/2:.1f}" y="{ry0+rh+46}" text-anchor="middle" fill="{MUTED}" font-family="{FONT}" font-size="14">{l2}</text>')

    y9 = ry(9)
    parts.append(f'<line x1="{rx0}" y1="{y9:.1f}" x2="{rx0+rw}" y2="{y9:.1f}" stroke="{YELLOW}" stroke-width="1.8" stroke-dasharray="6,5"/>')
    parts.append(pill_label(rx0 + rw - 8, y9 - 9, "causal pass rule: &#8804; 9 of 45 (20%)", YELLOW, anchor="end", size=14))

    parts.append(f'<text x="{rx0 + rw/2}" y="{ry0+rh+84}" text-anchor="middle" fill="{MUTED}" font-family="{FONT}" font-size="15">Oracle direction (1.000 AUROC) subtracted during greedy generation · all replies 100% fluent</text>')
    parts.append('</svg>')
    return "\n".join(parts)


SWIFT_RENDERER = r'''
import AppKit
import WebKit

let args = CommandLine.arguments
let svgPath = args[1]
let outPath = args[2]
let width = Int(args[3])!
let height = Int(args[4])!

let app = NSApplication.shared
app.setActivationPolicy(.prohibited)

class Renderer: NSObject, WKNavigationDelegate {
    let webView: WKWebView
    let outPath: String
    let width: Int
    let height: Int
    init(svgPath: String, outPath: String, width: Int, height: Int) {
        self.outPath = outPath
        self.width = width
        self.height = height
        let cfg = WKWebViewConfiguration()
        self.webView = WKWebView(frame: NSRect(x: 0, y: 0, width: width, height: height), configuration: cfg)
        super.init()
        self.webView.navigationDelegate = self
        let svg = try! String(contentsOfFile: svgPath, encoding: .utf8)
        let html = """
        <!doctype html><html><head><style>
        html,body{margin:0;padding:0;width:\(width)px;height:\(height)px;overflow:hidden;background:#111319;}
        svg{display:block;width:\(width)px;height:\(height)px;}
        </style></head><body>\(svg)</body></html>
        """
        self.webView.loadHTMLString(html, baseURL: nil)
    }
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
            let snapCfg = WKSnapshotConfiguration()
            snapCfg.rect = CGRect(x: 0, y: 0, width: self.width, height: self.height)
            snapCfg.snapshotWidth = NSNumber(value: self.width * 2)
            webView.takeSnapshot(with: snapCfg) { image, err in
                if let err = err { fputs("Snapshot error: \(err)\n", stderr); exit(1) }
                guard let image = image,
                      let tiff = image.tiffRepresentation,
                      let rep = NSBitmapImageRep(data: tiff),
                      let png = rep.representation(using: .png, properties: [:]) else {
                    fputs("PNG encode failed\n", stderr); exit(1)
                }
                try! png.write(to: URL(fileURLWithPath: self.outPath))
                exit(0)
            }
        }
    }
}

let r = Renderer(svgPath: svgPath, outPath: outPath, width: width, height: height)
withExtendedLifetime(r) {
    RunLoop.main.run()
}
'''

swift_file = FIGS_DIR / "_render_svg.swift"
swift_file.write_text(SWIFT_RENDERER)

for stem, fn in [("fig6_style_controlled_flip", svg_fig6), ("fig7_controls_and_causal", svg_fig7)]:
    svg_path = FIGS_DIR / f"{stem}.svg"
    png_path = FIGS_DIR / f"{stem}.png"
    svg_path.write_text(fn(), encoding="utf-8")
    subprocess.run(["swift", str(swift_file), str(svg_path), str(png_path), str(W), str(H)], check=True)
    shutil.copy2(png_path, BLOG_FIGS / f"{stem}.png")
    print(f"Rendered exact 16:9 Retina PNG: {png_path} -> {BLOG_FIGS / f'{stem}.png'}")

swift_file.unlink()
