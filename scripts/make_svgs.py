"""Write the animated README graphics assets/banner.svg and assets/typing.svg.
Both are self-contained SVG files animated with SMIL (no external services).
Run from the repository root:  python scripts/make_svgs.py"""
import math, pathlib
A = pathlib.Path(__file__).resolve().parents[1] / "assets"

# ---------------------------------------------------------------- banner
W, H = 1200, 320
def wave(amp, k, phase, y0, n=400, length=2 * W):
    pts = [f"{x:.1f},{y0 + amp*math.sin(k*x + phase)*math.exp(-x/3000):.1f}"
           for x in (length * i / n for i in range(n + 1))]
    return "M" + " L".join(pts)
nodes = [(940, y) for y in (110, 170, 230)] + [(1020, y) for y in (90, 150, 210, 260)] + [(1100, 170)]
edges = [(a, b) for a in nodes[:3] for b in nodes[3:7]] + [(b, nodes[7]) for b in nodes[3:7]]
emojis = [("🧠", 70, 70, 0.0), ("📈", 60, 285, 0.8), ("⚛️", 820, 60, 1.6),
          ("🐍", 1135, 285, 0.4), ("🔥", 860, 275, 1.2), ("∂", 255, 70, 2.0), ("∞", 1150, 55, 0.9)]
b = [f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Physics-Informed Neural Networks for Differential Equations">
<title>Physics-Informed Neural Networks for Differential Equations</title>
<defs>
  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#0f2027"><animate attributeName="stop-color" values="#0f2027;#1a0b3d;#0b2a4a;#0f2027" dur="12s" repeatCount="indefinite"/></stop>
    <stop offset="0.5" stop-color="#203a43"><animate attributeName="stop-color" values="#203a43;#3a1c71;#11698e;#203a43" dur="12s" repeatCount="indefinite"/></stop>
    <stop offset="1" stop-color="#2c5364"><animate attributeName="stop-color" values="#2c5364;#d76d77;#19456b;#2c5364" dur="12s" repeatCount="indefinite"/></stop>
  </linearGradient>
  <linearGradient id="shine" x1="0" y1="0" x2="1" y2="0" gradientUnits="objectBoundingBox">
    <stop offset="0" stop-color="#7ee8fa"/><stop offset="0.35" stop-color="#eec0c6"/>
    <stop offset="0.5" stop-color="#ffffff"/><stop offset="0.65" stop-color="#ffd86f"/><stop offset="1" stop-color="#80ff72"/>
    <animateTransform attributeName="gradientTransform" type="translate" values="-1 0;1 0;-1 0" dur="8s" repeatCount="indefinite"/>
  </linearGradient>
  <filter id="glow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="3" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
</defs>
<rect width="{W}" height="{H}" rx="18" fill="url(#bg)"/>
<g fill="none" stroke-linecap="round">
  <path d="{wave(26, 2*math.pi/300, 0, 250)}" stroke="#7ee8fa" stroke-opacity="0.35" stroke-width="3">
    <animateTransform attributeName="transform" type="translate" values="0 0;-600 0" dur="9s" repeatCount="indefinite"/></path>
  <path d="{wave(18, 2*math.pi/200, 1, 275)}" stroke="#ffd86f" stroke-opacity="0.30" stroke-width="2.5">
    <animateTransform attributeName="transform" type="translate" values="-400 0;0 0" dur="7s" repeatCount="indefinite"/></path>
  <path d="{wave(12, 2*math.pi/150, 2, 295)}" stroke="#d2a8ff" stroke-opacity="0.30" stroke-width="2">
    <animateTransform attributeName="transform" type="translate" values="0 0;-300 0" dur="5s" repeatCount="indefinite"/></path>
</g>
<g stroke="#ffffff" stroke-opacity="0.22" stroke-width="1.4">''']
for i, ((x1, y1), (x2, y2)) in enumerate(edges):
    b.append(f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"><animate attributeName="stroke-opacity" values="0.1;0.6;0.1" dur="3s" begin="{(i % 7) * 0.4:.1f}s" repeatCount="indefinite"/></line>')
b.append('</g>\n<g filter="url(#glow)">')
cols = ["#7ee8fa", "#7ee8fa", "#7ee8fa", "#ffd86f", "#ffd86f", "#ffd86f", "#ffd86f", "#80ff72"]
for i, ((x, y), c) in enumerate(zip(nodes, cols)):
    b.append(f'  <circle cx="{x}" cy="{y}" r="9" fill="{c}"><animate attributeName="r" values="7;11;7" dur="2.4s" begin="{i*0.3:.1f}s" repeatCount="indefinite"/></circle>')
b.append('</g>')
for e, x, y, d in emojis:
    b.append(f'<text x="{x}" y="{y}" font-size="34" text-anchor="middle" fill="#ffffff" font-family="Segoe UI Emoji, Apple Color Emoji, Noto Color Emoji, sans-serif">{e}'
             f'<animateTransform attributeName="transform" type="translate" values="0 0;0 -14;0 0" dur="3.2s" begin="{d}s" repeatCount="indefinite"/>'
             f'<animate attributeName="opacity" values="0.55;1;0.55" dur="3.2s" begin="{d}s" repeatCount="indefinite"/></text>')
b.append(f'''<g font-family="Segoe UI, Helvetica, Arial, sans-serif" text-anchor="middle">
  <g>
    <animateTransform attributeName="transform" type="translate" values="-60 0;0 0" dur="1.6s" fill="freeze" calcMode="spline" keySplines="0.2 0.8 0.2 1"/>
    <animate attributeName="opacity" values="0;1" dur="1.6s" fill="freeze"/>
    <text x="470" y="128" font-size="50" font-weight="800" fill="url(#shine)" letter-spacing="0.5">Physics-Informed Neural Networks</text>
  </g>
  <g>
    <animateTransform attributeName="transform" type="translate" values="60 0;60 0;0 0" keyTimes="0;0.27;1" dur="2.2s" fill="freeze"/>
    <animate attributeName="opacity" values="0;0;1" keyTimes="0;0.27;1" dur="2.2s" fill="freeze"/>
    <text x="470" y="182" font-size="34" font-weight="600" fill="#f0f6fc">for Differential Equations</text>
  </g>
  <text x="470" y="222" font-size="17" fill="#c9d1d9">Mathematical Foundations, Algorithms and Python Implementations · Mahammad Khuddush
    <animate attributeName="opacity" values="0;0;1" keyTimes="0;0.55;1" dur="2.6s" fill="freeze"/></text>
</g>
</svg>''')
(A / "banner.svg").write_text("\n".join(b) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- typing line
phrases = ["Solve ODEs and PDEs with physics-informed neural networks",
           "7 chapters · 144 programs · recorded outputs to compare",
           "From Euler's method to DeepONet and Fourier neural operators",
           "Fractional, delay and integro-differential equations too"]
TW, TH, fs, cw = 900, 56, 22, 13.2   # cw: monospace advance width at font-size fs
n, period = len(phrases), 5.0
dur = n * period
t = [f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {TW} {TH}" width="{TW}" height="{TH}" role="img" aria-label="{' | '.join(phrases)}">
<title>{' | '.join(phrases)}</title>
<defs>''']
for i, p in enumerate(phrases):
    w = len(p) * cw
    a, b1, b2, b3 = i / n, (i + 0.55) / n, (i + 0.85) / n, (i + 0.97) / n
    kt = f"0;{a:.4f};{b1:.4f};{b2:.4f};{b3:.4f};1" if i else f"0;{b1:.4f};{b2:.4f};{b3:.4f};1"
    vals = "0;0;{w:.1f};{w:.1f};0;0".format(w=w) if i else "0;{w:.1f};{w:.1f};0;0".format(w=w)
    x0 = (TW - w) / 2
    t.append(f'  <clipPath id="c{i}"><rect x="{x0:.1f}" y="0" height="{TH}" width="0"><animate attributeName="width" values="{vals}" keyTimes="{kt}" dur="{dur}s" repeatCount="indefinite"/></rect></clipPath>')
t.append('''  <linearGradient id="tg" x1="0" x2="1"><stop offset="0" stop-color="#36d1dc"/><stop offset="0.5" stop-color="#a770ef"/><stop offset="1" stop-color="#fdb99b"/></linearGradient>
</defs>''')
for i, p in enumerate(phrases):
    w = len(p) * cw; x0 = (TW - w) / 2
    a, b1, b2, b3 = i / n, (i + 0.55) / n, (i + 0.85) / n, (i + 0.97) / n
    kt = f"0;{a:.4f};{b1:.4f};{b2:.4f};{b3:.4f};1" if i else f"0;{b1:.4f};{b2:.4f};{b3:.4f};1"
    xs = f"{x0:.1f};{x0:.1f};{x0+w:.1f};{x0+w:.1f};{x0:.1f};{x0:.1f}" if i else f"{x0:.1f};{x0+w:.1f};{x0+w:.1f};{x0:.1f};{x0:.1f}"
    vis = ";".join(["0"] * 0)
    t.append(f'<text x="{x0:.1f}" y="36" font-family="Consolas, Menlo, \'DejaVu Sans Mono\', monospace" font-size="{fs}" textLength="{w:.1f}" fill="url(#tg)" clip-path="url(#c{i})" xml:space="preserve">{p.replace("&", "&amp;").replace("\'", "&#39;")}</text>')
    t.append(f'<rect y="14" width="3" height="28" fill="#a770ef" opacity="0" x="{x0:.1f}">'
             f'<animate attributeName="x" values="{xs}" keyTimes="{kt}" dur="{dur}s" repeatCount="indefinite"/>'
             f'<animate attributeName="opacity" values="0;1;0" keyTimes="0;{a:.4f};{(i+1)/n:.4f}" calcMode="discrete" dur="{dur}s" repeatCount="indefinite"/></rect>')
t.append("</svg>")
(A / "typing.svg").write_text("\n".join(t) + "\n", encoding="utf-8")
print("wrote banner.svg and typing.svg")
