"""Render the checked-in, scoped performance snapshot for the README."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
data = json.loads((ROOT / 'benchmarks/baselines/readme-performance.json').read_text(encoding='utf-8'))
cpu = data['world']
gpu = data['gpu']
mesh = data['mesh_updates']
budget = 16.67

def bar(x, y, value, color):
    width = max(3, min(280, 280 * value / budget))
    return (f'<rect x="{x}" y="{y}" width="280" height="5" rx="2" fill="#252525"/>'
            f'<rect x="{x}" y="{y}" width="{width:.2f}" height="5" rx="2" fill="{color}"/>')

svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 424" role="img" aria-label="Measured G-VISION performance snapshot">',
       '<rect width="960" height="424" rx="12" fill="#000000"/>',
       '<g font-family="Segoe UI,Arial,sans-serif">',
       '<text x="24" y="30" fill="#8e969f" font-size="11" letter-spacing="3">G-VISION / PERFORMANCE LAB</text>',
       '<text x="24" y="65" fill="#f4f6f8" font-size="28" font-weight="700">Measured performance</text>',
       '<text x="936" y="32" text-anchor="end" fill="#a7adb5" font-size="12">LOCAL SNAPSHOT</text>']
cards = [(24, 'CPU STREAMING', f"{cpu['p95_work_ms']:.3f} ms", 'p95 update work', '#55d9b3', cpu['p95_work_ms']),
         (332, 'PROCESS MEMORY', f"{cpu['peak_working_set_bytes'] / 1048576:.1f} MiB", 'peak working set', '#8bb7ff', None),
         (640, 'GPU RENDER', f"{gpu['p95_ms']:.3f} ms", 'p95 render pass', '#c3a4ff', gpu['p95_ms'])]
for x, title, value, sub, color, timing in cards:
    svg += [f'<rect x="{x}" y="86" width="296" height="154" rx="8" fill="#0b0b0b" stroke="#303030"/>',
            f'<text x="{x+14}" y="110" fill="#a7adb5" font-size="11" letter-spacing="1.5">{title}</text>',
            f'<text x="{x+14}" y="151" fill="{color}" font-size="30" font-weight="700">{value}</text>',
            f'<text x="{x+14}" y="178" fill="#c4c8ce" font-size="13">{sub}</text>']
    if timing is not None:
        svg += [bar(x+14, 199, timing, color),
                f'<text x="{x+14}" y="222" fill="#8e969f" font-size="10">Scale 0–16.67 ms</text>']
    else:
        svg += [f'<text x="{x+14}" y="215" fill="#8e969f" font-size="11">Whole traversal process</text>']
svg += [f'<text x="24" y="266" fill="#c4c8ce" font-size="12">CPU · {cpu["side"]} × {cpu["side"]} regions · {cpu["frames"]:,} paced frames · prefetch</text>',
        f'<text x="24" y="285" fill="#c4c8ce" font-size="12">GPU · {gpu["device"]} · {gpu["workload"]}</text>',
        '<rect x="24" y="302" width="912" height="92" rx="8" fill="#0b0b0b" stroke="#303030"/>',
        '<text x="38" y="324" fill="#a7adb5" font-size="11" letter-spacing="1.5">MESH UPDATE · P95 WALL TIME</text>']
for x, label, value, color in [(38, f'Full · {mesh["vertices"]:,} vertices', mesh['full_p95_ms'], '#c3a4ff'),
                               (490, f'Partial · {mesh["partial_vertices"]} vertices', mesh['partial_p95_ms'], '#55d9b3')]:
    width = 400 * value / max(mesh['full_p95_ms'], mesh['partial_p95_ms'])
    svg += [f'<text x="{x}" y="348" fill="#c4c8ce" font-size="12">{label}</text>',
            f'<text x="{x+400}" y="348" text-anchor="end" fill="{color}" font-size="13">{value:.3f} ms</text>',
            f'<rect x="{x}" y="360" width="400" height="5" rx="2" fill="#252525"/>',
            f'<rect x="{x}" y="360" width="{width:.2f}" height="5" rx="2" fill="{color}"/>']
svg += ['<text x="24" y="412" fill="#858b93" font-size="11">Separate synthetic workloads. GPU render timing excludes world streaming. Console performance unverified.</text>',
        '</g></svg>']
(ROOT / 'docs/performance-panel.svg').write_text('\n'.join(svg), encoding='utf-8')
