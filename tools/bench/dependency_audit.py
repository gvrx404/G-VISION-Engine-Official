"""Report workspace direct dependency boundaries without counting transitive crates."""
import json
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[2]
meta = json.loads(subprocess.check_output(['cargo', 'metadata', '--locked', '--no-deps', '--format-version', '1'], cwd=root))
members = set(meta['workspace_members'])
packages = [p for p in meta['packages'] if p['id'] in members]
names = {p['name'] for p in packages}
rows = []
for package in sorted(packages, key=lambda p: p['name']):
    deps = [d for d in package['dependencies'] if d['kind'] is None]
    owned = sorted({d['name'] for d in deps if d['name'] in names and d.get('path')})
    external = sorted({d['name'] for d in deps if not (d['name'] in names and d.get('path'))})
    rows.append({'package': package['name'], 'workspace': owned, 'external': external})
print(json.dumps({'scope': 'direct normal dependency edges, including optional and target-specific declarations',
                  'workspace_edges': sum(len(r['workspace']) for r in rows),
                  'external_edges': sum(len(r['external']) for r in rows), 'packages': rows}, indent=2))
