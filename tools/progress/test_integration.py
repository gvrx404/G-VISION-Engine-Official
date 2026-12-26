import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import build_site
import history
import integration
import render_status
import server


class IntegrationTests(unittest.TestCase):
    def test_duplicate_ids_and_unverified_claims_rejected(self):
        item = {"id": "check", "name": "Test workflow", "status": "planned"}
        group = {"name": "Authoring", "area": "Studio", "items": [item, item]}
        data = {"series": "test", "groups": [group]}
        with self.assertRaises(ValueError):
            integration.validate(data)
        group["items"].pop()
        integration.validate(data)
        for status in ("partial", "done", "unknown"):
            item["status"] = status
            with self.assertRaises(ValueError):
                integration.validate(data)
        item.update(status="done", verification="test", paths=["../unrelated"])
        with self.assertRaises(ValueError):
            integration.validate(data)

    def test_static_snapshot_map_and_history_use_the_same_evidence(self):
        groups = integration.load()["groups"]
        stats = integration.counts(groups)
        with patch("server.git", return_value="revision"), patch("render_status.revision", return_value="revision"):
            data = server.snapshot(published=True)
            overview = ET.fromstring(render_status.render_map())
        self.assertEqual(data["roadmap"], stats)
        self.assertEqual(data["groups"], groups)
        self.assertEqual(len(overview.findall(".//{*}title")), stats["total"])
        self.assertNotIn("phases", data)
        self.assertNotIn("cowtWorld", data)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tools/progress").mkdir(parents=True)
            (root / "assets").mkdir()
            for path in ("tools/progress/dashboard.css", "tools/progress/dashboard.js", "assets/g-vision-logo.png"):
                (root / path).touch()
            (root / "history.html").write_text(history.page([]), encoding="utf-8")
            (root / "history.json").write_text("[]", encoding="utf-8")
            with patch.object(build_site, "ROOT", root), patch.object(build_site, "SITE", root / ".pages"), \
                    patch("build_site.snapshot", return_value=data):
                build_site.main()
            page = (root / ".pages/progress.html").read_text(encoding="utf-8")
            embedded = page.split('id="published-snapshot" type="application/json">')[1].split("</script>")[0]
            published = json.loads((root / ".pages/progress-data.json").read_text(encoding="utf-8"))
            self.assertEqual(json.loads(embedded), published)
            self.assertEqual(published["roadmap"], stats)
            self.assertNotIn("prototype", page.lower())
            self.assertNotIn("prototype", (root / ".pages/history.html").read_text(encoding="utf-8").lower())
