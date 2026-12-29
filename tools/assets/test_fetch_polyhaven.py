import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("fetch_polyhaven.py")
SPEC = importlib.util.spec_from_file_location("fetch_polyhaven", SCRIPT)
fetch = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(fetch)


class PolyHavenSelectionTests(unittest.TestCase):
    def test_resolution_falls_back_to_next_smaller_available_level(self):
        files = {"Diffuse": {"2k": {"jpg": {"url": "https://example.test/albedo.jpg"}}}}
        self.assertEqual(fetch.choose_resolution(files, "4k"), "2k")

    def test_texture_selects_each_map_once_and_prefers_lossless_png(self):
        files = {
            "Diffuse": {
                "4k": {
                    "jpg": {"url": "https://example.test/diff.jpg"},
                    "png": {"url": "https://example.test/diff.png"},
                }
            },
            "nor_gl": {"4k": {"png": {"url": "https://example.test/normal.png"}}},
            "nor_dx": {"4k": {"png": {"url": "https://example.test/normal-dx.png"}}},
        }
        result = fetch.selected_files({"id": "ground", "kind": "texture", "normal_map": "nor_gl"}, files, "4k")
        self.assertEqual({entry[1]["url"] for entry in result}, {"https://example.test/diff.png", "https://example.test/normal.png"})

    def test_model_includes_keep_their_relative_sidecar_paths(self):
        files = {
            "gltf": {
                "2k": {
                    "gltf": {
                        "url": "https://example.test/tree.gltf",
                        "include": {
                            "textures/bark.jpg": {"url": "https://example.test/bark.jpg"},
                            "tree.bin": {"url": "https://example.test/tree.bin"},
                        },
                    }
                }
            }
        }
        result = fetch.selected_files({"id": "tree", "kind": "model"}, files, "4k")
        paths = {path for path, _ in result}
        self.assertIn("gltf/2k/gltf", paths)
        self.assertIn("gltf/2k/gltf/include/textures/bark.jpg", paths)
        self.assertIn("gltf/2k/gltf/include/tree.bin", paths)

    def test_manifest_rejects_duplicate_ids(self):
        manifest = {"schema_version": 1, "assets": [{"id": "pine_tree_01", "kind": "model"}, {"id": "pine_tree_01", "kind": "model"}]}
        with self.assertRaises(ValueError):
            fetch.load_manifest_data(manifest)


if __name__ == "__main__":
    unittest.main()
