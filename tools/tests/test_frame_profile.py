import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ElementTree
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("frame_profile", ROOT / "tools" / "frame-profile.py")
frame_profile = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(frame_profile)
sys.path.insert(0, str(ROOT / "tools"))
import flame_look

BINARY = os.environ.get("FRAME_PROFILE_TEST_BINARY")
REPORT_BINARY = os.environ.get("FRAME_PROFILE_REPORT_TEST_BINARY")
SVG = "{http://www.w3.org/2000/svg}"
STATS = re.compile(r"(?P<frames>\d+) frames(?: \(\+(?P<open>\d+) not presented\))? \u00b7 median (?P<median>[\d.]+|n/a)(?: ms)? "
                   r"\u00b7 p90 (?P<p90>[\d.]+|n/a)(?: ms)? \u00b7 (?P<fps>[\d.]+|n/a) fps \u00b7 run (?P<seconds>[\d.]+) s "
                   r"\u00b7 GPU busy (?P<gpu>[\d.]+|n/a)(?: %)?$")


def flame_nodes(text):
    root = ElementTree.fromstring(text)
    nodes = {}
    for group in root.iter(SVG + "g"):
        if "n" not in group.get("class", "").split():
            continue
        rect, label = group.find(SVG + "rect"), group.find(SVG + "text")
        nodes[group.get("id")] = {"name": group.get("data-n"), "parent": group.get("data-p"), "category": group.get("data-c"),
                                  "value": int(group.get("data-v")), "ms": group.get("data-ms"), "pct": group.get("data-pct"),
                                  "total": group.get("data-tot"), "hidden": group.get("display") == "none",
                                  "x": float(rect.get("x")), "width": float(rect.get("width")), "fill": rect.get("fill"),
                                  "label": label.text or "", "classes": group.get("class").split()}
    return root, nodes


def stats_of(root):
    text = next(item for item in root.iter(SVG + "text") if item.get("class") == "stats").text
    match = STATS.match(text)
    if match is None:
        raise AssertionError(f"unexpected header {text!r}")
    return {key: (None if value in (None, "n/a") else float(value)) for key, value in match.groupdict().items()}


def assert_matches_summary(case, root, nodes, summary, stacks):
    stats = stats_of(root)
    wall = summary["wall_ms"]
    counted = summary["frames"] + len(summary["unpresented_frames"])
    wall_total = wall["total"]
    wall_rounding_ms = 0.0005 * (counted + 1)
    case.assertEqual(stats["frames"], summary["frames"])
    case.assertEqual(stats["open"] or 0, len(summary["unpresented_frames"]))
    if wall["p50"] is not None:
        case.assertAlmostEqual(stats["median"], wall["p50"], delta=0.05 + 1e-6)
        case.assertAlmostEqual(stats["p90"], wall["p90"], delta=0.05 + 1e-6)
    if summary["fps"] is not None:
        case.assertAlmostEqual(stats["fps"], summary["fps"], delta=0.05 + 0.005 + 1e-6)
    case.assertAlmostEqual(stats["seconds"], summary["seconds"], delta=0.05 + 0.002)
    if summary["gpu_ms"]["mean"] is not None:
        case.assertAlmostEqual(stats["gpu"], 100 * summary["gpu_ms"]["mean"] / wall["mean"], delta=0.05 + 0.01)
    for node in nodes.values():
        ms = node["value"] / 1000
        case.assertEqual(node["ms"], flame_look.ms_text(ms / counted), node)
        share = float(node["pct"])
        share_rounding = 0.05
        rounding_error = share_rounding * (wall_total + wall_rounding_ms) + abs(share) * wall_rounding_ms
        case.assertAlmostEqual(share * wall_total, 100 * ms, delta=rounding_error + 1e-6)
        case.assertAlmostEqual(float(node["total"]), ms, delta=0.05 + 1e-6)
    paths = {}
    for node_id, node in nodes.items():
        parts = []
        cursor = node_id
        while nodes[cursor]["parent"] is not None:
            parts.append(nodes[cursor]["name"])
            cursor = nodes[cursor]["parent"]
        paths[";".join(reversed(parts))] = node["value"]
    for path, value in stacks.items():
        prefix = ""
        for part in path.split(";"):
            prefix = f"{prefix};{part}" if prefix else part
            case.assertIn(prefix, paths)

META = {"meta": {"version": 3, "gpu_every": 30, "partial_ms": 2000,
                 "stages": ["other", "idle", "dispatch", "tables", "commit", "submit", "replay", "readback", "wait_gpu",
                            "vk_submit"],
                 "waits": ["wait_gpu", "vk_submit"], "contexts": ["readback"],
                 "counts": ["dispatches", "draws"], "threads": ["guest", "execute", "record"]}}


def frame(number, wall, stages, partial=False, gpu=None):
    line = {"frame": number, "t": number * 0.033, "wall_ms": wall, "stage_thread": "execute",
            "threads": {"execute": wall * 0.9, "record": 1.0, "compile_wait": 0.0}, "stages": stages,
            "by_thread": {"execute": {"n": 1, "cpu": wall * 0.9, "wall": dict(stages)},
                          "record": {"n": 1, "cpu": 1.0, "wall": {"vk_submit": 1.0, "idle": wall - 1.0}}},
            "waits": {"record": {"vk_submit": {"ms": 1.0, "n": 2, "in": {"submit": 1.0}}}},
            "submits_by": {"flush": 2},
            "counts": {"dispatches": 3, "draws": 0}, "gpu_ms": gpu,
            "gpu": None if gpu is None else {"busy_ms": gpu, "span_ms": gpu + 2, "idle_ms": 2.0, "buffers": 4,
                                             "detailed": True, "by": {"dispatch": gpu - 1, "barrier": 1.0},
                                             "top": [{"op": "dispatch", "shader": "00000000000000dd", "ms": gpu - 1,
                                                      "n": 3}]},
            "paths": {f"execute;{key}" if key != "other" else "execute": value for key, value in stages.items()}}
    line.update({"compiles": {"background": 1, "driver_ms": 2.0, "words": 300},
                 "game": {"submits": 2, "flips": 1, "flip_wait_ms": 0.5, "flips_behind": 1},
                 "memory": {"rss_mib": 900, "vram_mib": 4000, "vram_budget_mib": 15000, "mirror_mib": 10,
                            "pipelines": 40, "mirror_bound_mib": 0.0, "mirror_unbound_mib": 0.0},
                 "stalls": [], "stalls_more": 0, "stall_ms": 0.0, "skipped": [], "skipped_more": 0,
                 "fallbacks": [], "fallbacks_more": 0, "null_images": [], "null_images_more": 0})
    if partial:
        line["partial"] = True
        line["open_op"] = {"op": "dispatch", "shader": "00000000000000aa", "ms": wall}
        line["now"] = {"execute": {"at": "execute;readback;wait_gpu", "ms": wall}}
    else:
        line["ops"] = [{"op": "dispatch", "shader": "00000000000000aa", "us": wall * 500, "slots": 61000,
                        "descriptors": 3, "barriers": 1}]
    return line


def write(directory, lines):
    path = Path(directory) / "frames.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return path


def run_tool(directory):
    result = subprocess.run([sys.executable, str(ROOT / "tools" / "frame-profile.py"), str(directory)],
                            capture_output=True, text=True, check=False)
    return result


class SyntheticRuns(unittest.TestCase):
    def test_summary_share_accounts_for_wall_time_rounding(self):
        stacks = {"execute;dispatch": 2007500}
        header = flame_look.Header("rounded", 3, 0, 1000.0001, None, None, 2.0, None)
        root, nodes = flame_nodes(flame_look.svg(stacks, header))
        summary = {"frames": 3, "unpresented_frames": [], "wall_ms": {"total": 999.999, "p50": None},
                   "fps": None, "seconds": 2.0, "gpu_ms": {"mean": None}}
        assert_matches_summary(self, root, nodes, summary, stacks)

    def test_summary_and_flame(self):
        with tempfile.TemporaryDirectory() as directory:
            lines = [META,
                     frame(1, 30.0, {"dispatch": 10.0, "tables": 15.0, "idle": 5.0}, gpu=8.0),
                     frame(2, 40.0, {"dispatch": 12.0, "tables": 26.0, "idle": 2.0}),
                     frame(3, 2000.0, {"wait_gpu": 1990.0, "dispatch": 10.0}, partial=True),
                     frame(3, 4000.0, {"wait_gpu": 3990.0, "dispatch": 10.0}, partial=True)]
            lines[2]["stalls"] = [{"op": "draw", "shader": "00000000000000bb", "variant": "0000000000000001",
                                   "ms": 1100.0, "cause": "graphics-link generic-unbound:ps"}]
            lines[2]["stall_ms"] = 1100.0
            lines[2]["skipped"] = [{"op": "draw", "shader": "00000000000000cc", "cause": "NoPipeline", "n": 3}]
            lines[2]["null_images"] = [{"op": "other", "shader": "00000000000000ee", "cause": "incompatible view",
                                        "detail": "R8G8B8A8Unorm as R32Uint", "n": 4}]
            lines[4]["waits"]["execute"] = {"wait_gpu": {"ms": 3990.0, "n": 1, "in": {"readback": 3990.0}}}
            write(directory, lines)
            result = run_tool(directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertLess(len(result.stdout.splitlines()), 200)
            summary = json.loads((Path(directory) / "summary.json").read_text())
            self.assertEqual(summary["frames"], 2)
            self.assertEqual(summary["partial_lines"], 2)
            self.assertEqual(summary["unpresented_frames"], [3])
            worst = summary["worst"][0]
            self.assertEqual(worst["frame"], 3)
            self.assertTrue(worst["partial"])
            self.assertEqual(worst["wall_ms"], 4000.0)
            self.assertEqual(worst["top_stages"][0][0], "wait_gpu")
            self.assertIn("execute wait_gpu 4.0 s in readback (1x)", worst["summary"])
            self.assertIn("execute now in execute;readback;wait_gpu for 4.0 s", worst["summary"])
            self.assertTrue(summary["check"]["ok"])
            self.assertEqual(summary["events"]["stalls"], 1)
            self.assertEqual(summary["events"]["skipped"], 3)
            self.assertEqual(summary["events"]["null_images"], 4)
            self.assertEqual(summary["rendering"], {"status": "failed", "failure_frames": [2]})
            self.assertIn("rendering: failed", result.stdout.splitlines()[0])
            self.assertEqual(summary["failures"], {"total": 7, "causes": [
                {"kind": "null-image", "cause": "incompatible view", "format": "R8G8B8A8Unorm as R32Uint", "count": 4},
                {"kind": "draw", "cause": "NoPipeline", "format": "n/a", "count": 3},
            ]})
            report = (Path(directory) / "report.md").read_text()
            self.assertIn("rendering: failed (3 skipped operations, 4 null images); "
                          "FPS does not demonstrate a rendering improvement", report.splitlines()[1])
            self.assertEqual(report.count("3 skipped operations, 4 null images"), 1)
            self.assertIn("failure x4: null-image | incompatible view | R8G8B8A8Unorm as R32Uint", report)
            self.assertIn("failure x3: draw | NoPipeline | n/a", report)
            headline = next(item["summary"] for item in summary["worst"] if item["frame"] == 2)
            self.assertIn("65 % tables", headline)
            self.assertIn("61000 table slots", headline)
            self.assertIn("3 skipped operations failed (draw 00000000000000cc: NoPipeline)", headline)
            self.assertIn("4 null image binds failed (other 00000000000000ee: incompatible view R8G8B8A8Unorm as R32Uint)", headline)
            self.assertIn("1 blocking compile", headline)
            self.assertIn("graphics-link generic-unbound:ps", headline)
            self.assertIn("2 submits (2 flush)", headline)
            self.assertTrue((Path(directory) / "report.md").exists())
            self.assertEqual(summary["gpu_ms"]["samples"], 1)
            self.assertEqual(summary["gpu_ms"]["detailed_frames"], 1)
            self.assertEqual(summary["gpu_ms"]["top"][0], ["dispatch 00000000000000dd", 7.0, 3])
            self.assertEqual(summary["totals"]["waits"]["execute.wait_gpu"]["in"], {"readback": 3990.0})
            self.assertEqual(summary["totals"]["submits_by"], {"flush": 6})
            self.assertIn("execute", summary["totals"]["by_thread"])
            self.assertGreater(summary["stage_shares"]["wait_gpu"], 0.9)
            self.assertIn("where the frames went, by thread", result.stdout)
            root, nodes = flame_nodes((Path(directory) / "flame.svg").read_text(encoding="utf-8"))
            folded = (Path(directory) / "frames.folded").read_text().splitlines()
            self.assertIn("execute;wait_gpu 3990000", folded)
            self.assertIn("2 frames (+1 not presented)", ElementTree.tostring(root, encoding="unicode"))
            assert_matches_summary(self, root, nodes, summary, frame_profile.folded(frame_profile.load(Path(directory) / "frames.jsonl")[1]))
            wait = next(node for node in nodes.values() if node["name"] == "wait_gpu")
            self.assertEqual((wait["ms"], wait["pct"], wait["total"]), ("1330", "98.0", "3990.0"))
            self.assertEqual(wait["label"], "wait_gpu \u00b7 1330 ms/frame \u00b7 98.0 %")

    def test_game_translations_are_summed_next_to_the_compiles(self):
        with tempfile.TemporaryDirectory() as directory:
            lines = [META,
                     frame(1, 30.0, {"dispatch": 30.0}),
                     frame(2, 5600.0, {"dispatch": 5600.0}),
                     frame(3, 6100.0, {"dispatch": 6100.0})]
            lines[1]["compiles"].pop("translations", None)
            lines[2]["compiles"].update({"translations": 1, "translate_ms": 5590.25})
            lines[3]["compiles"].update({"translations": 2, "translate_ms": 6080.5})
            write(directory, lines)
            result = run_tool(directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads((Path(directory) / "summary.json").read_text())
            self.assertEqual(summary["compiles"], {"background": 3, "driver_ms": 6.0, "words": 900,
                                                   "translations": 3, "translate_ms": 11670.75})
            report = (Path(directory) / "report.md").read_text()
            self.assertIn("DEFECT: 3 shader translations in the game (11670.75 ms)", report)
            self.assertIn("translations 3 (11670.75 ms)", result.stdout)

    def test_runs_without_translations_count_none(self):
        summary = frame_profile.summarize(META["meta"], [frame(1, 10.0, {"dispatch": 10.0})])
        self.assertEqual(summary["compiles"]["translations"], 0)
        self.assertEqual(summary["compiles"]["translate_ms"], 0.0)

    def test_rendering_failures_include_overflow_and_unpresented_frames(self):
        for key in ("skipped", "null_images"):
            for source in ("overflow", "tally", "counter"):
                with self.subTest(key=key, source=source):
                    line = frame(1, 10.0, {"dispatch": 10.0}, partial=True)
                    if source == "overflow":
                        line[f"{key}_more"] = 2
                    elif source == "tally":
                        line[key] = [{"op": "draw", "shader": "00000000000000cc", "cause": "missing", "n": 2}]
                        line["counts"][key] = 2
                    else:
                        line["counts"][key] = 2
                    summary = frame_profile.summarize(META["meta"], [line])
                    self.assertTrue(summary["check"]["ok"])
                    self.assertEqual(summary["rendering"], {"status": "failed", "failure_frames": [1]})
                    self.assertEqual(summary["events"][key], 2)

    def test_compute_compile_defects_fail_the_verdict_with_their_programs(self):
        with tempfile.TemporaryDirectory() as directory:
            cause = "DEFECT: compute pipeline compiled after startup"
            lines = [META, frame(1, 10.0, {"dispatch": 10.0}), frame(2, 10.0, {"dispatch": 10.0}),
                     frame(3, 10.0, {"dispatch": 10.0})]
            lines[1]["defects"] = [{"op": "dispatch", "shader": "00000000000000aa", "cause": cause, "n": 2},
                                   {"op": "dispatch", "shader": "00000000000000bb", "cause": cause, "n": 1}]
            lines[1]["defects_more"] = 0
            lines[3]["defects"] = [{"op": "dispatch", "shader": "00000000000000aa", "cause": cause, "n": 1}]
            lines[3]["defects_more"] = 1
            write(directory, lines)
            result = run_tool(directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads((Path(directory) / "summary.json").read_text())
            self.assertEqual(summary["rendering"], {"status": "failed", "failure_frames": [1, 3]})
            self.assertEqual(summary["events"]["defects"], 5)
            self.assertEqual(summary["events"]["skipped"], 0)
            self.assertEqual(summary["compute_compile_defects"],
                             {"count": 5, "programs": ["00000000000000aa", "00000000000000bb"]})
            self.assertIn({"kind": "compute-compile", "cause": cause, "format": "00000000000000aa", "count": 3},
                          summary["failures"]["causes"])
            self.assertIn({"kind": "compute-compile", "cause": "detail-unavailable", "format": "n/a", "count": 1},
                          summary["failures"]["causes"])
            first = result.stdout.splitlines()[0]
            self.assertIn("rendering: failed (0 skipped operations, 0 null images, 5 compute compiles after startup)", first)
            self.assertIn("DEFECT: 5 compute pipeline compiles after startup, programs 00000000000000aa, 00000000000000bb",
                          result.stdout)
            headline = next(item["summary"] for item in summary["worst"] if item["frame"] == 1)
            self.assertIn("3 compute compiles after startup (dispatch 00000000000000aa: " + cause + ")", headline)
        line = frame(1, 10.0, {"dispatch": 10.0})
        line["counts"]["compute_compile_defects"] = 2
        meta = {**META["meta"], "counts": META["meta"]["counts"] + ["compute_compile_defects"]}
        summary = frame_profile.summarize(meta, [line])
        self.assertEqual(summary["rendering"], {"status": "failed", "failure_frames": [1]})
        self.assertEqual(summary["totals"]["counts"]["compute_compile_defects"], 2)
        self.assertEqual(summary["compute_compile_defects"], {"count": 2, "programs": []})

    def test_graphics_compile_defects_fail_the_verdict_apart_from_compute(self):
        with tempfile.TemporaryDirectory() as directory:
            fs = "DEFECT: graphics fs compiled after the first draw"
            compute = "DEFECT: compute pipeline compiled after startup"
            defect_counts = ["compute_compile_defects", "graphics_compile_defects"]
            lines = [{"meta": {**META["meta"], "counts": META["meta"]["counts"] + defect_counts}},
                     frame(1, 10.0, {"dispatch": 10.0}), frame(2, 10.0, {"dispatch": 10.0}), frame(3, 10.0, {"dispatch": 10.0})]
            for line in lines[1:]:
                line["counts"].update(dict.fromkeys(defect_counts, 0))
            lines[1]["defects"] = [{"op": "draw", "shader": "00000000000000cc", "cause": fs, "n": 2},
                                   {"op": "dispatch", "shader": "00000000000000aa", "cause": compute, "n": 1}]
            lines[1]["defects_more"] = 0
            lines[1]["counts"]["graphics_compile_defects"] = 3
            lines[1]["counts"]["compute_compile_defects"] = 1
            lines[3]["defects"] = [{"op": "draw", "shader": "00000000000000dd", "cause": fs, "n": 1}]
            lines[3]["defects_more"] = 0
            lines[3]["counts"]["graphics_compile_defects"] = 1
            write(directory, lines)
            result = run_tool(directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads((Path(directory) / "summary.json").read_text())
            self.assertEqual(summary["rendering"], {"status": "failed", "failure_frames": [1, 3]})
            self.assertEqual(summary["events"]["graphics_defects"], 4)
            self.assertEqual(summary["events"]["defects"], 1)
            self.assertEqual(summary["events"]["skipped"], 0)
            self.assertEqual(summary["graphics_compile_defects"],
                             {"count": 4, "programs": ["00000000000000cc", "00000000000000dd"]})
            self.assertEqual(summary["compute_compile_defects"], {"count": 1, "programs": ["00000000000000aa"]})
            self.assertIn({"kind": "graphics-compile", "cause": "detail-unavailable", "format": "n/a", "count": 1},
                          summary["failures"]["causes"])
            first = result.stdout.splitlines()[0]
            self.assertIn("rendering: failed (0 skipped operations, 0 null images, 1 compute compiles after startup, "
                          "4 graphics compiles after the first draw)", first)
            self.assertIn("DEFECT: 4 graphics compiles after the first draw, programs 00000000000000cc, 00000000000000dd",
                          result.stdout)
            headline = next(item["summary"] for item in summary["worst"] if item["frame"] == 1)
            self.assertIn("3 graphics compiles after the first draw (draw 00000000000000cc: " + fs + ")", headline)
            self.assertIn("1 compute compiles after startup (dispatch 00000000000000aa: " + compute + ")", headline)
        line = frame(1, 10.0, {"dispatch": 10.0})
        line["counts"]["graphics_compile_defects"] = 2
        meta = {**META["meta"], "counts": META["meta"]["counts"] + ["graphics_compile_defects"]}
        summary = frame_profile.summarize(meta, [line])
        self.assertEqual(summary["rendering"], {"status": "failed", "failure_frames": [1]})
        self.assertEqual(summary["totals"]["counts"]["graphics_compile_defects"], 2)
        self.assertEqual(summary["graphics_compile_defects"], {"count": 2, "programs": []})
        self.assertEqual(summary["compute_compile_defects"], {"count": 0, "programs": []})

    def test_rendering_status_distinguishes_missing_evidence_and_fallbacks(self):
        line = frame(1, 10.0, {"dispatch": 10.0})
        line["fallbacks_more"] = 2
        for lines, status in (([], "unverified"), ([line], "no_failures_observed"),
                              ([frame(1, 10.0, {"dispatch": 10.0}, partial=True)], "unverified")):
            with self.subTest(status=status, frames=len(lines)):
                summary = frame_profile.summarize(META["meta"], lines)
                self.assertEqual(summary["rendering"], {"status": status, "failure_frames": []})

    def test_draws_without_a_framebuffer_are_not_a_failure(self):
        meta = {"meta": {**META["meta"], "counts": ["dispatches", "draws", "unbound_draws"]}}
        line = frame(1, 10.0, {"dispatch": 10.0})
        line["counts"]["unbound_draws"] = 46956
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frames.jsonl"
            path.write_text(json.dumps(meta) + "\n" + json.dumps(line) + "\n", encoding="utf-8")
            result = run_tool(directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads((Path(directory) / "summary.json").read_text())
            self.assertEqual(summary["rendering"], {"status": "no_failures_observed", "failure_frames": []})
            report = (Path(directory) / "report.md").read_text()
            self.assertNotIn("rendering: failed", report)
            self.assertIn("46956 draws without a bound framebuffer or pixel shader (not failures", report)

    def test_legacy_null_notice_counts_once_and_shutdown_skip_retains_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            bad = frame(3, 10.0, {"dispatch": 10.0})
            null = {"op": "other", "shader": "0000000000000000", "n": 2}
            bad["null_images"] = [{**null, "cause": "conversion declined", "detail": "R16Unorm as R16Unorm"}]
            bad["fallbacks"] = [{**null, "cause": "bindless table texture bound as null image"}]
            bad["skipped"] = [{**null, "op": "draw", "cause": "unknown", "n": 4}]
            earlier = frame(1, 10.0, {"dispatch": 10.0})
            earlier["skipped"] = [{**null, "op": "draw", "cause": "unknown", "n": 1}]
            clean = frame(2, 10.0, {"dispatch": 10.0})
            partial = frame(3, 5.0, {"dispatch": 5.0}, partial=True)
            path = write(directory, [META, earlier, clean, partial, bad])
            (directory / "autopilot.log").write_text("2020-01-01T00:00:00Z arrêt (SIGTERM)\n", encoding="utf-8")
            (directory / "stderr.log").write_text("[kyty] GPU teardown: device idle\n")
            meta, lines = frame_profile.load(path)
            summary = frame_profile.summarize(meta, lines)
            self.assertEqual(summary["events"]["fallbacks"], 0)
            self.assertEqual(summary["failures"], {"total": 7, "causes": [
                {"kind": "draw", "cause": "compile-cancelled (inferred)", "format": "n/a", "count": 4},
                {"kind": "null-image", "cause": "conversion declined", "format": "R16Unorm as R16Unorm", "count": 2},
                {"kind": "draw", "cause": "cause-unrecorded", "format": "n/a", "count": 1},
            ]})

    def test_reads_the_rotated_file_first(self):
        with tempfile.TemporaryDirectory() as directory:
            older = Path(directory) / "frames.1.jsonl"
            older.write_text(json.dumps(META) + "\n" + json.dumps(frame(1, 10.0, {"dispatch": 10.0})) + "\n")
            write(directory, [META, frame(2, 12.0, {"dispatch": 12.0})])
            meta, lines = frame_profile.load(Path(directory) / "frames.jsonl")
            self.assertEqual([line["frame"] for line in lines], [1, 2])

    def test_reads_a_version_2_run(self):
        with tempfile.TemporaryDirectory() as directory:
            old = frame(1, 10.0, {"dispatch": 10.0})
            for key in ("by_thread", "waits", "submits_by", "gpu", "null_images", "null_images_more"):
                del old[key]
            old["side"] = {"record": {"submit": 1.0}}
            meta = json.loads(json.dumps(META))
            meta["meta"]["version"] = 2
            write(directory, [meta, old])
            result = run_tool(directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads((Path(directory) / "summary.json").read_text())
            self.assertIn("record", summary["totals"]["by_thread"])
            self.assertEqual(summary["rendering"], {"status": "unverified", "failure_frames": []})

    def test_rejects_a_bad_line(self):
        with tempfile.TemporaryDirectory() as directory:
            bad = frame(1, 10.0, {"dispatch": 10.0})
            del bad["counts"]
            write(directory, [META, bad])
            result = run_tool(directory)
            self.assertEqual(result.returncode, 1)
            self.assertIn("counts", result.stderr)

    def test_rejects_an_unknown_wait(self):
        with tempfile.TemporaryDirectory() as directory:
            bad = frame(1, 10.0, {"dispatch": 10.0})
            bad["waits"]["execute"] = {"wait_forever": {"ms": 1.0, "n": 1, "in": {}}}
            write(directory, [META, bad])
            result = run_tool(directory)
            self.assertEqual(result.returncode, 1)
            self.assertIn("wait_forever", result.stderr)

    def test_tolerates_a_cut_last_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write(directory, [META, frame(1, 10.0, {"dispatch": 10.0})])
            with path.open("a", encoding="utf-8") as stream:
                stream.write('{"frame":2,"t":0.1,"wall')
            self.assertEqual(run_tool(directory).returncode, 0)



HEADER = flame_look.Header(run="run <1> & more", frames=4, open_frames=0, wall_ms=4000.0, median_ms=1000.0, p90_ms=1200.0,
                           seconds=4.0, gpu_busy=0.25)
STACKS = {"execute;dispatch;pipeline_lookup;compile_wait": 600000, "execute;dispatch;prepare_bindings;tables": 900000,
          "execute;dispatch;readback;wait_gpu": 400000, "execute;idle": 1500000, "execute;urgent": 9000,
          "execute;callback;label": 80000, "execute": 50000, "guest;wait_label": 2000000, "guest;idle": 1000000,
          "record;replay;submit;vk_submit": 300000, "record;idle": 3600000, "resolve;resolve": 700000,
          "other;readback;wait_gpu": 2500000, "other;submit;queue_lock": 1000, "mirror;mirror": 100000,
          "compile;compile_wait": 2000, "submit_ahead;submit": 30000, "a&b;<c>": 10}


class FlameLook(unittest.TestCase):
    def setUp(self):
        self.text = flame_look.svg(STACKS, HEADER)
        self.root, self.nodes = flame_nodes(self.text)
        self.by_name = {}
        for node in self.nodes.values():
            self.by_name.setdefault(node["name"], []).append(node)

    def node(self, name):
        found = self.by_name[name]
        self.assertEqual(len(found), 1, name)
        return found[0]

    def test_dark_page_with_header_legend_and_controls(self):
        self.assertTrue(self.root.tag.endswith("svg"))
        background = next(item for item in self.root.iter(SVG + "rect") if item.get("id") == "bg")
        self.assertEqual(background.get("fill"), "#0d0e12")
        texts = [item.text for item in self.root.iter(SVG + "text")]
        self.assertIn("run <1> & more", texts)
        self.assertIn("4 frames \u00b7 median 1000.0 ms \u00b7 p90 1200.0 ms \u00b7 1.0 fps \u00b7 run 4.0 s \u00b7 GPU busy 25.0 %",
                      texts)
        keys = [item for item in self.root.iter(SVG + "g") if item.get("class") == "key"]
        self.assertEqual([item.get("data-c") for item in keys], [key for key, _, _, _ in flame_look.CATEGORIES])
        for key in keys:
            self.assertEqual(key.find(SVG + "rect").get("fill"), flame_look.COLORS[key.get("data-c")])
        ids = {item.get("id") for item in self.root.iter() if item.get("id")}
        self.assertTrue({"q", "idle", "reset", "status", "flame", "tip"} <= ids)
        script = self.root.find(SVG + "script")
        self.assertIn("addEventListener('click'", script.text)
        self.assertIn("data-wall-ms", script.text)
        self.assertNotIn("http", script.text.replace("http://www.w3.org/2000/svg", ""))
        self.assertIn('font-size:12px', self.text)

    def test_colors_follow_the_category(self):
        expected = {"compile_wait": "compile", "tables": "execute", "pipeline_lookup": "execute", "wait_gpu": "wait",
                    "readback": "wait", "label": "wait", "wait_label": "wait", "vk_submit": "submit", "queue_lock": "submit",
                    "urgent": "execute", "replay": "record", "mirror": "mirror", "idle": "idle", "guest": "cp",
                    "other": "game", "execute": "execute", "record": "record", "resolve": "resolve", "compile": "compile",
                    "submit_ahead": "submit", "submit": "submit", "dispatch": "execute", "prepare_bindings": "execute",
                    "callback": "execute", "a&b": "idle", "<c>": "idle", "all threads": "all"}
        for node in self.nodes.values():
            self.assertEqual(node["category"], expected[node["name"]], node)
            self.assertEqual(node["fill"], flame_look.COLORS[node["category"]], node)
        self.assertEqual(flame_look.COLORS["compile"], "#ef4444")
        self.assertEqual(flame_look.COLORS["wait"], "#fbbf24")
        self.assertEqual(len(set(flame_look.COLORS.values())), len(flame_look.COLORS))
        for node in self.by_name["idle"]:
            self.assertIn("q", node["classes"])

    def test_numbers_are_per_frame_with_the_run_total_kept_for_the_tooltip(self):
        execute = self.node("execute")
        self.assertEqual(execute["value"], 3539000)
        self.assertEqual((execute["ms"], execute["pct"], execute["total"]), ("885", "88.5", "3539.0"))
        self.assertEqual(execute["label"], "execute \u00b7 885 ms/frame \u00b7 88.5 %")
        urgent = self.node("urgent")
        self.assertEqual((urgent["ms"], urgent["pct"], urgent["total"]), ("2.25", "0.2", "9.0"))
        root = self.node("all threads")
        self.assertEqual(root["label"], f"all threads \u00b7 {flame_look.ms_text(root['value'] / 1000 / 4)} ms/frame")
        self.assertNotIn("413877", self.text)

    def test_children_are_sorted_with_idle_last(self):
        for node_id, node in self.nodes.items():
            children = [child for child in self.nodes.values() if child["parent"] == node_id]
            ordered = sorted(children, key=lambda child: child["x"])
            busy = [child for child in ordered if child["name"] != "idle"]
            self.assertEqual([child["value"] for child in busy], sorted((child["value"] for child in busy), reverse=True))
            if any(child["name"] == "idle" for child in ordered):
                self.assertEqual(ordered[-1]["name"], "idle")
        execute = next(node_id for node_id, node in self.nodes.items() if node["name"] == "execute")
        children = sorted((child for child in self.nodes.values() if child["parent"] == execute), key=lambda child: child["x"])
        self.assertEqual([child["name"] for child in children], ["dispatch", "callback", "urgent", "idle"])

    def test_labels_fit_or_are_elided_at_a_word(self):
        for node in self.nodes.values():
            options = flame_look.tiers(node["name"], node["ms"], node["pct"], node["parent"] is None)
            if node["label"]:
                self.assertIn(node["label"], options)
                self.assertLessEqual(flame_look.estimate(node["label"]), node["width"] + (1 if node["width"] > 3 else 0) - 10)
            else:
                self.assertTrue(node["hidden"] or all(flame_look.estimate(option) > node["width"] + 1 - 10 for option in options))
        self.assertEqual(flame_look.tiers("pipeline_lookup", "5.00", "1.0"),
                         ["pipeline_lookup \u00b7 5.00 ms/frame \u00b7 1.0 %", "pipeline_lookup \u00b7 5.00 ms/frame",
                          "pipeline_lookup", "pipeline\u2026"])
        self.assertEqual(flame_look.fit(flame_look.tiers("pipeline_lookup", "5.00", "1.0"), 90), "pipeline\u2026")
        self.assertEqual(flame_look.fit(flame_look.tiers("readback", "5.00", "1.0"), 40), "")
        self.assertEqual(flame_look.fit(flame_look.tiers("urgent", "5.00", "1.0"), 25), "")
        narrow = flame_look.svg({"execute;dispatch": 500000, "execute;pipeline_lookup": 85034, "execute;urgent": 17000,
                                 "execute;idle": 397966}, flame_look.Header("n", 10, 0, 1000.0, None, None, 0.0, None))
        _, nodes = flame_nodes(narrow)
        labels = {node["name"]: node["label"] for node in nodes.values()}
        self.assertEqual(labels["pipeline_lookup"], "pipeline\u2026")
        self.assertEqual(labels["urgent"], "")
        self.assertIn("0 fps", narrow.replace("n/a fps", "0 fps"))

    def test_tiny_boxes_are_hidden_until_zoomed_and_the_file_stays_small(self):
        self.assertTrue(self.node("<c>")["hidden"])
        self.assertFalse(self.node("execute")["hidden"])
        many = {f"execute;dispatch;s{index};t{index % 7}": 1000 + index for index in range(4000)}
        self.assertLess(len(flame_look.svg(many, HEADER).encode("utf-8")), 2 << 20)

    def test_empty_profile_is_well_formed(self):
        empty = flame_look.svg({}, flame_look.Header("empty", 0, 0, 0.0, None, None, 0.0, None))
        root, nodes = flame_nodes(empty)
        self.assertEqual(len(nodes), 1)
        self.assertIn("0 frames \u00b7 median n/a \u00b7 p90 n/a \u00b7 n/a fps", empty)

    def test_the_tool_always_draws_its_own_flame_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            write(directory, [META, frame(1, 30.0, {"dispatch": 10.0, "tables": 15.0, "idle": 5.0}, gpu=8.0),
                              frame(2, 40.0, {"dispatch": 12.0, "tables": 26.0, "idle": 2.0}, gpu=8.0)])
            result = run_tool(directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            text = (Path(directory) / "flame.svg").read_text(encoding="utf-8")
            summary = json.loads((Path(directory) / "summary.json").read_text())
            root, nodes = flame_nodes(text)
            assert_matches_summary(self, root, nodes, summary, frame_profile.folded(frame_profile.load(Path(directory) / "frames.jsonl")[1]))
            self.assertEqual(root.find(SVG + "text").text, Path(directory).name)
            self.assertIn("flame.svg (built-in)", (Path(directory) / "report.md").read_text())


class EngineRun(unittest.TestCase):
    def test_engine_lines(self):
        if BINARY is None:
            self.skipTest("no kyty_shim_frame_profile_tests binary given")
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([BINARY, directory], capture_output=True, text=True, check=False, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("kyty_shim_frame_profile: ok", result.stdout)
            meta, lines = frame_profile.load(Path(directory) / "frames.jsonl")
            native_text = (Path(directory) / "flame.svg").read_text(encoding="utf-8")
            native, native_nodes = flame_nodes(native_text)
            self.assertTrue(native.tag.endswith("svg"))
            self.assertIn("wait_gpu", native_text)
            self.assertEqual(native.find(SVG + "script").text.strip(), flame_look.SCRIPT.strip())
            self.assertEqual(native.find(SVG + "style").text, flame_look.CSS)
            self.assertEqual(native.find(SVG + "text").text, Path(directory).name)
            self.assertIn("frames in", (Path(directory) / "report.md").read_text())
            native_stacks = {}
            for text in (Path(directory) / "frames.folded").read_text().splitlines():
                path, value = text.rsplit(" ", 1)
                native_stacks[path] = int(value)
            python_stacks = frame_profile.folded(lines)
            self.assertEqual(sorted(native_stacks), sorted(python_stacks))
            for path, value in python_stacks.items():
                self.assertAlmostEqual(native_stacks[path], value, delta=60, msg=path)
            self.assertEqual(meta["partial_ms"], 300)
            self.assertEqual(meta["version"], 3)
            self.assertIn("wait_gpu", meta["waits"])
            self.assertIn("readback", meta["contexts"])
            full = [line for line in lines if not line.get("partial")]
            partial = [line for line in lines if line.get("partial")]
            self.assertEqual([line["frame"] for line in full], list(range(1, 25)))
            stuck = [line for line in partial if line["frame"] == 11]
            waiting = [line for line in partial if line["frame"] == 12]
            self.assertGreaterEqual(len(stuck), 2)
            self.assertGreaterEqual(len(waiting), 1)
            self.assertEqual(len(partial), len(stuck) + len(waiting))
            walls = [line["wall_ms"] for line in stuck]
            self.assertEqual(walls, sorted(walls))
            self.assertGreater(stuck[-1]["stages"].get("tables", 0), 0.5 * stuck[-1]["wall_ms"])
            self.assertEqual(stuck[-1]["open_op"]["op"], "dispatch")
            self.assertGreater(stuck[-1]["open_op"]["ms"], 300)
            self.assertEqual(stuck[-1]["now"]["execute"]["at"], "execute;dispatch;prepare_bindings;tables")
            self.assertEqual(waiting[-1]["now"]["execute"]["at"], "execute;readback;wait_gpu")
            self.assertGreater(waiting[-1]["now"]["execute"]["ms"], 250)
            self.assertGreater(waiting[-1]["waits"]["execute"]["wait_gpu"]["in"]["readback"], 250)
            for line in full:
                self.assertEqual(line["stage_thread"], "execute")
                total = sum(line["stages"].values())
                self.assertLess(abs(total - line["wall_ms"]), 0.1 * line["wall_ms"], line)
                self.assertIn("record", line["threads"])
                self.assertIn("record", line["by_thread"])
                if line["by_thread"]["record"]["wall"].get("vk_submit", 0) > 0:
                    self.assertIn("vk_submit", line["waits"].get("record", {}), line["frame"])
            self.assertTrue(any(line["by_thread"]["record"]["wall"].get("vk_submit", 0) > 0 for line in full))
            first = full[0]
            self.assertIsNone(first["gpu_ms"])
            self.assertEqual(first["counts"]["dispatches"], 4)
            self.assertEqual(first["counts"]["table_slots_resolved"], 400)
            self.assertEqual(first["counts"]["descriptors_written"], 20)
            self.assertEqual(first["counts"]["null_images"], 3)
            self.assertEqual(first["counts"]["compute_compile_defects"], 1)
            self.assertEqual(first["counts"]["graphics_compile_defects"], 1)
            self.assertCountEqual(first["defects"], [
                {"op": "dispatch", "shader": "00000000000000aa", "cause": "DEFECT: compute pipeline compiled after startup",
                 "n": 1},
                {"op": "draw", "shader": "00000000000000bb", "cause": "DEFECT: graphics fs compiled after the first draw",
                 "n": 1}])
            self.assertEqual(first["counts"]["host_import_queries"], 2)
            self.assertEqual(first["counts"]["host_import_requested_bytes"], 128 << 20)
            self.assertEqual(first["counts"]["host_import_fallbacks"], 1)
            self.assertEqual(first["counts"]["host_import_fallback_bytes"], 64 << 20)
            if sys.platform in ("linux", "win32"):
                self.assertIsInstance(first["memory"]["rss_mib"], int)
            if sys.platform == "win32":
                self.assertIsInstance(first["memory"]["private_commit_mib"], int)
            self.assertGreater(first["stages"]["tables"], 3.0)
            self.assertGreater(first["stages"]["idle"], 1.5)
            self.assertIn("execute;dispatch;prepare_bindings;tables", first["paths"])
            self.assertIn("record;replay;submit;vk_submit", first["paths"])
            gpu_wait = first["waits"]["execute"]["wait_gpu"]
            self.assertEqual(gpu_wait["n"], 1)
            self.assertGreater(gpu_wait["ms"], 0.0)
            self.assertEqual(gpu_wait["in"], {"readback": gpu_wait["ms"]})
            self.assertEqual(first["submits_by"], {"flip": 2, "readback": 1})
            self.assertEqual(len(first["ops"]), 4)
            self.assertEqual(first["ops"][0]["op"], "dispatch")
            self.assertEqual(first["ops"][0]["shader"], "0000000000001234")
            self.assertEqual(first["ops"][0]["slots"], 100)
            self.assertEqual(first["ops"][0]["descriptors"], 5)
            self.assertGreater(first["ops"][0]["us"], 1000)
            self.assertEqual(first["game"]["submits"], 1)
            self.assertEqual(first["stalls"][0]["cause"], "compute-wait generic-unbound:cs")
            self.assertEqual(first["counts"]["skipped"], 3)
            self.assertEqual(first["counts"]["unbound_draws"], 5)
            self.assertEqual(first["skipped"], [
                {"op": "draw", "shader": "0000000000000077", "cause": "no-pipeline",
                 "status": "failure", "format": "n/a", "n": 2},
                {"op": "dispatch", "shader": "0000000000000078", "cause": "compile-cancelled",
                 "status": "failure", "format": "n/a", "n": 1},
            ])
            self.assertEqual(first["fallbacks"][0]["n"], 5000)
            self.assertEqual(first["fallbacks_more"], 0)
            self.assertEqual(first["null_images"], [{"op": "other", "shader": "0000000000000099", "cause": "incompatible view",
                                                     "detail": "R8G8B8A8Unorm as R32Uint",
                                                     "status": "failure", "format": "R8G8B8A8Unorm as R32Uint", "n": 3}])
            self.assertNotIn("events_lost", first)
            self.assertTrue(all(not line["fallbacks"] for line in full[1:]))
            detailed, plain = full[1]["gpu"], full[2]["gpu"]
            self.assertEqual(full[1]["gpu_ms"], 5.0)
            self.assertTrue(detailed["detailed"])
            self.assertEqual(detailed["top"], [{"op": "dispatch", "shader": "000000000000abcd", "ms": 3.5, "n": 2}])
            self.assertEqual(detailed["idle_ms"], 1.0)
            self.assertFalse(plain["detailed"])
            self.assertNotIn("top", plain)
            self.assertEqual(full[-1]["gpu_missing"], "timeout")
            self.assertGreater(full[10]["wall_ms"], 1000)
            self.assertGreater(full[10]["stages"]["tables"], 1000)
            churn = [line for line in full if line["frame"] in range(13, 23)]
            self.assertEqual([line["counts"]["game_submits"] for line in churn], [30] * 10)
            self.assertTrue(all(line["by_thread"]["other"]["n"] == 30 for line in churn))
            self.assertTrue(all(line["waits"]["other"]["wait_flip"]["n"] == 30 for line in churn))
            resolve = full[22]["by_thread"]["resolve"]
            self.assertEqual(resolve["n"], 1)
            self.assertGreater(resolve["wall"]["resolve"], 2.5)
            self.assertEqual(full[22]["counts"]["callbacks"], 1)
            tool = run_tool(directory)
            self.assertEqual(tool.returncode, 0, tool.stderr)
            summary = json.loads((Path(directory) / "summary.json").read_text())
            self.assertTrue(summary["check"]["ok"], summary["check"])
            self.assertEqual(summary["worst"][0]["frame"], 11)
            self.assertFalse(summary["worst"][0]["partial"])
            self.assertIn("execute.wait_gpu", summary["totals"]["waits"])
            assert_matches_summary(self, native, native_nodes, summary, python_stacks)
            root, nodes = flame_nodes((Path(directory) / "flame.svg").read_text(encoding="utf-8"))
            assert_matches_summary(self, root, nodes, summary, python_stacks)
            self.assertEqual(sorted((node["name"], node["category"], node["fill"]) for node in nodes.values()),
                             sorted((node["name"], node["category"], node["fill"]) for node in native_nodes.values()))


class NativeDrawing(unittest.TestCase):
    def setUp(self):
        if REPORT_BINARY is None:
            self.skipTest("no kyty_shim_frame_profile_report_tests binary given")

    def draw(self, stacks, header):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frames.folded"
            path.write_text("".join(f"{key} {value}\n" for key, value in stacks.items()), encoding="utf-8")
            out = Path(directory) / "flame.svg"
            optional = lambda value: "-" if value is None else repr(value)
            result = subprocess.run([REPORT_BINARY, "-", "svg", str(path), str(out), header.run, str(header.frames),
                                     str(header.open_frames), repr(header.wall_ms), optional(header.median_ms),
                                     optional(header.p90_ms), repr(header.seconds), optional(header.gpu_busy)],
                                    capture_output=True, check=False, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            return out.read_text(encoding="utf-8")

    def test_the_emulator_draws_the_same_bytes(self):
        self.assertEqual(self.draw(STACKS, HEADER), flame_look.svg(STACKS, HEADER))
        empty = flame_look.Header("empty", 0, 0, 0.0, None, None, 0.0, None)
        self.assertEqual(self.draw({}, empty), flame_look.svg({}, empty))
        open_run = flame_look.Header("open", 3, 1, 12345.678, 33.35, 2500.05, 61.0, 0.4567)
        stacks = {"execute;draw;pipeline_lookup;compile_wait": 1234567, "execute;idle": 7654321, "guest;wait_label": 2222222,
                  "record;replay;submit;vk_submit": 98765, "other;readback;wait_gpu": 5555555}
        self.assertEqual(self.draw(stacks, open_run), flame_look.svg(stacks, open_run))

    def test_the_emulator_digest_matches_the_full_report(self):
        with tempfile.TemporaryDirectory() as directory:
            deep = {"meta": dict(META["meta"], stages=META["meta"]["stages"] + ["draw", "pipeline_lookup", "compile_wait"])}
            lines = [deep, frame(1, 30.0, {"dispatch": 10.0, "tables": 15.0, "idle": 5.0}, gpu=8.0),
                     frame(2, 40.0, {"dispatch": 12.0, "tables": 26.0, "idle": 2.0}, gpu=12.0),
                     frame(3, 25.0, {"dispatch": 5.0, "wait_gpu": 20.0}, gpu=20.0),
                     frame(4, 2000.0, {"wait_gpu": 1990.0, "dispatch": 10.0}, partial=True)]
            lines[3]["paths"]["execute;draw;pipeline_lookup;compile_wait"] = 3.5
            lines[3]["by_thread"]["execute"]["wall"]["compile_wait"] = 3.5
            write(directory, lines)
            native = Path(directory) / "native" / Path(directory).name
            result = subprocess.run([REPORT_BINARY, "-", "replay", str(Path(directory) / "frames.jsonl"), str(native)],
                                    capture_output=True, text=True, check=False, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(run_tool(directory).returncode, 0)
            summary = json.loads((Path(directory) / "summary.json").read_text())
            stacks = frame_profile.folded(frame_profile.load(Path(directory) / "frames.jsonl")[1])
            native_text = (native / "flame.svg").read_text(encoding="utf-8")
            root, nodes = flame_nodes(native_text)
            assert_matches_summary(self, root, nodes, summary, stacks)
            self.assertEqual(native_text, (Path(directory) / "flame.svg").read_text(encoding="utf-8"))
            self.assertIn("3 frames (+1 not presented)", native_text)
            self.assertEqual((native / "frames.folded").read_text(), (Path(directory) / "frames.folded").read_text())


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        BINARY = sys.argv.pop(1)
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        REPORT_BINARY = sys.argv.pop(1)
    unittest.main()
