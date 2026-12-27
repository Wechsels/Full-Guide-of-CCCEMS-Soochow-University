# -*- coding: utf-8 -*-
"""data/courses.json 单一来源与 docs/README.md 同步的回归测试。"""
import copy
import importlib.util
import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sync_courses = _load("scripts/sync_courses.py", "sync_courses")
check_courses = _load("scripts/check_courses.py", "check_courses_mod")


class TestCoursesSingleSource(unittest.TestCase):
    def test_data_matches_course_directories(self):
        data = sync_courses.load_data()
        data_dirs = {c["path"].split("/", 1)[1] for c in data["courses"]}
        self.assertEqual(data_dirs, sync_courses.course_dir_names())
        self.assertEqual(len(data["courses"]), len(data_dirs))
        self.assertEqual(len(data["courses"]), 62)

    def test_homepage_is_synced_and_count_is_correct(self):
        data = sync_courses.load_data()
        text = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
        self.assertEqual(sync_courses.diff_drift(text, data), [])
        self.assertIn("共 %d 门课程" % len(data["courses"]), text)
        self.assertNotIn("共 60 门课程", text)

    def test_check_single_source_catches_count_and_list_drift(self):
        dirs = sorted(sync_courses.course_dir_names())
        # 基线无错误
        issues = []
        check_courses.check_single_source(dirs, issues)
        self.assertEqual(issues, [])

        # 模拟首页被改回「共 60 门课程」
        text = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
        mutated = text.replace("共 62 门课程", "共 60 门课程", 1)
        self.assertNotEqual(mutated, text)
        orig_home = check_courses.HOMEPAGE
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            fake = pathlib.Path(tmp) / "README.md"
            fake.write_text(mutated, encoding="utf-8")
            check_courses.HOMEPAGE = str(fake)
            try:
                issues2 = []
                check_courses.check_single_source(dirs, issues2)
            finally:
                check_courses.HOMEPAGE = orig_home
        self.assertTrue(any("不同步" in msg for _, msg in issues2))
        self.assertTrue(any("数量提示不一致" in msg for _, msg in issues2))

    def test_cards_and_lists_derive_from_same_entries(self):
        data = sync_courses.load_data()
        modified = copy.deepcopy(data)
        # 新增一门虚构目录课程只影响内存渲染测试
        modified["courses"].append({
            "name": "测试回归课程", "category": "专业必修",
            "path": "材化部课程/测试回归课程",
        })
        blocks = sync_courses.render_blocks(modified)
        self.assertIn("共 63 门课程", blocks["COURSES:COUNT"])
        self.assertIn('href="材化部课程/测试回归课程"', blocks["COURSES:CARDS"])
        self.assertIn("- [测试回归课程](材化部课程/测试回归课程)", blocks["COURSES:LIST:专业必修"])

    def test_invalid_duplicate_rejected(self):
        data = json.loads((ROOT / "data" / "courses.json").read_text(encoding="utf-8"))
        data["courses"].append(dict(data["courses"][0]))
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "courses.json"
            p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            with self.assertRaises(ValueError):
                sync_courses.load_data(str(p))


if __name__ == "__main__":
    unittest.main()
