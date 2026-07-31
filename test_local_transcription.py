import unittest
import json
import tempfile
from unittest.mock import patch
from pathlib import Path

from 解说提取_足球 import (
    build_hotword_bundles,
    build_output_texts,
    build_refinement_audit,
    build_task_report,
    collect_dictionary_changes,
    find_cuda_runtime_dirs,
    load_term_corrections,
    load_vocabulary_terms,
    select_term_refinement_windows,
    merge_refined_utterances,
    save_transcription,
    select_episode_vocabulary,
    rank_hotwords,
    select_refinement_windows,
    transcribe_two_pass,
)


class BuildOutputTextsTests(unittest.TestCase):
    def test_builds_full_and_timestamped_detail_text(self):
        utterances = [
            {"start_ms": 280, "end_ms": 2000, "text": "第一句"},
            {"start_ms": 2100, "end_ms": 3600, "text": "第二句"},
        ]

        full_text, detail_text = build_output_texts(
            audio_filename="demo.mp3",
            task_id="local-test",
            duration_ms=3600,
            utterances=utterances,
        )

        self.assertIn("完整转写文本：\n第一句第二句", full_text)
        self.assertIn("说话人Unknown | 280ms-2000ms | 第一句", detail_text)
        self.assertIn("说话人Unknown | 2100ms-3600ms | 第二句", detail_text)


class CudaRuntimeTests(unittest.TestCase):
    def test_finds_installed_nvidia_runtime_directories(self):
        directories = [str(path) for path in find_cuda_runtime_dirs()]

        self.assertTrue(any("nvidia" in path.lower() and "cublas" in path.lower() for path in directories))
        self.assertTrue(any("nvidia" in path.lower() and "cudnn" in path.lower() for path in directories))


class DynamicVocabularyTests(unittest.TestCase):
    def test_two_pass_uses_fast_scan_only_for_vocabulary_and_full_refine_for_text(self):
        calls = []

        def fake_transcribe_audio(*args, **kwargs):
            calls.append(kwargs)
            if kwargs["model_size"] == "large-v3-turbo":
                return 5000, [
                    {
                        "start_ms": 1000,
                        "end_ms": 2000,
                        "text": "斯卡罗尼打船中",
                        "avg_logprob": -0.1,
                    }
                ]
            return 5000, [
                {
                    "start_ms": 1000,
                    "end_ms": 2200,
                    "text": "斯卡洛尼打传中",
                    "avg_logprob": -0.1,
                }
            ]

        with patch("解说提取_足球.transcribe_audio", side_effect=fake_transcribe_audio):
            duration_ms, utterances, stats = transcribe_two_pass(
                "demo.mp3",
                fast_model_size="large-v3-turbo",
                refine_model_size="large-v3",
                vocabulary=["斯卡洛尼", "传中"],
                corrections={},
            )

        self.assertEqual(duration_ms, 5000)
        self.assertEqual([item["text"] for item in utterances], ["斯卡洛尼打传中"])
        self.assertIn("斯卡洛尼", stats["episode_vocabulary"])
        self.assertEqual(stats["refine_windows"], 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["model_size"], "large-v3-turbo")
        self.assertEqual(calls[1]["model_size"], "large-v3")
        self.assertNotIn("clip_timestamps", calls[0])
        self.assertNotIn("clip_timestamps", calls[1])
        self.assertEqual(calls[1]["hotwords"], "斯卡洛尼")

    def test_selects_segments_with_exact_dictionary_errors(self):
        windows = select_term_refinement_windows(
            [{"start_ms": 1000, "end_ms": 2000, "text": "皇马和黄马都在比赛", "avg_logprob": -0.1}],
            {"黄马": "皇马"},
            ["皇马"],
            duration_ms=5000,
            padding_ms=500,
        )

        self.assertEqual(windows, [{"start_ms": 500, "end_ms": 2500}])

    def test_selects_segments_when_a_term_differs_by_one_character(self):
        windows = select_term_refinement_windows(
            [{"start_ms": 1000, "end_ms": 2000, "text": "斯卡罗尼接受采访", "avg_logprob": -0.1}],
            {},
            ["斯卡洛尼"],
            duration_ms=5000,
            padding_ms=500,
            similarity_threshold=0.75,
        )

        self.assertEqual(windows, [{"start_ms": 500, "end_ms": 2500}])

    def test_does_not_select_a_segment_when_the_term_is_exactly_correct(self):
        windows = select_term_refinement_windows(
            [{"start_ms": 1000, "end_ms": 2000, "text": "斯卡洛尼接受采访", "avg_logprob": -0.1}],
            {},
            ["斯卡洛尼"],
            duration_ms=5000,
            padding_ms=500,
            similarity_threshold=0.75,
        )

        self.assertEqual(windows, [])

    def test_selects_one_episode_vocabulary_from_full_scan(self):
        selected = select_episode_vocabulary(
            "西班牙的阿赖格里和库巴尔特讨论梅西，阿赖格里再次出现",
            ["阿莱格里", "库巴西", "斯卡洛尼", "梅西"],
            limit=3,
        )

        self.assertEqual(set(selected), {"阿莱格里", "库巴西", "梅西"})

    def test_episode_vocabulary_includes_correct_term_for_dictionary_error(self):
        selected = select_episode_vocabulary(
            "黄马本场表现很好",
            ["皇马", "巴萨"],
            limit=2,
            corrections={"黄马": "皇马"},
        )

        self.assertEqual(selected[0], "皇马")

    def test_splits_vocabulary_into_small_hotword_bundles(self):
        bundles = build_hotword_bundles(
            ["阿莱格里", "库巴西", "普约尔", "皮克", "斯卡洛尼"],
            max_terms=2,
        )

        self.assertEqual(bundles, ["阿莱格里 库巴西", "普约尔 皮克", "斯卡洛尼"])

    def test_ranks_names_that_are_close_to_first_pass_text(self):
        ranked = rank_hotwords(
            "阿赖格里和库巴尔特接受采访",
            ["阿莱格里", "库巴西", "斯卡洛尼"],
            limit=2,
        )

        self.assertEqual(ranked, ["阿莱格里", "库巴西"])

    def test_merges_adjacent_low_confidence_segments_into_one_window(self):
        utterances = [
            {"start_ms": 1000, "end_ms": 2000, "text": "甲", "avg_logprob": -0.9},
            {"start_ms": 2050, "end_ms": 3000, "text": "乙", "avg_logprob": -0.8},
            {"start_ms": 5000, "end_ms": 6000, "text": "丙", "avg_logprob": -0.1},
        ]

        windows = select_refinement_windows(
            utterances,
            duration_ms=7000,
            low_logprob=-0.7,
            padding_ms=500,
        )

        self.assertEqual(windows, [{"start_ms": 500, "end_ms": 3500}])

    def test_refined_segments_replace_only_overlapping_fast_segments(self):
        fast = [
            {"start_ms": 0, "end_ms": 1000, "text": "旧一"},
            {"start_ms": 1000, "end_ms": 2000, "text": "旧二"},
            {"start_ms": 2000, "end_ms": 3000, "text": "旧三"},
        ]
        refined = [{"start_ms": 950, "end_ms": 2050, "text": "新二"}]

        merged = merge_refined_utterances(fast, refined)

        self.assertEqual([item["text"] for item in merged], ["旧一", "新二", "旧三"])

    def test_builds_audit_with_episode_vocab_and_text_changes(self):
        audit = build_refinement_audit(
            episode_vocabulary=["阿莱格里", "库巴西"],
            windows=[{"start_ms": 100, "end_ms": 800}],
            window_records=[
                {
                    "window": {"start_ms": 100, "end_ms": 800},
                    "hotwords": ["阿莱格里"],
                    "before": "阿赖格里",
                    "after": "阿莱格里",
                }
            ],
            dictionary_changes=[{"before": "库巴尔特", "after": "库巴西", "count": 1}],
        )

        self.assertEqual(audit["episode_vocabulary"], ["阿莱格里", "库巴西"])
        self.assertEqual(audit["refinement_records"][0]["after"], "阿莱格里")
        self.assertEqual(audit["dictionary_changes"][0]["after"], "库巴西")

    def test_audit_records_scan_and_full_main_text_models(self):
        audit = build_refinement_audit(
            episode_vocabulary=["传中"],
            windows=[],
            window_records=[],
            dictionary_changes=[],
            workflow={
                "scan_model": "large-v3-turbo",
                "main_model": "large-v3",
                "main_pass": "full_audio",
            },
        )

        self.assertEqual(audit["workflow"]["scan_model"], "large-v3-turbo")
        self.assertEqual(audit["workflow"]["main_model"], "large-v3")
        self.assertEqual(audit["workflow"]["main_pass"], "full_audio")

    def test_collects_dictionary_changes_with_counts(self):
        changes = collect_dictionary_changes(
            [
                {"text": "阿赖格里和阿赖格里"},
                {"text": "库巴尔特"},
            ],
            {"阿赖格里": "阿莱格里", "库巴尔特": "库巴西"},
        )

        self.assertEqual(
            changes,
            [
                {"before": "阿赖格里", "after": "阿莱格里", "count": 2},
                {"before": "库巴尔特", "after": "库巴西", "count": 1},
            ],
        )


class RefinementReportTests(unittest.TestCase):
    def test_reports_episode_vocabulary_and_changed_text(self):
        report = build_task_report(
            {
                "episode_vocabulary": ["阿莱格里", "库巴西"],
                "refinement_records": [
                    {
                        "window": {"start_ms": 100, "end_ms": 800},
                        "before": "阿赖格里",
                        "after": "阿莱格里",
                    }
                ],
                "dictionary_changes": [
                    {"before": "库巴尔特", "after": "库巴西", "count": 1}
                ],
            }
        )

        self.assertIn("本次预词库（2 条）：", report)
        self.assertIn("1. 阿莱格里", report)
        self.assertIn("[100ms-800ms]", report)
        self.assertIn("首轮：阿赖格里", report)
        self.assertIn("精修：阿莱格里", report)
        self.assertIn("库巴尔特 -> 库巴西：1 处", report)

    def test_reports_full_main_text_workflow_without_window_changes(self):
        report = build_task_report(
            {
                "episode_vocabulary": ["传中"],
                "refinement_records": [],
                "dictionary_changes": [],
                "workflow": {
                    "scan_model": "large-v3-turbo",
                    "main_model": "large-v3",
                    "main_pass": "full_audio",
                },
            }
        )

        self.assertIn("扫描模型：large-v3-turbo（仅用于筛选本期词库）", report)
        self.assertIn("主文本模型：large-v3（完整音频转写）", report)
        self.assertIn("窗口精修修改明细（当前流程不使用窗口覆盖）：", report)

    def test_saves_audit_json_alongside_transcription(self):
        audit = {
            "episode_vocabulary": ["梅西"],
            "refinement_windows": [],
            "refinement_records": [],
            "dictionary_changes": [],
        }
        with tempfile.TemporaryDirectory() as output_dir:
            full_path, detail_path = save_transcription(
                "demo.mp3",
                output_dir,
                1000,
                [{"start_ms": 0, "end_ms": 1000, "text": "测试"}],
                audit=audit,
            )

            audit_path = Path(full_path).with_name(
                Path(full_path).name.replace("_全文.txt", "_精修记录.json")
            )
            self.assertTrue(Path(detail_path).is_file())
            self.assertEqual(json.loads(audit_path.read_text(encoding="utf-8")), audit)


class VocabularyCorrectionTests(unittest.TestCase):
    def test_includes_the_observed_forty_five_degree_term_variants(self):
        corrections = load_term_corrections(
            str(Path(__file__).with_name("whisper_terms.json"))
        )

        self.assertEqual(corrections["四十五度诈"], "四十五度炸")
        self.assertEqual(corrections["四十五度差"], "四十五度炸")

    def test_loads_correct_terms_from_a_separate_vocabulary_section(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "terms.json"
            path.write_text(
                json.dumps(
                    {
                        "terms": {"错写": "正确词"},
                        "vocabulary": ["套边跑位", "肋部渗透"],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            vocabulary = load_vocabulary_terms(
                None,
                {"错写": "正确词"},
                vocabulary_source=str(path),
            )

        self.assertEqual(vocabulary, ["正确词", "套边跑位", "肋部渗透"])


if __name__ == "__main__":
    unittest.main()
