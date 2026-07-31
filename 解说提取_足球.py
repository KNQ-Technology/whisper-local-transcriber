"""Local speech-to-text entry point for the commentary pipeline.

Uses faster-whisper locally and keeps the _全文.txt / _明细.txt format
expected by nba_commentary.
"""

import argparse
import difflib
import gc
import json
import os
import sysconfig
import uuid
from pathlib import Path


AUDIO_DIR = r"C:\Users\14899\Downloads\football_audio_public"
TARGET_AUDIO = "尼克斯马刺G1中文解说.mp3"
AUDIO_PATH = os.path.join(AUDIO_DIR, TARGET_AUDIO)
OUTPUT_DIR = str(Path(__file__).with_name("trans_output"))
TERMS_PATH = os.environ.get(
    "WHISPER_TERMS",
    str(Path(__file__).with_name("whisper_terms.json")),
)

MODEL_SIZE = os.environ.get("WHISPER_MODEL", "large-v3")
FAST_MODEL_SIZE = os.environ.get("WHISPER_FAST_MODEL", "large-v3-turbo")
DEVICE = os.environ.get("WHISPER_DEVICE", "cuda")
COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "int8_float16")
LANGUAGE = os.environ.get("WHISPER_LANGUAGE", "zh")
DEFAULT_LOW_LOGPROB = -0.7
DEFAULT_REFINE_PADDING_MS = 1500
DEFAULT_MAX_HOTWORDS = 20
DEFAULT_TERM_SIMILARITY = 0.75


def load_term_corrections(path: str) -> dict[str, str]:
    """Load post-processing replacements without making the model call online."""
    terms_path = Path(path)
    if not terms_path.is_file():
        return {}

    data = json.loads(terms_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "terms" in data:
        data = data["terms"]
    if not isinstance(data, dict):
        raise ValueError("专有名词词典必须是 JSON 对象或包含 terms 对象")

    corrections = {}
    for wrong, right in data.items():
        if not isinstance(wrong, str) or not isinstance(right, str):
            raise ValueError("专有名词词典的键和值必须都是字符串")
        if wrong.strip():
            corrections[wrong] = right
    return corrections


def apply_term_corrections(
    utterances: list[dict], corrections: dict[str, str]
) -> tuple[list[dict], int]:
    """Correct recognized terms while preserving every segment timestamp."""
    if not corrections:
        return utterances, 0

    # Replace longer variants first so a short term cannot partially consume one.
    replacements = sorted(corrections.items(), key=lambda item: len(item[0]), reverse=True)
    corrected_utterances = []
    replacement_count = 0
    for utterance in utterances:
        corrected = dict(utterance)
        text = corrected.get("text", "")
        for wrong, right in replacements:
            occurrences = text.count(wrong)
            if occurrences:
                text = text.replace(wrong, right)
                replacement_count += occurrences
        corrected["text"] = text
        corrected_utterances.append(corrected)
    return corrected_utterances, replacement_count


def collect_dictionary_changes(
    utterances: list[dict], corrections: dict[str, str]
) -> list[dict]:
    """Collect replacement counts without mutating transcript segments."""
    changes = []
    for wrong, right in sorted(corrections.items(), key=lambda item: len(item[0]), reverse=True):
        count = sum(item.get("text", "").count(wrong) for item in utterances)
        if count:
            changes.append({"before": wrong, "after": right, "count": count})
    return changes


def _extract_vocabulary_terms(data) -> list[str]:
    """Read correct terms from the vocabulary section and legacy formats."""
    if isinstance(data, list):
        return data
    if not isinstance(data, dict):
        raise ValueError("预加载词库必须是字符串数组或 JSON 对象")

    terms = []
    if "terms" in data:
        correction_terms = data["terms"]
        if isinstance(correction_terms, dict):
            terms.extend(correction_terms.values())
        elif isinstance(correction_terms, list):
            terms.extend(correction_terms)
        else:
            raise ValueError("词库 terms 必须是对象或字符串数组")
    elif "vocabulary" not in data:
        # Keep accepting the old standalone wrong-to-right mapping format.
        terms.extend(data.values())

    vocabulary = data.get("vocabulary", [])
    if not isinstance(vocabulary, list):
        raise ValueError("词库 vocabulary 必须是字符串数组")
    terms.extend(vocabulary)
    return terms


def load_vocabulary_terms(
    path: str | None,
    corrections: dict[str, str],
    vocabulary_source: str | None = None,
) -> list[str]:
    """Load correct terms from an episode file or the total vocabulary source."""
    source_path = path or vocabulary_source
    if source_path:
        vocabulary_path = Path(source_path)
        if vocabulary_path.is_file():
            terms = _extract_vocabulary_terms(
                json.loads(vocabulary_path.read_text(encoding="utf-8"))
            )
        else:
            terms = []
    else:
        terms = list(corrections.values())

    unique_terms = []
    seen = set()
    for term in terms:
        if isinstance(term, str) and term.strip() and term not in seen:
            unique_terms.append(term.strip())
            seen.add(term)
    return unique_terms


def build_hotword_bundles(terms: list[str], max_terms: int = DEFAULT_MAX_HOTWORDS) -> list[str]:
    """Split a vocabulary into small decoder-friendly hotword bundles."""
    if max_terms <= 0:
        raise ValueError("max_terms 必须大于 0")
    unique_terms = list(dict.fromkeys(term.strip() for term in terms if term.strip()))
    return [
        " ".join(unique_terms[index : index + max_terms])
        for index in range(0, len(unique_terms), max_terms)
    ]


def _normalize_for_matching(text: str) -> str:
    return "".join(
        character.lower()
        for character in text
        if character.isalnum() or "\u4e00" <= character <= "\u9fff"
    )


def _term_similarity(text: str, term: str) -> float:
    normalized_text = _normalize_for_matching(text)
    normalized_term = _normalize_for_matching(term)
    if not normalized_text or not normalized_term:
        return 0.0
    if normalized_term in normalized_text:
        return 1.0

    term_length = len(normalized_term)
    minimum = max(2, term_length - 1)
    maximum = min(len(normalized_text), term_length + 1)
    best = 0.0
    for window_length in range(minimum, maximum + 1):
        for start in range(len(normalized_text) - window_length + 1):
            window = normalized_text[start : start + window_length]
            score = difflib.SequenceMatcher(None, normalized_term, window).ratio()
            if window_length != term_length:
                score *= 0.85
            best = max(best, score)
    return best


def rank_hotwords(text: str, terms: list[str], limit: int = DEFAULT_MAX_HOTWORDS) -> list[str]:
    """Rank vocabulary candidates that resemble a fast-pass transcript segment."""
    if limit <= 0:
        return []
    scored = [
        (index, _term_similarity(text, term), term)
        for index, term in enumerate(dict.fromkeys(terms))
    ]
    scored = [item for item in scored if item[1] >= 0.55]
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [term for _, _, term in scored[:limit]]


def select_episode_vocabulary(
    scan_text: str,
    terms: list[str],
    limit: int = 20,
    corrections: dict[str, str] | None = None,
) -> list[str]:
    """Select one episode-level vocabulary after the fast scan."""
    if limit <= 0:
        return []
    corrections = corrections or {}
    ranked = rank_hotwords(scan_text, terms, limit=limit)
    # Exact mentions deserve priority over approximate matches.
    exact = [
        corrections.get(term, term)
        for term in dict.fromkeys(terms)
        if term in scan_text
    ]
    exact.extend(
        right
        for wrong, right in corrections.items()
        if wrong in scan_text and right not in exact
    )
    ordered = exact + [term for term in ranked if term not in exact]
    return ordered[:limit]


def select_refinement_windows(
    utterances: list[dict],
    duration_ms: int,
    low_logprob: float = DEFAULT_LOW_LOGPROB,
    padding_ms: int = DEFAULT_REFINE_PADDING_MS,
) -> list[dict]:
    """Return merged, padded windows around segments that need a second pass."""
    windows = []
    for utterance in utterances:
        avg_logprob = utterance.get("avg_logprob")
        if avg_logprob is None or avg_logprob >= low_logprob:
            continue
        start_ms = max(0, int(utterance["start_ms"]) - padding_ms)
        end_ms = min(duration_ms, int(utterance["end_ms"]) + padding_ms)
        if end_ms > start_ms:
            windows.append({"start_ms": start_ms, "end_ms": end_ms})

    merged = []
    for window in sorted(windows, key=lambda item: item["start_ms"]):
        if merged and window["start_ms"] <= merged[-1]["end_ms"]:
            merged[-1]["end_ms"] = max(merged[-1]["end_ms"], window["end_ms"])
        else:
            merged.append(window)
    return merged


def _edit_distance(left: str, right: str) -> int:
    """Return the Levenshtein distance for short normalized term candidates."""
    previous = list(range(len(right) + 1))
    for left_index, left_character in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_character in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_character != right_character),
                )
            )
        previous = current
    return previous[-1]


def _term_is_inexactly_present(
    text: str, term: str, similarity_threshold: float
) -> bool:
    """Detect a likely misspelling while allowing only exact raw term matches through."""
    if not term or term in text:
        return False

    normalized_term = _normalize_for_matching(term)
    normalized_text = _normalize_for_matching(text)
    if not normalized_term or not normalized_text:
        return False

    if _term_similarity(text, term) >= similarity_threshold:
        return True

    # Short names can fall below the ratio threshold after one character changes.
    if len(normalized_term) >= 3:
        minimum = max(2, len(normalized_term) - 1)
        maximum = min(len(normalized_text), len(normalized_term) + 1)
        for window_length in range(minimum, maximum + 1):
            for start in range(len(normalized_text) - window_length + 1):
                candidate = normalized_text[start : start + window_length]
                if _edit_distance(normalized_term, candidate) <= 1:
                    return True
    return False


def merge_refinement_windows(windows: list[dict]) -> list[dict]:
    """Merge overlapping or adjacent refinement windows from all screening signals."""
    merged = []
    for window in sorted(windows, key=lambda item: item["start_ms"]):
        if merged and window["start_ms"] <= merged[-1]["end_ms"]:
            merged[-1]["end_ms"] = max(merged[-1]["end_ms"], window["end_ms"])
        else:
            merged.append(dict(window))
    return merged


def select_term_refinement_windows(
    utterances: list[dict],
    corrections: dict[str, str],
    vocabulary: list[str],
    duration_ms: int,
    padding_ms: int = DEFAULT_REFINE_PADDING_MS,
    similarity_threshold: float = 0.75,
) -> list[dict]:
    """Select windows containing exact dictionary errors or inexact proper names."""
    if not 0 < similarity_threshold <= 1:
        raise ValueError("similarity_threshold 必须在 0 和 1 之间")

    terms = list(dict.fromkeys([*vocabulary, *corrections.values()]))
    windows = []
    for utterance in utterances:
        text = utterance.get("text", "")
        has_dictionary_error = any(wrong in text for wrong in corrections)
        has_inexact_term = any(
            _term_is_inexactly_present(text, term, similarity_threshold)
            for term in terms
        )
        if not (has_dictionary_error or has_inexact_term):
            continue
        start_ms = max(0, int(utterance["start_ms"]) - padding_ms)
        end_ms = min(duration_ms, int(utterance["end_ms"]) + padding_ms)
        if end_ms > start_ms:
            windows.append({"start_ms": start_ms, "end_ms": end_ms})
    return merge_refinement_windows(windows)


def merge_refined_utterances(
    fast_utterances: list[dict], refined_utterances: list[dict]
) -> list[dict]:
    """Replace fast segments substantially covered by refined segments."""
    if not refined_utterances:
        return fast_utterances

    refined = sorted(refined_utterances, key=lambda item: item["start_ms"])
    merged = []
    for fast in fast_utterances:
        fast_duration = max(1, fast["end_ms"] - fast["start_ms"])
        covered = False
        for item in refined:
            overlap = max(
                0,
                min(fast["end_ms"], item["end_ms"])
                - max(fast["start_ms"], item["start_ms"]),
            )
            if overlap / fast_duration >= 0.5:
                covered = True
                break
        if not covered:
            merged.append(fast)

    merged.extend(refined)
    return sorted(merged, key=lambda item: (item["start_ms"], item["end_ms"]))


def build_refinement_audit(
    episode_vocabulary: list[str],
    windows: list[dict],
    window_records: list[dict],
    dictionary_changes: list[dict],
    workflow: dict | None = None,
) -> dict:
    """Build a JSON-serializable audit record for one transcription task."""
    audit = {
        "episode_vocabulary": episode_vocabulary,
        "refinement_windows": windows,
        "refinement_records": window_records,
        "dictionary_changes": dictionary_changes,
    }
    if workflow is not None:
        audit["workflow"] = workflow
    return audit


def _console_preview(text: str, limit: int = 300) -> str:
    """Keep terminal reports readable while the audit JSON keeps full text."""
    compact = " ".join(str(text).split())
    if len(compact) <= limit:
        return compact
    return compact[:limit] + "..."


def build_task_report(audit: dict, preview_limit: int = 300) -> str:
    """Format workflow, episode vocabulary, and observable correction changes."""
    workflow = audit.get("workflow", {})
    if workflow:
        lines = [
            "模型流程：",
            f"扫描模型：{workflow.get('scan_model', '未记录')}（仅用于筛选本期词库）",
            f"主文本模型：{workflow.get('main_model', '未记录')}（完整音频转写）",
        ]
    else:
        lines = []
    lines = [
        *lines,
        f"本次预词库（{len(audit.get('episode_vocabulary', []))} 条）："
    ]
    vocabulary = audit.get("episode_vocabulary", [])
    if vocabulary:
        lines.extend(f"{index}. {term}" for index, term in enumerate(vocabulary, start=1))
    else:
        lines.append("无")

    lines.append("窗口精修修改明细（当前流程不使用窗口覆盖）：")
    changed_records = [
        record
        for record in audit.get("refinement_records", [])
        if record.get("before", "") != record.get("after", "")
    ]
    if changed_records:
        for record in changed_records:
            window = record.get("window", {})
            lines.extend(
                [
                    f"[{window.get('start_ms', 0)}ms-{window.get('end_ms', 0)}ms]",
                    f"首轮：{_console_preview(record.get('before', ''), preview_limit)}",
                    f"精修：{_console_preview(record.get('after', ''), preview_limit)}",
                ]
            )
    else:
        lines.append("无可记录修改")

    lines.append("词典修改明细：")
    dictionary_changes = audit.get("dictionary_changes", [])
    if dictionary_changes:
        lines.extend(
            f"{change['before']} -> {change['after']}：{change['count']} 处"
            for change in dictionary_changes
        )
    else:
        lines.append("无可记录修改")
    return "\n".join(lines)


def find_cuda_runtime_dirs() -> list[Path]:
    """Find CUDA DLL directories installed as Python packages on Windows."""
    site_packages = Path(sysconfig.get_paths()["purelib"])
    candidates = [
        site_packages / "nvidia" / "cublas" / "bin",
        site_packages / "nvidia" / "cudnn" / "bin",
        site_packages / "nvidia" / "cuda_nvrtc" / "bin",
    ]
    return [path for path in candidates if path.is_dir()]


def configure_cuda_runtime():
    """Make pip-installed CUDA DLLs visible before loading CTranslate2."""
    handles = []
    for directory in find_cuda_runtime_dirs():
        os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            handles.append(os.add_dll_directory(str(directory)))
    return handles


def build_output_texts(
    audio_filename: str,
    task_id: str,
    duration_ms: int,
    utterances: list[dict],
    language: str = "zh",
) -> tuple[str, str]:
    """Build the two text formats consumed by nba_commentary."""
    texts = [item["text"].strip() for item in utterances if item.get("text", "").strip()]
    separator = "" if language.startswith("zh") else " "
    full_text = separator.join(texts)

    full_content = (
        f"原音频文件: {audio_filename}\n"
        f"音频总时长(ms): {duration_ms}\n\n"
        f"完整转写文本：\n{full_text}"
    )

    detail_lines = [
        f"原音频：{audio_filename}",
        f"任务ID：{task_id}",
        f"时长(ms)：{duration_ms}",
        "=" * 60,
    ]
    if not utterances:
        detail_lines.append("无说话人分句数据")
    else:
        for item in utterances:
            text = item.get("text", "").strip()
            if not text:
                continue
            speaker = item.get("speaker", "Unknown")
            detail_lines.append(
                f"说话人{speaker} | {int(item['start_ms'])}ms-"
                f"{int(item['end_ms'])}ms | {text}"
            )

    return full_content, "\n".join(detail_lines) + "\n"


def load_whisper_model(
    model_size: str,
    device: str,
    compute_type: str,
):
    """Load one model and keep CUDA DLL handles alive for its lifetime."""
    cuda_dll_handles = configure_cuda_runtime() if device == "cuda" else []
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        for handle in cuda_dll_handles:
            handle.close()
        raise RuntimeError(
            "未安装 faster-whisper，请先运行: python -m pip install faster-whisper"
        ) from exc

    print(
        f"加载本地 Whisper 模型: {model_size} "
        f"(device={device}, compute_type={compute_type})"
    )
    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception:
        for handle in cuda_dll_handles:
            handle.close()
        raise
    return model, cuda_dll_handles


def transcribe_with_model(
    model,
    audio_path: str,
    language: str,
    hotwords: str | None = None,
    clip_timestamps: tuple[int, int] | None = None,
) -> tuple[int, list[dict]]:
    """Transcribe using an already-loaded model, optionally on one time window."""
    transcribe_options = {
        "language": language,
        "beam_size": 5,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 500},
    }
    if hotwords:
        transcribe_options["hotwords"] = hotwords
    if clip_timestamps:
        start_ms, end_ms = clip_timestamps
        transcribe_options["clip_timestamps"] = (
            f"{start_ms / 1000:.3f},{end_ms / 1000:.3f}"
        )

    segments, info = model.transcribe(audio_path, **transcribe_options)
    utterances = []
    last_end_ms = 0
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        start_ms = int(round(segment.start * 1000))
        end_ms = int(round(segment.end * 1000))
        last_end_ms = max(last_end_ms, end_ms)
        utterances.append({
            "start_ms": start_ms,
            "end_ms": end_ms,
            "text": text,
            "speaker": "Unknown",
            "avg_logprob": getattr(segment, "avg_logprob", None),
            "no_speech_prob": getattr(segment, "no_speech_prob", None),
        })
        if len(utterances) % 50 == 0:
            print(f"已转写 {len(utterances)} 段，当前位置 {end_ms / 1000:.0f}s")

    info_duration_ms = int(round((info.duration or 0) * 1000))
    return max(info_duration_ms, last_end_ms), utterances


def transcribe_audio(
    audio_path: str,
    model_size: str = MODEL_SIZE,
    device: str = DEVICE,
    compute_type: str = COMPUTE_TYPE,
    language: str = LANGUAGE,
    hotwords: str | None = None,
    clip_timestamps: tuple[int, int] | None = None,
) -> tuple[int, list[dict]]:
    """Transcribe a local file and return duration plus timestamped text."""
    model = None
    cuda_dll_handles = []
    try:
        model, cuda_dll_handles = load_whisper_model(
            model_size=model_size,
            device=device,
            compute_type=compute_type,
        )
        return transcribe_with_model(
            model,
            audio_path,
            language=language,
            hotwords=hotwords,
            clip_timestamps=clip_timestamps,
        )
    finally:
        del model
        for handle in cuda_dll_handles:
            handle.close()
        gc.collect()


def transcribe_two_pass(
    audio_path: str,
    fast_model_size: str = FAST_MODEL_SIZE,
    refine_model_size: str = MODEL_SIZE,
    device: str = DEVICE,
    compute_type: str = COMPUTE_TYPE,
    language: str = LANGUAGE,
    vocabulary: list[str] | None = None,
    corrections: dict[str, str] | None = None,
    low_logprob: float = DEFAULT_LOW_LOGPROB,
    padding_ms: int = DEFAULT_REFINE_PADDING_MS,
    max_hotwords: int = DEFAULT_MAX_HOTWORDS,
    term_similarity: float = DEFAULT_TERM_SIMILARITY,
) -> tuple[int, list[dict], dict]:
    """Scan vocabulary with turbo, then transcribe the full audio with large-v3."""
    scan_duration_ms, fast_utterances = transcribe_audio(
        audio_path,
        model_size=fast_model_size,
        device=device,
        compute_type=compute_type,
        language=language,
    )
    corrections = corrections or {}
    scan_text = "".join(item.get("text", "") for item in fast_utterances)
    episode_vocabulary = select_episode_vocabulary(
        scan_text,
        vocabulary or [],
        limit=min(20, max_hotwords),
        corrections=corrections,
    )
    hotwords = " ".join(episode_vocabulary) or None
    stats = {
        "fast_model": fast_model_size,
        "refine_model": refine_model_size,
        "fast_segments": len(fast_utterances),
        "refine_windows": 0,
        "refined_segments": 0,
        "episode_vocabulary": episode_vocabulary,
        "refinement_windows_data": [],
        "refinement_records": [],
        "workflow": {
            "scan_model": fast_model_size,
            "main_model": refine_model_size,
            "main_pass": "full_audio",
        },
    }
    main_duration_ms, main_utterances = transcribe_audio(
        audio_path,
        model_size=refine_model_size,
        device=device,
        compute_type=compute_type,
        language=language,
        hotwords=hotwords,
    )
    stats["refined_segments"] = len(main_utterances)
    stats["scan_duration_ms"] = scan_duration_ms
    stats["main_segments"] = len(main_utterances)
    return main_duration_ms, main_utterances, stats


def save_transcription(
    audio_path: str,
    output_dir: str,
    duration_ms: int,
    utterances: list[dict],
    language: str = LANGUAGE,
    audit: dict | None = None,
) -> tuple[str, str]:
    """Save local transcription files using the existing naming convention."""
    os.makedirs(output_dir, exist_ok=True)
    audio_filename = Path(audio_path).name
    task_id = f"local_{uuid.uuid4().hex[:12]}"
    full_content, detail_content = build_output_texts(
        audio_filename, task_id, duration_ms, utterances, language=language
    )

    prefix = Path(audio_filename).stem
    full_path = os.path.join(output_dir, f"{prefix}_{task_id}_全文.txt")
    detail_path = os.path.join(output_dir, f"{prefix}_{task_id}_明细.txt")
    Path(full_path).write_text(full_content, encoding="utf-8")
    Path(detail_path).write_text(detail_content, encoding="utf-8")
    if audit is not None:
        audit_path = os.path.join(output_dir, f"{prefix}_{task_id}_精修记录.json")
        Path(audit_path).write_text(
            json.dumps(audit, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return full_path, detail_path


def main() -> None:
    parser = argparse.ArgumentParser(description="本地 faster-whisper 音频转写")
    parser.add_argument("--audio", default=AUDIO_PATH, help="本地音频路径")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="转写输出目录")
    parser.add_argument("--model", default=MODEL_SIZE, help="完整主文本 Whisper 模型名称")
    parser.add_argument(
        "--fast-model",
        default=FAST_MODEL_SIZE,
        help="快速初识别模型名称，默认 large-v3-turbo",
    )
    parser.add_argument("--device", default=DEVICE, help="cuda 或 cpu")
    parser.add_argument("--compute-type", default=COMPUTE_TYPE)
    parser.add_argument("--language", default=LANGUAGE, help="语言代码，例如 zh")
    parser.add_argument(
        "--terms",
        default=TERMS_PATH,
        help="专有名词纠错词典 JSON 路径",
    )
    parser.add_argument(
        "--vocab",
        default=os.environ.get("WHISPER_VOCAB"),
        help="可选的本期词库 JSON 路径；不提供时从 --terms 的总词库中筛选",
    )
    parser.add_argument(
        "--low-logprob",
        type=float,
        default=DEFAULT_LOW_LOGPROB,
        help="兼容旧流程的参数；当前流程不按置信度切窗口",
    )
    parser.add_argument(
        "--refine-padding-ms",
        type=int,
        default=DEFAULT_REFINE_PADDING_MS,
        help="兼容旧流程的参数；当前流程不切精修窗口",
    )
    parser.add_argument(
        "--max-hotwords",
        type=int,
        default=DEFAULT_MAX_HOTWORDS,
        help="本期最多加载的动态专名数",
    )
    parser.add_argument(
        "--term-similarity",
        type=float,
        default=DEFAULT_TERM_SIMILARITY,
        help="筛选本期词库时的专有名词近似匹配阈值",
    )
    parser.add_argument(
        "--single-pass",
        action="store_true",
        help="只运行一次 --model，不做 turbo 词库扫描",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.audio):
        raise FileNotFoundError(f"找不到音频文件: {args.audio}")

    print(f"开始本地转写: {args.audio}")
    corrections = load_term_corrections(args.terms)
    vocabulary = load_vocabulary_terms(
        args.vocab,
        corrections,
        vocabulary_source=args.terms,
    )
    if args.single_pass:
        duration_ms, utterances = transcribe_audio(
            args.audio,
            model_size=args.model,
            device=args.device,
            compute_type=args.compute_type,
            language=args.language,
        )
        pass_stats = {
            "episode_vocabulary": vocabulary[:20],
            "refinement_windows_data": [],
            "refinement_records": [],
            "workflow": {
                "scan_model": None,
                "main_model": args.model,
                "main_pass": "full_audio",
            },
        }
        print(f"单阶段完整转写完成，模型: {args.model}")
    else:
        duration_ms, utterances, pass_stats = transcribe_two_pass(
            args.audio,
            fast_model_size=args.fast_model,
            refine_model_size=args.model,
            device=args.device,
            compute_type=args.compute_type,
            language=args.language,
            vocabulary=vocabulary,
            corrections=corrections,
            low_logprob=args.low_logprob,
            padding_ms=args.refine_padding_ms,
            max_hotwords=args.max_hotwords,
            term_similarity=args.term_similarity,
        )
        print(
            f"两阶段转写完成: 词库扫描 {pass_stats['fast_segments']} 段，"
            f"完整主文本 {pass_stats['main_segments']} 段，"
            f"主文本模型 {pass_stats['refine_model']}"
        )
    dictionary_changes = collect_dictionary_changes(utterances, corrections)
    utterances, replacement_count = apply_term_corrections(utterances, corrections)
    audit = build_refinement_audit(
        episode_vocabulary=pass_stats["episode_vocabulary"],
        windows=pass_stats["refinement_windows_data"],
        window_records=pass_stats["refinement_records"],
        dictionary_changes=dictionary_changes,
        workflow=pass_stats.get("workflow"),
    )
    print(build_task_report(audit))
    print(
        f"专有名词纠正: {replacement_count} 处，"
        f"词典条目: {len(corrections)} 条"
    )
    full_path, detail_path = save_transcription(
        args.audio,
        args.output_dir,
        duration_ms,
        utterances,
        language=args.language,
        audit=audit,
    )
    print(f"转写完成，共 {len(utterances)} 段")
    print(f"全文保存: {full_path}")
    print(f"明细保存: {detail_path}")
    audit_path = Path(full_path).with_name(
        Path(full_path).name.replace("_全文.txt", "_精修记录.json")
    )
    print(f"精修记录保存: {audit_path}")


if __name__ == "__main__":
    main()
