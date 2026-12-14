"""Tests for the lite tts.py edge-tts backend: prosody emulation, spoken-layer
homophone substitution for polyphones, MP3->WAV synthesis and truncation
guards. Network calls are mocked; ffmpeg transcodes real silent/sine MP3s."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types

import pytest

LITE_TTS = os.path.join(
    os.path.dirname(__file__), os.pardir,
    "skills", "video-podcast-maker-lite", "scripts", "tts.py",
)
spec = importlib.util.spec_from_file_location("lite_tts_edge", LITE_TTS)
lite_tts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lite_tts)

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="ffmpeg/ffprobe not installed",
)


# ---------------------------------------------------------------------------
# Pinyin normalization & homophone map
# ---------------------------------------------------------------------------

def test_normalize_pinyin_syllable_marks_digits_and_neutral():
    assert lite_tts.normalize_pinyin_syllable("háng") == "hang2"
    assert lite_tts.normalize_pinyin_syllable("hang2") == "hang2"
    assert lite_tts.normalize_pinyin_syllable("lǚ") == "lv3"
    assert lite_tts.normalize_pinyin_syllable("le") == "le5"
    assert lite_tts.normalize_pinyin_syllable("le0") == "le5"
    assert lite_tts.normalize_pinyin_syllable("hang6") is None
    assert lite_tts.normalize_pinyin_syllable("") is None


def test_build_homophone_map_auto_explicit_and_unresolved():
    hom, unresolved = lite_tts.build_homophone_map({
        "命令行": "mìng lìng háng",
        "长上下文": "cháng shàng xià wén",   # unlisted syllables keep original char
        "重跑": "chóng pǎo => 虫跑",
        "Qwen": "qiān wèn",                 # Latin word needs '=>' or aliases.json
        "忽略": "off",
    })
    assert hom == {"命令行": "命令航", "长上下文": "常上下文", "重跑": "虫跑"}
    assert unresolved == {"Qwen"}


def test_build_homophone_map_rejects_empty_override():
    with pytest.raises(ValueError, match="empty homophone"):
        lite_tts.build_homophone_map({"命令行": "mìng lìng háng => "})


def test_apply_phonemes_ignores_explicit_edge_override():
    out = lite_tts.apply_phonemes("打开命令行", {"命令行": "mìng lìng háng => 命令航"})
    assert 'ph="ming 4 ling 4 hang 2">命令行</phoneme>' in out


# ---------------------------------------------------------------------------
# Spoken-layer substitution & boundary round-trip
# ---------------------------------------------------------------------------

def test_pronounce_homophones_round_trip_to_display_text():
    text = "在命令行里重跑长上下文，一共 10 行。"
    hom = {"命令行": "命令航", "重跑": "虫跑", "长上下文": "常上下文"}
    spoken, pairs = lite_tts.pronounce(text, homophones=hom)
    assert spoken == "在命令航里虫跑常上下文，一共 十行。"
    assert ("命令航", "命令行") in pairs and ("虫跑", "重跑") in pairs

    # Simulate per-token TTS boundaries on the spoken text (punctuation omitted).
    raw = []
    t = 0
    for tok in ["在", "命", "令", "航", "里", "虫", "跑", "常", "上", "下", "文",
                "，", "一", "共", "十", "行", "。"]:
        if tok not in "，。":
            raw.append({"text": tok, "offset": t, "duration": 2_000_000})
        t += 2_000_000
    mapped = lite_tts.map_boundaries_to_display(
        lite_tts.merge_boundaries(spoken, raw), pairs)
    assert "".join(b["text"] for b in mapped) == text


def test_pronounce_homophones_longest_first():
    hom = {"一行": "亿航", "一行命令": "亿航命令"}
    spoken, pairs = lite_tts.pronounce("跑一行命令，再写一行。", homophones=hom)
    assert spoken == "跑亿航命令，再写亿航。"
    assert pairs == [("亿航命令", "一行命令"), ("亿航", "一行")]


# ---------------------------------------------------------------------------
# Prosody validation & style emulation
# ---------------------------------------------------------------------------

def test_resolve_prosody_edge_style_stacks_with_rate():
    rate, pitch, vol, note = lite_tts.resolve_prosody("edge", "gentle", "+8%")
    assert (rate, pitch, vol) == ("+5%", "-2Hz", "-2%")
    assert "style=gentle" in note

    rate, pitch, vol, _ = lite_tts.resolve_prosody("edge", "cheerful", "+0%")
    assert (rate, pitch, vol) == ("+3%", "+3Hz", "+0%")


def test_resolve_prosody_azure_keeps_style_out_of_prosody():
    rate, pitch, vol, note = lite_tts.resolve_prosody("azure", "gentle", "+8%")
    assert (rate, pitch, vol, note) == ("+8%", "+0Hz", "+0%", "")


@pytest.mark.parametrize("kwargs", [
    {"backend": "edge", "style": "angry", "rate": "+0%"},
    {"backend": "edge", "style": "", "rate": "fast"},
    {"backend": "edge", "style": "", "rate": "+0%", "pitch": "high"},
    {"backend": "edge", "style": "", "rate": "+0%", "volume": "loud"},
])
def test_resolve_prosody_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        lite_tts.resolve_prosody(**kwargs)


def test_preflight_flags_unresolved_homophones_unless_aliased(capsys):
    sections = [{"name": "hero", "text": "基于 Qwen 模型。"}]
    assert lite_tts.preflight(sections, {}, {"Qwen": "千问"}, {"Qwen"}) == 0
    assert lite_tts.preflight(sections, {"Qwen": "qiān wèn"}, {}, {"Qwen"}) == 1
    assert "=> 同音词" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# _synth_edge_once: real ffmpeg MP3 -> WAV, mocked edge_tts stream
# ---------------------------------------------------------------------------

def _make_mp3(path, seconds):
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         "-ar", "24000", "-ac", "1", "-b:a", "48k", str(path)],
        capture_output=True, check=True)


@needs_ffmpeg
def test_synth_edge_once_transcodes_mp3_and_collects_ticks(tmp_path, monkeypatch):
    src_mp3 = tmp_path / "src.mp3"
    _make_mp3(src_mp3, 1.0)
    mp3_bytes = src_mp3.read_bytes()
    seen = {}

    class FakeCommunicate:
        def __init__(self, text, voice, **kwargs):
            seen.update(text=text, voice=voice, **kwargs)

        def stream_sync(self):
            yield {"type": "audio", "data": mp3_bytes[: len(mp3_bytes) // 2]}
            yield {"type": "WordBoundary", "offset": 1_000_000,
                   "duration": 4_000_000, "text": "命令航"}
            yield {"type": "audio", "data": mp3_bytes[len(mp3_bytes) // 2:]}

    monkeypatch.setitem(sys.modules, "edge_tts", types.SimpleNamespace(Communicate=FakeCommunicate))
    part = tmp_path / "part_0.wav"
    dur, raw = lite_tts._synth_edge_once(
        "命令航", "zh-CN-XiaoxiaoNeural", "+5%", "-2Hz", "+0%", str(part),
        proxy="http://127.0.0.1:7890")

    assert seen["boundary"] == "WordBoundary"
    assert (seen["rate"], seen["pitch"], seen["volume"]) == ("+5%", "-2Hz", "+0%")
    assert seen["proxy"] == "http://127.0.0.1:7890"
    assert dur == pytest.approx(1.0, abs=0.05)
    assert raw == [{"offset": 1_000_000, "duration": 4_000_000, "text": "命令航"}]
    assert not (tmp_path / "part_0.wav.mp3").exists()
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate,channels,codec_name",
         "-of", "json", str(part)], text=True)
    stream = json.loads(probe)["streams"][0]
    assert stream == {"sample_rate": "24000", "channels": 1, "codec_name": "pcm_s16le"}


@needs_ffmpeg
def test_synth_edge_once_rejects_truncated_or_boundaryless_audio(tmp_path, monkeypatch):
    src_mp3 = tmp_path / "src.mp3"
    _make_mp3(src_mp3, 3.0)
    mp3_bytes = src_mp3.read_bytes()

    def run_with(chunks):
        class FakeCommunicate:
            def __init__(self, *a, **kw):
                pass

            def stream_sync(self):
                yield from chunks

        monkeypatch.setitem(sys.modules, "edge_tts", types.SimpleNamespace(Communicate=FakeCommunicate))
        part = tmp_path / "part_0.wav"
        with pytest.raises(RuntimeError):
            lite_tts._synth_edge_once("测试", "zh-CN-XiaoxiaoNeural", "+0%", "+0Hz", "+0%", str(part))
        assert not (tmp_path / "part_0.wav.mp3").exists()

    # 3 s of audio but the last word ends at 0.5 s -> truncated
    run_with([
        {"type": "audio", "data": mp3_bytes},
        {"type": "WordBoundary", "offset": 0, "duration": 5_000_000, "text": "测"},
    ])
    # Audio but zero word boundaries -> cannot build subtitles
    run_with([{"type": "audio", "data": mp3_bytes}])


# ---------------------------------------------------------------------------
# CLI end-to-end on edge (fake network, real file outputs)
# ---------------------------------------------------------------------------

@needs_ffmpeg
def test_main_edge_applies_homophones_and_style(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "videos" / "demo").mkdir(parents=True)
    script = tmp_path / "podcast.txt"
    script.write_text("[SECTION:hero|开场]\n在命令行里重跑，速度提升 10 倍。\n", encoding="utf-8")
    (tmp_path / "phonemes.json").write_text(
        json.dumps({"命令行": "mìng lìng háng", "重跑": "chóng pǎo"}, ensure_ascii=False),
        encoding="utf-8")
    captured = {}

    def fake_edge(spoken, voice, rate, pitch, volume, part_file, proxy=None):
        captured.update(spoken=spoken, rate=rate, pitch=pitch, volume=volume)
        toks = [ch for ch in spoken if ch not in "，。"]
        raw = [{"text": ch, "offset": i * 2_000_000, "duration": 1_800_000}
               for i, ch in enumerate(toks)]
        dur = len(toks) * 0.2
        import wave
        with wave.open(part_file, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(b"\x00\x00" * int(24000 * dur))
        return dur, raw

    monkeypatch.setattr(lite_tts, "_synth_edge_once", fake_edge)
    out = tmp_path / "out"
    rc = lite_tts.main([str(script), str(out), "--style", "gentle", "--rate", "+8%"])
    assert rc == 0
    assert captured["spoken"].startswith("在命令航里虫跑")
    assert (captured["rate"], captured["pitch"], captured["volume"]) == ("+5%", "-2Hz", "-2%")
    srt = (out / "podcast_audio.srt").read_text(encoding="utf-8")
    assert "在命令行里重跑，速度提升 10 倍" in srt
    assert "命令航" not in srt and "虫跑" not in srt and "十倍" not in srt
    assert "Backend: edge" in capsys.readouterr().out
