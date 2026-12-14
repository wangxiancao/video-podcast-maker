#!/usr/bin/env python3
"""Video Podcast Maker Lite TTS: script -> edge-tts (default, no key) or Azure
Speech (SSML, optional) -> audio + SRT + timing.

Single file, no extra skills. One section per synthesis, concatenated with
ffmpeg, so section timings are exact by construction.

Usage:
  python3 tts.py <podcast.txt> <output_dir> [--backend edge|azure]
                 [--voice V] [--style S] [--rate R] [--pitch P] [--volume V]
                 [--proxy URL] [--phonemes FILE] [--aliases FILE] [--check]

Output: podcast_audio.wav, podcast_audio.srt, timing.json, cues.json.
Env fallbacks: TTS_BACKEND / TTS_VOICE / TTS_STYLE / TTS_RATE / TTS_PITCH /
TTS_VOLUME / TTS_PROXY.
"""
import argparse
import json
import math
import os
import re
import sys
import subprocess
import time

# ---------------------------------------------------------------------------
# Number conversion
# ---------------------------------------------------------------------------

_CN_DIGITS = "零一二三四五六七八九"
_CN_UNITS = ["", "十", "百", "千"]


def _four_to_cn(s):
    """1-4 digit string -> Chinese, e.g. '1200' -> 一千二百, '1005' -> 一千零五."""
    res = ""
    zero = False
    for i, ch in enumerate(s):
        d = int(ch)
        unit = _CN_UNITS[len(s) - 1 - i]
        if d == 0:
            if res:
                zero = True
            continue
        if zero:
            res += "零"
            zero = False
        res += _CN_DIGITS[d] + unit
    return res


def int_to_cn(n):
    """Integer -> Chinese reading, e.g. 5600 -> 五千六百, 19 -> 十九."""
    n = int(n)
    if n == 0:
        return "零"
    big = ["", "万", "亿", "万亿"]
    s = str(n)
    groups = []
    while s:
        groups.insert(0, s[-4:])
        s = s[:-4]
    parts = []
    for idx, g in enumerate(groups):
        val = int(g)
        if val == 0:
            continue
        if parts and val < 1000:
            parts.append("零")
        parts.append(_four_to_cn(g) + big[len(groups) - 1 - idx])
    res = "".join(parts)
    if res.startswith("一十"):
        res = res[1:]
    return res


def num_to_cn(s):
    """'86.1' -> 八十六点一, '5600' -> 五千六百."""
    if "." in s:
        ip, dp = s.split(".", 1)
        return int_to_cn(ip) + "点" + "".join(_CN_DIGITS[int(c)] for c in dp)
    return int_to_cn(s)


# ---------------------------------------------------------------------------
# Pronunciation layer (display -> spoken, boundaries mapped back for subtitles)
# ---------------------------------------------------------------------------

PRONUNCIATION_ALIASES = {
    "MoE": "M O E",
    "FP8": "F P 八",
    "Qwen": "千问",
    "Ornith-1.5": "Ornith 一点五",
    "1M": "一兆",
}

LETTER_WORD_ALIASES = {
    "qwen": "千问",
}

# Quantifier words glued to a spoken number ("10 倍" -> 十倍, "57 分" ->
# 五十七分, "0.045 美元" -> 零点零四五美元) so the TTS keeps the number and its
# quantifier in one unit instead of pausing. Longest word matches first.
_CN_QWORDS = (
    "美元", "小时", "分钟", "公斤", "公里", "万人", "亿人", "百万", "千万",
    "倍", "个", "层", "名", "分", "秒", "天", "月", "年", "岁", "元", "万", "行",
    "亿", "点", "份", "位", "次", "条", "张", "件", "台", "只", "本", "套",
    "架", "批", "轮", "项", "组", "段", "页", "版", "款",
)
# A spoken token ending in these characters is a full number reading.
_CN_NUM_CHARS = "点十百千万亿零一二三四五六七八九"


def _mixed_token_to_spoken(token):
    """'9B' -> 九B, '35B' -> 三十五B, 'Qwen3.5' -> 千问三点五."""
    def repl(m):
        if m.group(1):
            return LETTER_WORD_ALIASES.get(m.group(1).lower(), m.group(1))
        return num_to_cn(m.group(2))
    return re.sub(r"([A-Za-z]+)|([0-9]+(?:\.[0-9]+)?)", repl, token)


# Number-bearing token: 9B / 35B / 86.1 / 5600 / A3B / Qwen3.5 ...
_MIXED_TOKEN_RE = re.compile(r"[A-Za-z]*[0-9]+(?:\.[0-9]+)?[A-Za-z]*")


def pronounce(text, alias_dict=None, homophones=None):
    """Convert display text to the SPOKEN layer.

    `homophones` maps whole words to same-reading Chinese homophones (used on
    the edge backend, which rejects SSML <phoneme> tags). Substitutions are
    recorded in `pairs` so map_boundaries_to_display() restores the original
    word in subtitles.

    Returns (spoken_text, pairs) where pairs is an ordered list of
    (spoken, display) for map_boundaries_to_display().
    """
    alias_dict = alias_dict if alias_dict is not None else PRONUNCIATION_ALIASES
    aliases = sorted(alias_dict, key=len, reverse=True)
    hom_words = sorted((homophones or {}), key=len, reverse=True)
    pairs = []
    out = []
    i = 0
    while i < len(text):
        ch = text[i]
        hom_hit = False
        if not ch.isascii():
            for w in hom_words:
                if text.startswith(w, i):
                    hom = homophones[w]
                    if hom != w:
                        out.append(hom)
                        pairs.append((hom, w))
                        i += len(w)
                        hom_hit = True
                    break
            if hom_hit:
                continue
        if ch.isascii() and ch.isalnum():
            hit = False
            for d in aliases:
                if text.startswith(d, i):
                    spoken = alias_dict[d]
                    out.append(spoken)
                    pairs.append((spoken, d))
                    i += len(d)
                    hit = True
                    break
            if hit:
                continue
            m = _MIXED_TOKEN_RE.match(text, i)
            if m:
                token = m.group(0)
                spoken = _mixed_token_to_spoken(token)
                end = m.end()
                # Glue a directly-following quantifier word to a spoken number
                # so the TTS reads 十倍 as one unit instead of inserting a pause
                # between the number word and its quantifier.
                if end < len(text) and spoken and spoken[-1] in _CN_NUM_CHARS:
                    j = end
                    while j < len(text) and text[j].isspace():
                        j += 1
                    matched = False
                    for w in _CN_QWORDS:
                        if text[j : j + len(w)] == w:
                            spoken = spoken + w
                            pairs.append((spoken, text[i : j + len(w)]))
                            out.append(spoken)
                            i = j + len(w)
                            matched = True
                            break
                    if matched:
                        continue
                if spoken != token:
                    pairs.append((spoken, token))
                out.append(spoken)
                i = m.end()
                continue
        out.append(ch)
        i += 1
    return "".join(out), pairs


def map_boundaries_to_display(word_boundaries, pairs):
    """Rewrite spoken-text word boundaries so subtitles show the display text.

    `pairs` is the ordered (spoken, display) list from pronounce(). The spoken
    forms are located sequentially in a space-stripped view of the boundary
    stream (the TTS drops the spaces of letter aliases); each match becomes one
    display-text boundary spanning the matched run, timing split
    proportionally. Unmatched pairs are left as spoken.
    """
    if not pairs or not word_boundaries:
        return word_boundaries
    concat = "".join(wb["text"] for wb in word_boundaries)
    spans = []
    pos = 0
    for wb in word_boundaries:
        spans.append((pos, pos + len(wb["text"])))
        pos += len(wb["text"])

    flat_chars = []
    fmap = []
    for ci, ch in enumerate(concat):
        if ch != " ":
            fmap.append(ci)
            flat_chars.append(ch)
    flat = "".join(flat_chars)

    reps = []
    cur = 0
    for spoken, display in pairs:
        sf = spoken.replace(" ", "")
        j = flat.find(sf, cur)
        if j == -1:
            print(f"  ⚠ 边界映射未命中: {spoken} → {display} (字幕保留读音文本)")
            continue
        reps.append((fmap[j], fmap[j + len(sf) - 1] + 1, display))
        cur = j + len(sf)
    if not reps:
        return word_boundaries

    def time_at(p):
        for (s, e), wb in zip(spans, word_boundaries, strict=True):
            if s <= p <= e:
                ratio = (p - s) / max(1, e - s)
                return wb["offset"] + wb["duration"] * ratio
        return word_boundaries[-1]["offset"] + word_boundaries[-1]["duration"]

    out = []
    pos = 0
    ri = 0
    while pos < len(concat):
        if ri < len(reps) and reps[ri][0] == pos:
            s, e, disp = reps[ri]
            out.append({"text": disp, "offset": time_at(s), "duration": time_at(e) - time_at(s)})
            pos = e
            ri += 1
            continue
        nxt = reps[ri][0] if ri < len(reps) else len(concat)
        e = min(nxt, len(concat))
        for s, be in spans:
            if s <= pos < be:
                e = min(e, be)
                break
        piece = concat[pos:e]
        out.append({
            "text": piece,
            "offset": time_at(pos),
            "duration": time_at(e) - time_at(pos),
        })
        pos = e
    return out


# ---------------------------------------------------------------------------
# Phoneme dictionary (multi-character words -> SSML phoneme tags)
# ---------------------------------------------------------------------------

_TONE_MAP = {
    "ā": ("a", 1), "á": ("a", 2), "ǎ": ("a", 3), "à": ("a", 4),
    "ē": ("e", 1), "é": ("e", 2), "ě": ("e", 3), "è": ("e", 4),
    "ī": ("i", 1), "í": ("i", 2), "ǐ": ("i", 3), "ì": ("i", 4),
    "ō": ("o", 1), "ó": ("o", 2), "ǒ": ("o", 3), "ò": ("o", 4),
    "ū": ("u", 1), "ú": ("u", 2), "ǔ": ("u", 3), "ù": ("u", 4),
    "ǖ": ("v", 1), "ǘ": ("v", 2), "ǚ": ("v", 3), "ǜ": ("v", 4),
}


def pinyin_to_sapi(pinyin):
    """Tone-marked pinyin -> SAPI alphabet, e.g. 'tóng háng' -> 'tong 2 hang 2'.

    Neutral tone = 5; ü -> v (SAPI has no ü).
    """
    syllables = pinyin.split()
    out = []
    for syl in syllables:
        plain = []
        tone = 5
        for ch in syl:
            if ch in _TONE_MAP:
                base, t = _TONE_MAP[ch]
                plain.append(base)
                tone = t
            else:
                plain.append(ch)
        out.append("".join(plain) + " " + str(tone))
    return " ".join(out)


# Common, TTS-safe Chinese characters keyed by normalized syllable (base + tone,
# v = ü). Used to give edge-tts the exact syllables of a phonemes.json entry
# without SSML <phoneme>: 命令行 (mìng lìng háng) -> 命令航 -> subtitles map back
# to 命令行. Syllables not listed keep their original character, so a word only
# needs its polyphonic characters covered here (or an explicit '=>' override).
SYLLABLE_HOMOPHONES = {
    "bai3": "百", "ban1": "班", "bei1": "杯", "ben3": "本", "bi3": "比",
    "bi4": "必", "bian4": "变", "bie2": "别", "bing4": "并", "bu3": "补",
    "bu4": "部", "cai2": "材", "ce4": "测", "cha1": "差", "cha2": "茶",
    "cha4": "岔", "chai1": "拆", "chang2": "常", "che1": "车", "chen2": "沉",
    "cheng2": "成", "chi1": "吃", "chong1": "充", "chong2": "虫",
    "chu1": "出", "chu3": "储", "chu4": "处", "chuang1": "窗", "ci3": "此",
    "ci4": "次", "cuo4": "错", "da1": "答", "da3": "打", "da4": "大",
    "dai4": "代", "dan1": "单", "dan4": "但", "dang1": "当", "dang4": "当",
    "dao3": "导", "dao4": "道", "de5": "的", "dian1": "颠", "dian3": "点",
    "diao4": "掉", "dong4": "动", "du4": "度", "duan3": "短", "duan4": "断",
    "dui4": "对", "dun4": "顿", "duo1": "多", "fa1": "发", "fan3": "反",
    "fang3": "仿", "fang4": "放", "fen1": "分", "fen4": "份", "fu4": "复",
    "gai1": "该", "gan1": "干", "gan4": "干", "gao4": "告", "ge2": "格",
    "ge4": "个", "gong1": "工", "gong4": "供", "guan1": "关", "guan4": "灌",
    "gui1": "归", "hang2": "航", "hao3": "好", "he2": "何", "heng2": "衡", "hu1": "乎",
    "hu2": "胡", "hua2": "滑", "hua4": "画", "huai2": "怀", "huan2": "环",
    "huan4": "换", "huang2": "黄", "hui4": "会", "huo2": "活", "ji1": "机",
    "ji2": "集", "ji3": "几", "ji4": "记", "jia1": "家", "jia3": "假",
    "jia4": "价", "jian1": "间", "jian4": "建", "jiang3": "奖", "jiao1": "教",
    "jiao4": "叫", "jie2": "节", "jin4": "进", "jing4": "境", "jiu3": "九",
    "ju4": "距", "jue2": "绝", "kai1": "开", "ka3": "卡", "kou3": "口",
    "kuai4": "块", "kuan3": "款", "lei4": "类", "li3": "理", "li4": "力",
    "lian4": "练", "liang2": "良", "liang4": "量", "lie4": "列", "ling4": "令",
    "liu2": "流", "lu4": "路", "lv3": "旅", "ma3": "马", "mao4": "帽",
    "ming2": "明", "ming4": "命", "mo2": "模", "mu2": "模", "nian2": "年",
    "ni3": "拟", "pai1": "拍", "pai2": "排", "pian1": "篇", "pian4": "片",
    "pin2": "频", "qi1": "期", "qi2": "其", "qi3": "起", "qi4": "器",
    "qia3": "卡", "qian1": "千", "qin2": "琴", "qing2": "情", "qing3": "请",
    "qing4": "庆", "qu1": "区", "qu3": "取", "quan2": "全", "ran2": "然",
    "ren4": "认", "ri4": "日", "ru2": "如", "san1": "三", "san4": "散",
    "shan4": "善", "shang4": "上", "shao3": "少", "she4": "设", "shen1": "深",
    "shen4": "慎", "sheng1": "生", "sheng3": "省", "shi1": "施", "shi2": "时",
    "shi3": "使", "shi4": "是", "shou4": "受", "shu1": "书", "shu3": "属",
    "shu4": "数", "shui4": "睡", "shun4": "顺", "shuo1": "说", "si4": "四",
    "song4": "送", "suan4": "算", "sui2": "随", "suo3": "所", "ta1": "它",
    "tai4": "太", "tan2": "谈", "tang2": "堂", "te4": "特", "ti2": "题",
    "tian1": "天", "tiao2": "条", "ting1": "听", "tong2": "同", "tong3": "统",
    "tou2": "头", "tu1": "推", "tui1": "推", "tui4": "退", "tuo3": "妥",
    "wa1": "挖", "wai4": "外", "wan2": "完", "wan3": "晚", "wang3": "网",
    "wei1": "危", "wei2": "为", "wei3": "伟", "wei4": "位", "wen2": "文",
    "wen3": "稳", "wen4": "问", "wo3": "我", "wu2": "无", "wu3": "五",
    "xi1": "西", "xi2": "习", "xi3": "洗", "xi4": "细", "xia4": "下",
    "xian1": "先", "xian3": "显", "xian4": "线", "xiang1": "相",
    "xiang3": "想", "xiang4": "向", "xiao3": "小", "xiao4": "校",
    "xin1": "新", "xin4": "信", "xing2": "形", "xing4": "性", "xiong2": "雄",
    "xiu1": "修", "xiu4": "秀", "xu1": "需", "xu2": "徐", "xu3": "许",
    "xu4": "序", "xuan2": "旋", "xue2": "学", "xun4": "训", "ya1": "压",
    "yan2": "言", "yang1": "央", "yang2": "羊", "yang3": "养", "yang4": "样",
    "yao4": "要", "ye3": "也", "ye4": "业", "yi1": "一", "yi2": "移",
    "yi3": "以", "yi4": "亿", "yin1": "因", "yin2": "银", "yin3": "引",
    "yin4": "印", "ying1": "应", "ying2": "营", "ying3": "影", "ying4": "映",
    "yong1": "拥", "yong3": "永", "yong4": "用", "you1": "优", "you2": "由",
    "you3": "有", "you4": "又", "yu2": "鱼", "yu3": "与", "yu4": "育",
    "yuan2": "原", "yuan3": "远", "yuan4": "院", "yue4": "月", "yun2": "云",
    "yun4": "运", "zai4": "在", "zao4": "燥", "ze2": "则", "zen3": "怎",
    "zeng1": "增", "zha1": "扎", "zhan3": "展", "zhang3": "掌", "zhang4": "丈",
    "zhao4": "照", "zhe2": "折", "zhe4": "这", "zhen1": "真", "zhen4": "阵",
    "zheng1": "争", "zheng3": "整", "zheng4": "正", "zhi1": "之", "zhi2": "直",
    "zhi3": "只", "zhi4": "置", "zhong1": "中", "zhong3": "肿", "zhong4": "众",
    "zhou1": "周", "zhu1": "朱", "zhu2": "竹", "zhu3": "主", "zhu4": "注",
    "zhua1": "抓", "zhuan3": "转", "zhuan4": "转", "zhuang1": "装",
    "zhuo2": "酌", "zi1": "资", "zi3": "子", "zi4": "自", "zong1": "宗",
    "zong3": "总", "zou3": "走", "zu2": "足", "zu3": "组", "zui4": "最",
    "zun1": "尊", "zuo2": "昨", "zuo3": "左", "zuo4": "做",
}


def normalize_pinyin_syllable(syl):
    """'háng' / 'hang2' / 'hang' -> 'hang2' / 'hang5' (ü -> v; 0 = neutral)."""
    syl = syl.strip().lower()
    if not syl:
        return None
    tone = "5"
    if syl[-1].isdigit():
        if syl[-1] not in "012345":
            return None
        tone = "5" if syl[-1] == "0" else syl[-1]
        syl = syl[:-1]
    plain = []
    for ch in syl:
        if ch in _TONE_MAP:
            b, t = _TONE_MAP[ch]
            plain.append(b)
            tone = str(t)
        elif ch == "ü":
            plain.append("v")
        elif "a" <= ch <= "z":
            plain.append(ch)
        else:
            return None
    return "".join(plain) + tone


def parse_phoneme_value(value):
    """'mìng lìng háng' or 'mìng lìng háng => 命令航' -> (pinyin, homophone|None).

    Falsy or 'off' values return (None, None).
    """
    if not value or str(value).strip().lower() == "off":
        return None, None
    raw = str(value)
    if "=>" in raw:
        py, hom = raw.split("=>", 1)
        if not hom.strip():
            raise ValueError(f"empty homophone after '=>' in phoneme entry: {raw!r}")
        return py.strip(), hom.strip()
    return raw.strip(), None


def build_homophone_map(phoneme_dict):
    """Resolve phoneme-dict entries to spoken-layer homophones for edge-tts.

    Returns (homophones, unresolved): `homophones` maps display word -> spoken
    homophone; `unresolved` lists words whose value has no '=>' override and
    cannot be aligned syllable-by-syllable (e.g. Latin words like Qwen).
    """
    homophones = {}
    unresolved = set()
    for word, value in phoneme_dict.items():
        pinyin, explicit = parse_phoneme_value(value)
        if pinyin is None:
            continue
        if explicit:
            homophones[word] = explicit
            continue
        syllables = [normalize_pinyin_syllable(s) for s in pinyin.split()]
        if any(s is None for s in syllables):
            unresolved.add(word)
            continue
        if len(word) == len(syllables) and all("\u4e00" <= c <= "\u9fff" for c in word):
            homophones[word] = "".join(
                SYLLABLE_HOMOPHONES.get(s, ch) for ch, s in zip(word, syllables)
            )
        else:
            unresolved.add(word)
    return homophones, unresolved


def apply_phonemes(text, phoneme_dict):
    """Wrap multi-character dict words in <phoneme alphabet="sapi"> tags.

    Longest words first, placeholders prevent nested re-tags. A dict entry
    whose value is falsy or "off" is skipped (MiniMax neutralizer convention).
    """
    if not phoneme_dict:
        return text
    sorted_words = sorted(phoneme_dict, key=len, reverse=True)
    placeholders = {}
    result = text
    for i, word in enumerate(sorted_words):
        if word not in result:
            continue
        pinyin, _hom = parse_phoneme_value(phoneme_dict[word])
        if pinyin is None:
            continue
        placeholder = f"__PH_{i}__"
        placeholders[placeholder] = (word, pinyin)
        result = result.replace(word, placeholder)
    for placeholder, (word, pinyin) in placeholders.items():
        ph = pinyin_to_sapi(pinyin)
        tag = f'<phoneme alphabet="sapi" ph="{ph}">{word}</phoneme>'
        result = result.replace(placeholder, tag)
    return result


def load_phoneme_dict(input_path, explicit=None):
    """Load the phoneme dict: an explicit --phonemes file REPLACES the merge
    (global + project); otherwise global ~/.video-podcast-maker/phonemes.json
    and the phonemes.json next to the input are merged, project wins. Keys
    starting with '_' are comments and are skipped.
    """
    if explicit:
        if not os.path.exists(explicit):
            return {}
        with open(explicit, encoding="utf-8") as f:
            data = json.load(f)
        return {k: v for k, v in data.items() if not k.startswith("_")}

    merged = {}
    global_path = os.path.join(
        os.path.expanduser("~/.video-podcast-maker"), "phonemes.json")
    if os.path.exists(global_path):
        with open(global_path, encoding="utf-8") as f:
            data = json.load(f)
        merged.update({k: v for k, v in data.items() if not k.startswith("_")})
    project_path = os.path.join(
        os.path.dirname(os.path.abspath(input_path)), "phonemes.json")
    if os.path.exists(project_path):
        with open(project_path, encoding="utf-8") as f:
            data = json.load(f)
        merged.update({k: v for k, v in data.items() if not k.startswith("_")})
    return merged


def load_aliases(input_path, explicit=None):
    """Load pronunciation aliases, same priority as load_phoneme_dict:
    an explicit --aliases file replaces the merge, otherwise global
    ~/.video-podcast-maker/aliases.json + the aliases.json next to the input
    are merged (project wins)."""
    if explicit:
        if not os.path.exists(explicit):
            return {}
        with open(explicit, encoding="utf-8") as f:
            return json.load(f)

    merged = {}
    global_path = os.path.join(
        os.path.expanduser("~/.video-podcast-maker"), "aliases.json")
    if os.path.exists(global_path):
        with open(global_path, encoding="utf-8") as f:
            merged.update(json.load(f))
    project_path = os.path.join(
        os.path.dirname(os.path.abspath(input_path)), "aliases.json")
    if os.path.exists(project_path):
        with open(project_path, encoding="utf-8") as f:
            merged.update(json.load(f))
    return merged


# ---------------------------------------------------------------------------
# Pre-flight lint (runs on every invocation; --check stops after it)
# ---------------------------------------------------------------------------

# Shapes where the polyphone takes its minority reading and the TTS tends to pick
# the majority one. A hit is reported unless a whole-word phoneme-dict entry
# already covers that character. (pattern, polyphone, reading to put in the dict)
POLYPHONE_SHAPES = (
    (r"(?:[0-9]+\s*|[零一二两三四五六七八九十百千几多单每首末逐整空]|第\S{1,3})行", "行", "háng"),
    (r"(?:命令|代码|文本|表格)行|行(?:数|号|首|尾|宽|高|业)", "行", "háng"),
    (r"重(?:做|写|跑|装|灌|试|来|算|排|载|拍|录|画|训|新生成|新合成)", "重", "chóng"),
    (r"长(?:会话|上下文|文本|视频|音频|任务|序列|窗口|对话|篇|链路|推理|输出|期记忆)", "长", "cháng"),
)

# Latin token shapes the voice cannot read without an alias (references/pronunciation.md).
def _is_model_id(token):
    """Hyphenated id worth an alias: 3+ parts, or a part mixing letters and
    digits (Qwen4-35B-A3B, deepseek-v4-flash). Plain word/number joins such as
    4-bit, N-gram, Flash-Next read fine and are not reported."""
    parts = [p for p in token.split("-") if p]
    if len(parts) < 2:
        return False
    mixed = any(re.search(r"[A-Za-z]", p) and re.search(r"[0-9]", p) for p in parts)
    return len(parts) >= 3 or mixed


_ALIAS_SHAPES = (
    (lambda t: "_" in t, "code identifier"),
    (_is_model_id, "hyphenated model id"),
    (lambda t: re.search(r"[a-z][A-Z]{2,}", t) is not None, "camelCase acronym"),
)
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]*[A-Za-z0-9]|[A-Za-z]")


def polyphone_findings(text, phoneme_dict):
    """[(snippet, char, reading)] for minority-reading shapes no dict entry covers."""
    covered = set()
    for word in phoneme_dict:
        start = text.find(word)
        while start != -1:
            covered.update(range(start, start + len(word)))
            start = text.find(word, start + 1)
    findings = []
    for pattern, char, reading in POLYPHONE_SHAPES:
        for m in re.finditer(pattern, text):
            pos = m.start() + m.group(0).rfind(char)
            if pos not in covered:
                snippet = text[max(0, m.start() - 2):m.end() + 2].replace("\n", " ")
                findings.append((snippet, char, reading))
                covered.add(pos)
    return findings


def alias_findings(text, alias_dict):
    """[(token, reason)] for Latin tokens that need an aliases.json entry."""
    findings = []
    seen = set()
    for m in _LATIN_TOKEN_RE.finditer(text):
        token = m.group(0).rstrip(".")
        if token in seen or not re.search(r"[A-Za-z]", token):
            continue
        seen.add(token)
        if any(token.startswith(a) and len(a) >= len(token) for a in alias_dict):
            continue
        if any(token in reported for reported, _ in findings):
            continue
        for is_shape, reason in _ALIAS_SHAPES:
            if is_shape(token):
                findings.append((token, reason))
                break
    return findings


def preflight(sections, phoneme_dict, alias_dict, unresolved_homophones=None):
    """Print polyphone, alias and edge-homophone gaps per section; return count."""
    total = 0
    unresolved = unresolved_homophones or set()
    for sec in sections:
        poly = polyphone_findings(sec["text"], phoneme_dict)
        alias = alias_findings(sec["text"], alias_dict)
        for snippet, char, reading in poly:
            print(f"  ⚠ [{sec['name']}] 多音字 {char}（应读 {reading}）未被词典覆盖：…{snippet}…"
                  f" → phonemes.json 加整词条目")
        for token, reason in alias:
            print(f"  ⚠ [{sec['name']}] {token}（{reason}）没有读法 → aliases.json 加条目")
        hom_gaps = [
            w for w in sorted(unresolved)
            if w in sec["text"] and not any(w.startswith(a) for a in alias_dict)
        ]
        for w in hom_gaps:
            print(f"  ⚠ [{sec['name']}] 词条 {w} 无法自动推导同音字（edge 后端不支持 <phoneme>）"
                  f" → phonemes.json 改为 \"拼音 => 同音词\"")
        total += len(poly) + len(alias) + len(hom_gaps)
    return total


# ---------------------------------------------------------------------------
# Prosody validation & edge style emulation (no <mstts:express-as> on Edge)
# ---------------------------------------------------------------------------

STYLE_PROSODY = {
    # style: (rate_pct_delta, pitch_hz_delta, volume_pct_delta)
    "gentle": (-3, -2, -2),
    "cheerful": (3, 3, 0),
}


def _parse_signed(value, unit, name):
    m = re.fullmatch(rf"([+-])(\d+){re.escape(unit)}", str(value))
    if not m:
        raise ValueError(f"Invalid {name} '{value}' (expected e.g. '+5{unit}' or '-3{unit}')")
    n = int(m.group(2)) * (1 if m.group(1) == "+" else -1)
    return n


def _fmt_pct(n):
    return f"{n:+d}%"


def _fmt_hz(n):
    return f"{n:+d}Hz"


def resolve_prosody(backend, style, rate, pitch="+0Hz", volume="+0%"):
    """Validate prosody params and fold `style` into them on the edge backend.

    Returns (rate, pitch, volume, note). On azure, `style` stays an SSML
    <mstts:express-as> attribute and the prosody params pass through unchanged.
    """
    rate_n = _parse_signed(rate, "%", "rate")
    pitch_n = _parse_signed(pitch, "Hz", "pitch")
    vol_n = _parse_signed(volume, "%", "volume")
    note = ""
    if backend == "edge" and style:
        if style not in STYLE_PROSODY:
            raise ValueError(
                f"Unsupported style '{style}' for edge backend; "
                f"choose from {', '.join(sorted(STYLE_PROSODY))} (or leave --style empty)"
            )
        dr, dp, dv = STYLE_PROSODY[style]
        note = (f"style={style} ({dr:+d}% rate, {dp:+d}Hz pitch, {dv:+d}% volume "
                f"applied via prosody)")
        rate_n += dr
        pitch_n += dp
        vol_n += dv
    return _fmt_pct(rate_n), _fmt_hz(pitch_n), _fmt_pct(vol_n), note


def diff_timing(old, new, threshold=0.3):
    """Lines describing per-section duration changes between two timing dicts.

    A section that moved more than `threshold` seconds is marked: its visual
    entrances need re-aligning from the new cues.json.
    """
    before = {s["name"]: s["duration"] for s in old.get("sections", [])}
    lines = []
    for sec in new["sections"]:
        if sec["name"] not in before:
            lines.append(f"  + {sec['name']}: new section ({sec['duration']:.2f}s)")
            continue
        delta = sec["duration"] - before[sec["name"]]
        mark = "⚠" if abs(delta) > threshold else " "
        lines.append(f"  {mark} {sec['name']}: {before[sec['name']]:.2f}s → {sec['duration']:.2f}s ({delta:+.2f}s)")
    for name in before:
        if name not in {s["name"] for s in new["sections"]}:
            lines.append(f"  - {name}: removed")
    return lines


# ---------------------------------------------------------------------------
# Script parsing
# ---------------------------------------------------------------------------

def parse_sections(text):
    """Parse [SECTION:name|label] markers.

    Comment lines (starting with '#') are removed first, so markers inside
    comments never create sections; an empty section (no narration left) is
    an error. Raises ValueError on no markers / duplicate names / empty
    section. Returns a list of {name, label, text}. `label` is the explicit
    marker suffix or the section's first sentence (first punctuation run).
    """
    lines = [ln for ln in text.splitlines() if not ln.strip().startswith("#")]
    clean = "\n".join(lines)
    pattern = r"\[SECTION:(\w[\w-]*)(?:\|([^\]\n]+))?\]"
    matches = list(re.finditer(pattern, clean))
    if not matches:
        raise ValueError("No [SECTION] markers found in script")
    sections = []
    names = []
    for i, m in enumerate(matches):
        name = m.group(1)
        if name in names:
            raise ValueError(f"Duplicate section name: {name}")
        names.append(name)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(clean)
        section_text = clean[start:end].strip()
        if not section_text:
            raise ValueError(f"Section '{name}' has no narration")
        explicit = (m.group(2) or "").strip()
        if explicit:
            label = explicit
        else:
            first_line = section_text.splitlines()[0]
            label = re.split(r"[，。！？、：；]", first_line)[0][:10] or name
        sections.append({
            "name": name,
            "label": label,
            "text": section_text,
        })
    return sections


# ---------------------------------------------------------------------------
# SSML building
# ---------------------------------------------------------------------------

def build_ssml(text, voice, style=None, rate=None, phonemes=None):
    """Wrap text in SSML for Azure. Text is escaped first, then phoneme tags
    are inserted (so raw tags survive and nothing gets double-escaped).
    """
    escaped = (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
    body = apply_phonemes(escaped, phonemes or {})
    if style and rate:
        wrapped = f'<mstts:express-as style="{style}"><prosody rate="{rate}">{body}</prosody></mstts:express-as>'
    elif style:
        wrapped = f'<mstts:express-as style="{style}">{body}</mstts:express-as>'
    elif rate:
        wrapped = f'<prosody rate="{rate}">{body}</prosody>'
    else:
        wrapped = body
    return (
        '<speak version="1.0" xml:lang="zh-CN" '
        'xmlns="http://www.w3.org/2001/10/synthesis" '
        'xmlns:mstts="https://www.w3.org/2001/mstts">'
        f'<voice name="{voice}">{wrapped}</voice>'
        "</speak>"
    )


# ---------------------------------------------------------------------------
# Word boundaries: punctuation re-insertion + subtitle cues + SRT
# ---------------------------------------------------------------------------



def merge_boundaries(text, raw, base_offset=0.0):
    """Reinsert punctuation between TTS word-boundary tokens.

    `raw` is the backend's token list in 100ns ticks ({offset, duration,
    text}); tokens already carrying punctuation pass through as-is. Missing
    punctuation chars sit at the previous token's end with a tiny duration.
    Returns a new list in seconds with base_offset applied.
    """
    result = []
    cursor = 0
    prev_end = 0.0
    for token in raw:
        off = base_offset + token["offset"] / 10000000.0
        dur = token["duration"] / 10000000.0
        word = token.get("text", "")
        # Any non-token characters between the previous token and this one
        # are punctuation we synthesized (edge-tts/azure drop them).
        if word:
            while cursor < len(text) and text[cursor] != word[0]:
                result.append({"text": text[cursor], "offset": prev_end, "duration": 0.01})
                cursor += 1
        result.append({"text": word, "offset": off, "duration": dur})
        cursor += len(word)
        prev_end = off + dur
    while cursor < len(text):
        result.append({"text": text[cursor], "offset": prev_end, "duration": 0.01})
        cursor += 1
    return result


# Subtitle packing contract (mirrors the channel repo's generate_tts.py; see
# references/subtitles.md). 、 is deliberately NOT a break point, so parallel
# lists stay on one screen.
STRONG_PUNCTS = set("。！？.!?")
WEAK_PUNCTS = set("，；：,;:")
BREAK_PUNCTS = STRONG_PUNCTS | WEAK_PUNCTS
STRONG_MIN = 18      # break after a sentence end from this many chars up
WEAK_MIN = 20        # break after a clause end from this many chars up
OVERFLOW = 30        # past this, look ahead for the next break point ...
LOOKAHEAD = 14       # ... at most this many chars away, else hard-break here

# MiniMax sound tags ([PAUSE:x] / (chuckle) etc) may survive in scripts written
# for a MiniMax voice; neither local backend turns them into audio — strip them
# before synthesis so they never reach the TTS text or the subtitles.
_SOUND_TAG_RE = re.compile(r"\((?:laughs|chuckle|sighs|breath|inhale|exhale|coughs)\)")
_PAUSE_RE = re.compile(r"\[PAUSE:[\d.]+\]")


def strip_markers(text):
    """Remove [PAUSE:x] and (sound) markers before synthesis."""
    return _SOUND_TAG_RE.sub("", _PAUSE_RE.sub("", text))


def _is_mid_token(text, nxt):
    """True when breaking between `text` and the next boundary `nxt` would split
    one ASCII token: an identifier, flag, version or command such as
    `glm-5.3-flash`, `flash:cloud`, `models.dev`, `pi-lens`."""
    if not text:
        return False
    last = text[-1]
    ends_ascii = last.isascii() and last.isalnum()
    ends_glue = last in ":-"
    ends_dot = len(text) > 1 and last == "." and text[-2].isascii() and text[-2].isalnum()
    trimmed = nxt.lstrip(":-.")
    nxt_ascii = bool(trimmed) and trimmed[0].isascii() and trimmed[0].isalnum()
    nxt_glue = bool(nxt) and all(c in ":-. " for c in nxt)
    return (ends_ascii or ends_glue or (ends_dot and nxt_ascii)) and (nxt_ascii or nxt_glue)


def build_cues(boundaries):
    """Pack word boundaries into [(start, end, text)] subtitle cues.

    Breaks only at punctuation: after a sentence end (。！？.!?) once the cue
    reaches STRONG_MIN chars, after a clause end (，；：,;:) at WEAK_MIN; 、
    never breaks. A cue past OVERFLOW chars defers its break to the next
    punctuation within LOOKAHEAD chars, and hard-breaks only when none is in
    reach. No break ever splits an ASCII token (see _is_mid_token). Edge
    punctuation is stripped from each cue.
    """
    cues = []
    buf = []

    def flush():
        if not buf:
            return
        text = "".join(e[0] for e in buf)
        clean = re.sub(r"^[，。！？、：；,.!?:;“”‘’…—\s]+|[，。！？、：；,.!?:;“”‘’…—\s]+$", "", text)
        if clean:
            start = buf[0][1]
            last = buf[-1]
            cues.append((start, last[1] + last[2], clean))
        buf.clear()

    force_break_at = None
    for i, wb in enumerate(boundaries):
        buf.append((wb["text"], wb["offset"], wb["duration"]))
        text = "".join(e[0] for e in buf)
        nxt = boundaries[i + 1]["text"] if i + 1 < len(boundaries) else ""
        mid_token = _is_mid_token(text, nxt)
        is_last = i == len(boundaries) - 1

        if force_break_at is not None and i >= force_break_at:
            should_break = not mid_token
            if should_break:
                force_break_at = None
        else:
            tok = wb["text"]
            should_break = (
                is_last
                or (tok in STRONG_PUNCTS and len(text) >= STRONG_MIN and not mid_token)
                or (tok in WEAK_PUNCTS and len(text) >= WEAK_MIN and not mid_token)
            )
            if not should_break and len(text) >= OVERFLOW and not mid_token:
                ahead = 0
                for j in range(i + 1, len(boundaries)):
                    t = boundaries[j]["text"]
                    ahead += len(t)
                    if t in BREAK_PUNCTS:
                        if ahead <= LOOKAHEAD:
                            force_break_at = j
                        break
                    if ahead > LOOKAHEAD:
                        break
                should_break = force_break_at is None

        if should_break or is_last:
            flush()
    flush()
    return cues


def format_srt_time(seconds):
    """HH:MM:SS,mmm with rounded milliseconds (1.9999s -> 00:00:02,000)."""
    total_ms = round(seconds * 1000)
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def render_srt(cues):
    """cues -> SRT string: 1-indexed, HH:MM:SS,mmm timestamps."""
    return "\n".join(
        f"{i + 1}\n{format_srt_time(start)} --> {format_srt_time(end)}\n{text}\n"
        for i, (start, end, text) in enumerate(cues)
    ) + "\n"


def build_timing(sections, durations, total_duration):
    """Sections + per-section durations -> timing.json dict.

    With per-section synthesis the section boundaries are exact by
    construction: start = cumulative duration, end = next start.
    """
    fps = 30
    parts = []
    t = 0.0
    for sec, dur in zip(sections, durations, strict=True):
        start = round(t, 4)
        t += dur
        parts.append({
            "name": sec["name"],
            "label": sec["label"],
            "text": sec["text"],
            "start_time": start,
            "end_time": round(t, 4),
            "duration": round(dur, 4),
            "start_frame": int(start * fps),
            "duration_frames": int(dur * fps),
        })
    return {
        "total_duration": total_duration,
        "fps": fps,
        # ceil, not int: truncation drops the last partial frame of audio
        "total_frames": math.ceil(round(total_duration * fps, 6)),
        "sections": parts,
    }


# ---------------------------------------------------------------------------
# CLI: per-section synthesis (edge-tts default / Azure optional), concat, SRT
# ---------------------------------------------------------------------------

def _synth_edge_once(spoken, voice, rate, pitch, volume, part_file, proxy=None):
    """Synthesize one section via edge-tts (free, no API key).

    Returns (wav_duration, raw_100ns_boundaries). edge-tts streams 24 kHz CBR
    MP3 + WordBoundary metadata (already in 100 ns ticks); the MP3 is decoded
    to 24 kHz 16-bit mono PCM WAV so ffprobe and `concat -c copy` work exactly
    as on the Azure path. Raises RuntimeError on any failure, including a
    truncated stream, so the caller retries the whole section cleanly.
    """
    import edge_tts

    mp3_file = part_file + ".mp3"
    boundaries = []
    try:
        if os.path.exists(mp3_file):
            os.remove(mp3_file)
        comm = edge_tts.Communicate(
            spoken, voice, rate=rate, pitch=pitch, volume=volume,
            boundary="WordBoundary", proxy=proxy, max_retries=2, retry_delay=1.0,
        )
        with open(mp3_file, "wb") as f:
            for chunk in comm.stream_sync():
                if chunk["type"] == "audio":
                    f.write(chunk["data"])
                elif chunk["type"] == "WordBoundary":
                    boundaries.append({
                        "offset": chunk["offset"],
                        "duration": chunk["duration"],
                        "text": chunk["text"],
                    })
        if not os.path.exists(mp3_file) or os.path.getsize(mp3_file) == 0:
            raise RuntimeError("edge-tts returned no audio")
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", mp3_file, "-ar", "24000", "-ac", "1",
             "-c:a", "pcm_s16le", part_file],
            capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg MP3->WAV failed: {proc.stderr.strip()[-300:]}")
        duration = probe_duration(part_file)
        if not boundaries:
            raise RuntimeError("edge-tts returned no word boundaries")
        last_end = (boundaries[-1]["offset"] + boundaries[-1]["duration"]) / 1e7
        if duration - last_end > 2.0:
            raise RuntimeError(
                f"edge-tts audio looks truncated: last word ends at {last_end:.2f}s "
                f"but WAV is {duration:.2f}s")
        return duration, boundaries
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"edge-tts synthesis failed: {exc}") from exc
    finally:
        if os.path.exists(mp3_file):
            os.remove(mp3_file)


def _synth_azure_once(ssml, voice, part_file):
    """Synthesize one section; returns (wav_duration, raw_100ns_boundaries)."""
    import azure.cognitiveservices.speech as speechsdk

    key = os.environ.get("AZURE_SPEECH_KEY")
    region = os.environ.get("AZURE_SPEECH_REGION")
    if not key or not region:
        sys.exit("Set AZURE_SPEECH_KEY and AZURE_SPEECH_REGION first")
    config = speechsdk.SpeechConfig(subscription=key, region=region)
    config.SpeechSynthesisVoiceName = voice
    config.set_speech_synthesis_output_format(
        speechsdk.SpeechSynthesisOutputFormat.Riff24Khz16BitMonoPcm)
    audio = speechsdk.audio.AudioOutputConfig(filename=part_file)
    synth = speechsdk.SpeechSynthesizer(speech_config=config, audio_config=audio)
    boundaries = []

    def cb(evt):
        boundaries.append({
            "offset": evt.audio_offset,
            "duration": evt.duration.total_seconds() * 10000000.0,
            "text": evt.text,
        })

    synth.synthesis_word_boundary.connect(cb)
    result = synth.speak_ssml_async(ssml).get()
    if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
        detail = result.cancellation_details
        err = detail.error_details if detail else ""
        raise RuntimeError(f"Azure synthesis failed: {result.reason} {err}")
    return probe_duration(part_file), boundaries


def probe_duration(path):
    """Duration of an audio file in seconds, read from the file with ffprobe.

    Raises instead of returning 0.0: a silent zero would shift every later
    section's timing and cut the render short.
    """
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", path],
        capture_output=True, text=True)
    out = probe.stdout.strip()
    try:
        duration = float(out)
    except ValueError:
        duration = 0.0
    if probe.returncode != 0 or duration <= 0:
        detail = probe.stderr.strip() or out or "no duration"
        raise RuntimeError(f"ffprobe could not read a duration from {path}: {detail}")
    return duration


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="podcast.txt path")
    ap.add_argument("output_dir", help="where to write wav/srt/timing.json/cues.json")
    ap.add_argument("--backend", choices=("edge", "azure"),
                    default=os.environ.get("TTS_BACKEND", "edge"),
                    help="edge (default, free, no key) or azure (needs AZURE_SPEECH_KEY/REGION)")
    ap.add_argument("--voice", default=os.environ.get("TTS_VOICE", "zh-CN-XiaoxiaoNeural"))
    ap.add_argument("--style", default=os.environ.get("TTS_STYLE", ""),
                    help="azure: SSML express-as style; edge: prosody-emulated (gentle/cheerful)")
    ap.add_argument("--rate", default=os.environ.get("TTS_RATE", "+0%"))
    ap.add_argument("--pitch", default=os.environ.get("TTS_PITCH", "+0Hz"))
    ap.add_argument("--volume", default=os.environ.get("TTS_VOLUME", "+0%"))
    ap.add_argument("--proxy", default=os.environ.get("TTS_PROXY") or None,
                    help="proxy URL for edge-tts (also honors HTTPS_PROXY)")
    ap.add_argument("--phonemes", help="explicit phoneme dict (replaces project-level)")
    ap.add_argument("--aliases", help="explicit alias dict (replaces project-level)")
    ap.add_argument("--check", action="store_true", help="lint only — no synthesis")
    args = ap.parse_args(argv)

    try:
        rate, pitch, volume, style_note = resolve_prosody(
            args.backend, args.style, args.rate, args.pitch, args.volume)
    except ValueError as exc:
        sys.exit(f"Error: {exc}")

    with open(args.input, encoding="utf-8") as f:
        script = f.read()
    try:
        sections = parse_sections(script)
        phoneme_dict = load_phoneme_dict(args.input, args.phonemes)
        alias_dict = load_aliases(args.input, args.aliases)
        if args.backend == "edge":
            homophones, unresolved = build_homophone_map(phoneme_dict)
        else:
            homophones, unresolved = {}, set()
    except ValueError as exc:
        sys.exit(f"Error: {exc}")
    merged_aliases = {**PRONUNCIATION_ALIASES, **alias_dict}

    prosody = f"rate={rate} pitch={pitch} volume={volume}"
    if style_note:
        prosody += f" [{style_note}]"
    elif args.style:
        prosody += f" style={args.style}"
    print(f"Backend: {args.backend} | voice={args.voice} | {prosody}")
    print(f"Sections: {len(sections)} ({', '.join(s['name'] for s in sections)})")
    found = preflight(sections, phoneme_dict, merged_aliases, unresolved)
    print(f"Pre-flight: {found} pronunciation gap(s)" if found else "Pre-flight: clean")
    if args.check:
        print("Lint mode: no synthesis.")
        return 1 if found else 0
    if found:
        print("⚠ Pre-flight found gaps; synthesizing anyway (run --check to lint only).")

    os.makedirs(args.output_dir, exist_ok=True)
    part_files = []
    all_boundaries = []
    accumulated = 0.0
    durations = []
    max_attempts = 3 if args.backend == "edge" else 2

    for i, sec in enumerate(sections):
        sat_text = strip_markers(sec["text"])
        spoken, pairs = pronounce(sat_text, merged_aliases, homophones)
        if args.backend == "azure":
            payload = build_ssml(spoken, args.voice, style=args.style or None,
                                 rate=rate, phonemes=phoneme_dict)
        else:
            payload = spoken
        part_file = os.path.join(args.output_dir, f"part_{i}.wav")
        part_files.append(part_file)
        for attempt in range(1, max_attempts + 1):
            try:
                if args.backend == "azure":
                    seg_dur, raw = _synth_azure_once(payload, args.voice, part_file)
                else:
                    seg_dur, raw = _synth_edge_once(
                        payload, args.voice, rate, pitch, volume, part_file,
                        proxy=args.proxy)
                break
            except RuntimeError as exc:
                if attempt == max_attempts:
                    raise
                print(f"  ↻ {sec['name']}: {exc} — retrying ({attempt}/{max_attempts - 1})")
                time.sleep(2 * attempt)
        print(f"  ✓ {sec['name']} ({len(sec['text'])} chars, {seg_dur:.1f}s)")
        # Align against the SPOKEN text: the TTS boundaries follow what was
        # synthesized (十倍, 千问, 命令航), not the display text (10 倍, Qwen,
        # 命令行). Feeding the display text here dumped it as fake punctuation
        # and duplicated every cue that contained a number, alias or homophone.
        merged = map_boundaries_to_display(
            merge_boundaries(spoken, raw, base_offset=accumulated), pairs)
        all_boundaries.extend(merged)
        durations.append(seg_dur)
        accumulated += seg_dur

    total = accumulated
    concat_list = os.path.join(args.output_dir, "concat_list.txt")
    with open(concat_list, "w") as f:
        for pf in part_files:
            f.write(f"file '{os.path.basename(pf)}'\n")
    wav = os.path.join(args.output_dir, "podcast_audio.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i",
         os.path.basename(concat_list), "-c", "copy", os.path.basename(wav)],
        capture_output=True, text=True, cwd=args.output_dir, check=True)

    # Cues: per section so a cue never spans sections. Offsets are absolute.
    starts = []
    t = 0.0
    for d in durations:
        starts.append(t)
        t += d
    cue_secs = []
    for sec_idx, sec_start in enumerate(starts):
        sec_end = sec_start + durations[sec_idx]
        sec_boundaries = [wb for wb in all_boundaries if sec_start <= wb["offset"] < sec_end]
        for c in build_cues(sec_boundaries):
            cue_secs.append((c, sec_idx))

    srt = render_srt([c for c, _ in cue_secs])
    with open(os.path.join(args.output_dir, "podcast_audio.srt"), "w", encoding="utf-8") as f:
        f.write(srt)

    timing = build_timing(sections, durations, total)
    timing_path = os.path.join(args.output_dir, "timing.json")
    if os.path.exists(timing_path):
        with open(timing_path, encoding="utf-8") as f:
            previous = json.load(f)
        print("Section durations vs previous timing.json:")
        print("\n".join(diff_timing(previous, timing)))
    with open(timing_path, "w", encoding="utf-8") as f:
        json.dump(timing, f, ensure_ascii=False, indent=2)

    cue_data = []
    for (start, end, text), sec_idx in cue_secs:
        cue_data.append({
            "text": text,
            "start": round(start, 3),
            "end": round(end, 3),
            "frame": round(start * 30),
            "section_frame": round((start - starts[sec_idx]) * 30),
            "section": sections[sec_idx]["name"],
        })
    with open(os.path.join(args.output_dir, "cues.json"), "w", encoding="utf-8") as f:
        json.dump({"fps": 30, "cues": cue_data}, f, ensure_ascii=False, indent=2)

    print(f"\n✓ 总时长: {total:.1f}s ({timing['total_frames']} 帧 @ 30fps)")
    print(f"✓ 字幕: {os.path.join(args.output_dir, 'podcast_audio.srt')} ({len(cue_secs)} 条)")
    print(f"✓ 时间轴: {os.path.join(args.output_dir, 'timing.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
