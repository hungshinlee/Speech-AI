#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
以 docs/course-outline.md 為 single source of truth，產生 Quarto 網站頁面。

產出：
  weeks/w01.qmd … w14.qmd   每週一頁
  guides/wNN.qmd            有中文導讀的那幾週各一頁（從那一週的頁面、投影片連結的下面連過去）
  supplements/*.qmd         補充教材各一頁（來源是 supplements/*.md）
  supplements.qmd           補充教材索引頁
  special-topics.qmd        專題（Special Topics）索引頁（來源是 supplements/Special_S*.md 與 slides/s*.qmd）
  _includes/*.md            首頁／課程資訊／資源頁引用的片段
（_includes/guides/wNN.md 是中文導讀，由 private repo 的 bin/publish_guides.py 寫入，這支腳本只讀不寫）

用法：python3 scripts/build_weeks.py
改完 docs/course-outline.md 後務必重跑，否則網站與大綱會漂移。
"""

import glob
import io
import os
import re
import sys

from visibility import (public_only, assert_no_leak, has_english,
                        PUBLIC_SECTIONS, SECTION_EN)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 大綱正本在 private repo（Course-Hub），不在這個公開 repo 裡。
# export COURSE_OUTLINE=~/Course-Hub/speech_ai/course-outline.md
SRC = os.path.expanduser(os.environ.get("COURSE_OUTLINE", ""))
WEEKS_DIR = os.path.join(ROOT, "weeks")
INC_DIR = os.path.join(ROOT, "_includes")

# 每週的中文導讀（2026-12-24 起）：內容由 private repo 的 bin/publish_guides.py 照 sites.json 的
# `public_guides` 名單過濾後寫到這裡——檔案在就是已公開。有檔的那一週產生 guides/wNN.qmd 一頁，
# 並在那一週的頁面、「Slides for this week」的下面放一個連結。
GUIDE_DIR = os.path.join(INC_DIR, "guides")
GUIDE_BANNER = ("<!-- 此檔由 scripts/build_weeks.py 自動產生，請勿直接編輯；內容在 _includes/guides/，"
                "那是 private repo 的 guides/ 過濾後的產物。 -->")
GUIDE_TITLE_RE = re.compile(r"^<!--\s*title:\s*(.+?)\s*-->$")

BANNER = ("<!-- 此檔由 scripts/build_weeks.py 從課程大綱過濾產生，請勿直接編輯。"
          "大綱正本在 private repo（$COURSE_OUTLINE），改完請重跑腳本。 -->")

# 補充教材（期中／期末／寫作教戰守策）：來源是手寫的 supplements/*.md
SUP_DIR = os.path.join(ROOT, "supplements")
SUP_BANNER = ("<!-- 此檔由 scripts/build_weeks.py 自動產生，"
              "請勿直接編輯；請改 supplements/*.md 後重跑腳本。 -->")
# 每份補充教材在 H1 下方用三行 HTML 註解宣告 metadata
META_RE = re.compile(r"^<!--\s*(en|order|summary):\s*(.+?)\s*-->$")
# 專題（Special Topics）的說明頁：Special_S1_Zipformer.md 這種檔名。頁面照樣產生在 supplements/，
# 但不列在 Supplements 索引，改列在自己的 special-topics.qmd（navbar 的 Special Topics，2026-12-03 起）
SPECIAL_RE = re.compile(r"^Special_S(\d+)_")
SPECIAL_EN_PREFIX = re.compile(r"^Special Topic S\d+:\s*")
SPECIAL_ZH_PREFIX = re.compile(r"^專題\s*S\d+[：:]\s*")
SPECIAL_BANNER = ("<!-- 此檔由 scripts/build_weeks.py 自動產生，請勿直接編輯；"
                  "來源是 supplements/Special_S*.md 與 slides/s*.qmd。 -->")

# 網站一律英文：骨架（首頁、導覽列、每週索引）與每週頁的內文都是英文，
# 只有 YAML 的 subtitle 留中文週次標題當對照。每週內文的英文版寫在大綱的
# <!-- en --> 區塊裡（見 visibility.py）；沒寫的週次會退回中文。
PART_OF = {}
for w in range(1, 7):
    PART_OF[w] = "Part I — Foundations"
for w in range(7, 11):
    PART_OF[w] = "Part II — Modules"
for w in range(11, 15):
    PART_OF[w] = "Part III — Dialogue Systems"

# 首頁課程地圖：改為由週次資料產生 HTML/CSS grid（樣式在 styles.scss 的 .coursemap）。
# 好處是每個週次方塊可點、文字可被站內搜尋找到、窄螢幕會自動疊成一欄——這三件事 ASCII 與 SVG 都做不到。
# 中文的 ASCII 版仍留在 docs/course-outline.md（離線文件），英文 ASCII 版 docs/course-map-en.md
# 保留備查但不再上站。
MAP_EN = os.path.join(ROOT, "docs", "course-map-en.md")

# 地圖上的短標籤。週次的完整英文標題太長（"Sequence Models and Streaming
# Architectures: Transformer, Conformer, RNN-T"），地圖需要另一組壓縮過的字。
# **改動週次主題時這裡要一起改**，少一週腳本會 sys.exit。
SHORT = {
    1:  "Systems view &amp; latency",  2:  "Signals &amp; front-end",
    3:  "Alignment: HMM \u2192 CTC",    4:  "Sequence models &amp; streaming",
    5:  "SSL representations",         6:  "Codecs &amp; discretization",
    7:  "ASR",                         8:  "TTS I: generative",
    9:  "TTS II: control &amp; eval",  10: "VAD / AEC / sep / spk",
    11: "Audio-native LM",             12: "Turn-taking",
    13: "Full-duplex arch. &amp; data", 14: "Evaluation &amp; deployment",
}
HINGE = (6,)   # 全課樞紐（frame rate、token 預算、語意／聲學分離），地圖上要 highlight

# 首頁與資源頁上「可點進去」的週次。未列入的週次仍會產生 weeks/wNN.qmd
# （內容照樣過濾、照樣跟著大綱更新），但首頁的 Weekly Schedule、Course Map
# 與 Reading table 都只顯示文字，不給連結；_quarto.yml 也把它們排除在
# render 清單與 sidebar 之外，所以站上不會有那些頁面，連結才不會是死的。
# **要開放某一週就把週次加進來，並同步解開 _quarto.yml 裡對應的兩處註解。**
PUBLISHED_WEEKS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}

# syllabus.qmd 與 resources.qmd 引用的英文片段（手寫，依 `<!-- file: X -->` 切段）
SITE_EN = os.path.join(ROOT, "docs", "site-en.md")
FILE_RE = re.compile(r"^<!-- file: (\S+) -->$")

# 每週英文標題寫在 docs/course-outline.md 的標題下一行：<!-- en: ... -->
EN_RE = re.compile(r"^<!--\s*en:\s*(.+?)\s*-->$")


def read_source():
    if not os.path.exists(SRC):
        sys.exit("找不到大綱。請設定 COURSE_OUTLINE，例如：\n"
                 "  export COURSE_OUTLINE=~/Course-Hub/speech_ai/course-outline.md"
                 + ("\n（目前為 %s）" % SRC if SRC else ""))
    with io.open(SRC, encoding="utf-8") as f:
        return f.read().replace("\r\n", "\n").split("\n")


def demote(lines, levels=1):
    """把標題降級：### -> ##（供每週頁面使用，頁標題由 YAML 提供）。"""
    out = []
    for ln in lines:
        m = re.match(r"^(#{2,6}) (.*)$", ln)
        if m:
            n = len(m.group(1)) - levels
            if n >= 1:
                out.append("#" * n + " " + m.group(2))
                continue
        out.append(ln)
    return out


def strip_hr(lines):
    return [ln for ln in lines if ln.strip() != "---"]


def strip_en(lines):
    """英文標題註解只給建置腳本讀，不進入網頁內容。"""
    return [ln for ln in lines if not EN_RE.match(ln.strip())]


def trim(lines):
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


# ── Demos 表的版面 ────────────────────────────────────────
# 大綱裡的 Demos 表寫成 |---|---|---|---|---|，Pandoc 對超過 --columns 的 pipe
# table 會用分隔列的破折號數決定相對欄寬，等長就是五欄各 20%——標題欄被擠成
# 兩三個字一行、說明欄也只有 20%。欄位是固定的（空 / Slides / What it shows /
# Needs / Runs on），所以比例由這裡統一給，不在大綱裡每週各寫一次。
# 標題欄同時改成兩行：連結的 **Demo N** 在上、副標 .demo-sub 小字在下
# （CSS 在 styles.scss），與投影片 footer 的「Demo N」對得上。
# 2026-10-12 起，兩門課相同。
DEMOS_HEADER = re.compile(r"^\| *\| *Slides? *\| *What it shows *\| *Needs *\| *Runs on *\|$")
DEMOS_SEP = "|" + "|".join("-" * n for n in (22, 7, 46, 15, 10)) + "|"
_DEMO_LINK = re.compile(r"^\[Demo (\d+) · (.+?)\]\((\S+)\)$")
_DEMO_PLAIN = re.compile(r"^Demo (\d+) · (.+)$")

def _demo_title(cell):
    # 大綱裡 `|  [Demo` 多打一個空格就比不中、整格原樣上站（2026-10-19 NLP-LLM W5、W6）——先 strip
    cell = cell.strip()
    m = _DEMO_LINK.match(cell)
    if m:
        return "[**Demo %s**](%s)<br>[%s]{.demo-sub}" % (m.group(1), m.group(3), m.group(2))
    m = _DEMO_PLAIN.match(cell)
    if m:
        return "**Demo %s**<br>[%s]{.demo-sub}" % (m.group(1), m.group(2))
    return cell

def format_demos_table(lines, where):
    out, i, n = [], 0, len(lines)
    while i < n:
        line = lines[i]
        if not DEMOS_HEADER.match(line.strip()):
            out.append(line); i += 1; continue
        out.append(line); i += 1
        if i >= n or not re.match(r"^\|[-| :]+\|$", lines[i].strip()):
            sys.exit("%s：Demos 表的表頭下面不是分隔列" % where)
        out.append(DEMOS_SEP); i += 1
        while i < n and lines[i].startswith("|"):
            m = re.match(r"^\| (.+?) \| ", lines[i])
            out.append(("| %s | " % _demo_title(m.group(1))) + lines[i][m.end():]
                       if m else lines[i])
            i += 1
        # 表格結束後，空行緊接著又是一列：大綱多了一個空行，pipe table 被切斷，
        # 後面那列會以純文字上站（2026-10-12 NLP-LLM W5 Demo 4 就是這樣）。
        j = i
        while j < n and not lines[j].strip():
            j += 1
        if j < n and lines[j].startswith("|") and j > i:
            sys.exit("%s：Demos 表被空行切斷（第一列：%s…）——刪掉大綱裡那個空行"
                     % (where, lines[j][:60]))
    return out


def yaml_escape(s):
    return s.replace('"', '\\"')


def slice_section(lines, start_idx):
    """從 start_idx（標題行）之後取到下一個同級或更高級標題為止。"""
    level = len(re.match(r"^(#+)", lines[start_idx]).group(1))
    body = []
    for ln in lines[start_idx + 1:]:
        m = re.match(r"^(#+) ", ln)
        if m and len(m.group(1)) <= level:
            break
        body.append(ln)
    return body


def sup_slug(path):
    """Speech_AI_Midterm_PoC_Guide.md → midterm-poc（網址用，去掉共同前後綴）。"""
    name = os.path.splitext(os.path.basename(path))[0]
    for pre in ("Speech_AI_",):
        if name.startswith(pre):
            name = name[len(pre):]
    for suf in ("_Guide",):
        if name.endswith(suf):
            name = name[:-len(suf)]
    return name.replace("_", "-").lower()


def build_supplements():
    """supplements/*.md → 各一頁 supplements/<slug>.qmd + 索引 supplements.qmd。"""
    written = []
    items = []
    specials = []
    for src in sorted(glob.glob(os.path.join(SUP_DIR, "*.md"))):
        with io.open(src, encoding="utf-8") as f:
            lines = f.read().replace("\r\n", "\n").split("\n")
        if not lines or not lines[0].startswith("# "):
            sys.exit("%s 第一行必須是 H1 標題" % src)
        zh = lines[0][2:].strip()
        meta, body = {}, []
        for ln in lines[1:]:
            m = META_RE.match(ln.strip())
            if m:
                meta[m.group(1)] = m.group(2)
            else:
                body.append(ln)
        for key in ("en", "order", "summary"):
            if key not in meta:
                sys.exit("%s 缺 <!-- %s: ... -->" % (src, key))
        slug = sup_slug(src)
        out = "\n".join([
            "---",
            'title: "%s"' % yaml_escape(meta["en"]),
            'subtitle: "%s"' % yaml_escape(zh),
            "toc-depth: 2",
            "---",
            "",
            SUP_BANNER,
            "",
        ] + trim(body)) + "\n"
        written.append(write(os.path.join(SUP_DIR, slug + ".qmd"), out))
        sp = SPECIAL_RE.match(os.path.basename(src))
        if sp:
            specials.append((int(sp.group(1)), meta["en"], zh, meta["summary"], slug))
        else:
            items.append((int(meta["order"]), meta["en"], zh, meta["summary"], slug))

    written += build_special_topics(specials)
    if not items:
        return written
    items.sort()
    rows = ["| Guide | What it covers |",
            "|:-------------------------------|:--------------------------|"]
    for _, en, zh, summary, slug in items:
        rows.append("| **[%s](supplements/%s.qmd)**<br>[%s]{.wk-zh} | %s |"
                    % (en, slug, zh, summary))
    written.append(write(os.path.join(ROOT, "supplements.qmd"), "\n".join([
        "---",
        'title: "Supplements"',
        'subtitle: "Guides for the midterm report, the final paper, and writing them up"',
        "toc: false",
        "---",
        "",
        SUP_BANNER,
        "",
        "These guides back the two assessed deliverables — the midterm report (40%) "
        "and the final paper (60%) — from picking a topic through to the write-up. "
        "Both are written in the INTERSPEECH long-paper format of the report template "
        "below, and held to the standard of a conference submission rather than of "
        "coursework. The guides are roadmaps; the details are in the guidance boxes of "
        "the template, and where the two differ, the template governs.",
        "",
        "**The guides themselves are in Chinese**, matching how the course is taught; "
        "the report template is in English, like the papers you will write.",
        "",
    ] + rows + [""])))
    return written


def special_page(n):
    """專題 SN 的說明頁 supplements/Special_SN_*.md → (英文標題, 中文標題, slug)，沒有就回 None。

    兩個標題都去掉「Special Topic SN:」「專題 SN：」前綴（第一欄已經寫 SN）。
    Slides 索引的 S 列用它把標題連到說明頁——與週次那幾列把標題連到每週頁同一個形式。
    """
    hits = sorted(glob.glob(os.path.join(SUP_DIR, "Special_S%d_*.md" % n)))
    if not hits:
        return None
    with io.open(hits[0], encoding="utf-8") as f:
        lines = f.read().replace("\r\n", "\n").split("\n")
    zh = lines[0][2:].strip() if lines and lines[0].startswith("# ") else ""
    en = ""
    for ln in lines[1:]:
        m = META_RE.match(ln.strip())
        if m and m.group(1) == "en":
            en = m.group(2)
            break
    if not en:
        return None
    return (SPECIAL_EN_PREFIX.sub("", en), SPECIAL_ZH_PREFIX.sub("", zh), sup_slug(hits[0]))


def build_special_topics(specials):
    """專題（Special Topics）索引頁 special-topics.qmd。

    兩個來源都已經過 private repo 的白名單：說明頁 supplements/Special_SN_*.md
    （sites.json 的 public_supplements）與投影片 slides/sNN.qmd（public_specials）。
    任一存在就列一列；沒有說明頁的只列投影片標題，沒有投影片的 Slides 欄寫「—」。
    頁面網址不變：說明頁仍在 supplements/，這裡只是換了索引的位置。
    """
    rows = {}
    for n, en, zh, summary, slug in specials:
        rows[n] = {"en": SPECIAL_EN_PREFIX.sub("", en),
                   "zh": SPECIAL_ZH_PREFIX.sub("", zh),
                   "summary": summary, "slug": slug, "deck": None}
    sdir = os.path.join(ROOT, "slides")
    for fn in sorted(os.listdir(sdir)) if os.path.isdir(sdir) else []:
        m = re.match(r"^s(\d+)\.qmd$", fn)
        if not m:
            continue
        n = int(m.group(1))
        if n not in rows:
            with io.open(os.path.join(sdir, fn), encoding="utf-8") as fh:
                head = fh.read().split("\n---", 1)[0]
            t = re.search(r'^title:\s*"?(.*?)"?\s*$', head, re.M)
            rows[n] = {"en": t.group(1) if t else fn, "zh": None,
                       "summary": "—", "slug": None, "deck": None}
        rows[n]["deck"] = fn

    # 欄寬由 front matter 的 tbl-colwidths 指定：Quarto 不採用分隔列破折號的比例
    # （2026-12-03 量過：容器 1.7.32 與 Mac 1.11.9 的輸出都沒有 <col> 寬度），
    # 不指定時題目欄被擠成四行、▶ Open 折成兩行。說明那一欄放最後：手機版 styles.scss
    # 給最後一欄 15rem（其餘 7.5rem），長段落放在那裡才讀得下去
    table = ["| | Topic | Slides | What it covers |",
             "|:---|:-------------------------|:-------|:------------------------------|"]
    for n in sorted(rows):
        r = rows[n]
        topic = (("**[%s](supplements/%s.qmd)**" % (r["en"], r["slug"]))
                 if r["slug"] else "**%s**" % r["en"])
        if r["zh"]:
            topic += "<br>[%s]{.wk-zh}" % r["zh"]
        deck = ("[▶ Open](slides/%s){.nowrap}" % r["deck"]) if r["deck"] else "—"
        table.append("| **S%d** | %s | %s | %s |" % (n, topic, deck, r["summary"]))

    out = "\n".join([
        "---",
        'title: "Special Topics"',
        'subtitle: "Lectures outside the fourteen weeks"',
        "toc: false",
        "tbl-colwidths: [6, 34, 12, 48]",
        "---",
        "",
        SPECIAL_BANNER,
        "",
        "Special topics are lectures outside the fourteen weeks: a technique the main "
        "line does not cover, or one system read down to its code. They are not on the "
        "course map and they are not assessed.",
        "",
        "Each comes with **slides** and a **companion page**, both in English; the "
        "lecture itself is in Mandarin, like the weekly ones. The topic title links to "
        "the companion page.",
        "",
    ] + (table if rows else ["*None yet.*"]) + [""])
    assert_no_leak(out, "special-topics.qmd")
    return [write(os.path.join(ROOT, "special-topics.qmd"), out)]


def read_site_en():
    """把 docs/site-en.md 依 `<!-- file: X -->` 切成 {檔名: 內容}。"""
    if not os.path.exists(SITE_EN):
        sys.exit("找不到 %s（syllabus / resources 的英文片段來源）" % SITE_EN)
    with io.open(SITE_EN, encoding="utf-8") as f:
        lines = f.read().replace("\r\n", "\n").split("\n")
    out, cur = {}, None
    for ln in lines:
        m = FILE_RE.match(ln.strip())
        if m:
            cur = m.group(1)
            out[cur] = []
        elif cur is not None:
            out[cur].append(ln)
    return dict((k, "\n".join(trim(v))) for k, v in out.items())


def guide_title(n):
    """那一週中文導讀的標題（_includes/guides/wNN.md 的第一行）；沒有導讀、或那一週還沒開放就回 None。"""
    path = os.path.join(GUIDE_DIR, "w%02d.md" % n)
    if n not in PUBLISHED_WEEKS or not os.path.isfile(path):
        return None
    with io.open(path, encoding="utf-8") as f:
        m = GUIDE_TITLE_RE.match(f.readline().strip())
    if not m:
        sys.exit("%s 第一行要是 <!-- title: … -->（由 private repo 的 bin/publish_guides.py 產生）" % path)
    return m.group(1)


def build_guide(n, title, en_title):
    """中文導讀自己一頁 guides/wNN.qmd：標題、回投影片與那一週的連結，內容用 include 帶進來。

    body-classes 給 styles.scss 框範圍（表格在手機上不橫捲、圖置中）。
    """
    return write(os.path.join(ROOT, "guides", "w%02d.qmd" % n), "\n".join([
        "---",
        'title: "W%d｜中文導讀：%s"' % (n, yaml_escape(title)),
        'subtitle: "%s"' % yaml_escape(en_title),
        "toc-depth: 2",
        "body-classes: guide",
        "---",
        "",
        GUIDE_BANNER,
        "",
        "::: {.callout-note appearance=\"minimal\"}",
        "[**▶ Slides for this week**](../slides/w%02d.qmd) · [**W%d 的網頁**](../weeks/w%02d.qmd)" % (n, n, n),
        ":::",
        "",
        "{{< include ../_includes/guides/w%02d.md >}}" % n,
        "",
    ]))


def write(path, content):
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with io.open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


def main():
    # 白名單裡的區塊都要有英文標題，否則英文頁面會冒出中文小標
    lack = sorted(x for x in PUBLIC_SECTIONS if x not in SECTION_EN)
    if lack:
        sys.exit("visibility.SECTION_EN 缺少 %s 的英文標題" % lack)

    lines = read_source()

    # ── 1. 每週頁面 ───────────────────────────────────────────
    week_heads = []
    for i, ln in enumerate(lines):
        m = re.match(r"^## W(\d+)｜(.+)$", ln)
        if m:
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            me = EN_RE.match(nxt)
            if not me:
                sys.exit("W%s 缺英文標題：請在標題下一行加 <!-- en: ... -->"
                         % m.group(1))
            week_heads.append((i, int(m.group(1)), m.group(2).strip(),
                               me.group(1).strip()))

    if len(week_heads) != 14:
        sys.exit("預期 14 個週次標題，實際找到 %d 個" % len(week_heads))

    written = []
    # 分隔列的破折號長度決定欄寬比例（Topic 欄放雙語標題，需要最多空間）
    index_rows = ["| Week | Topic | Part | Slides |",
                  "|:---|:-----------------------------|:------|:------|"]

    def slides_for(n):
        """該週是否已有投影片、而且該週已開放。兩者都成立才給連結。

        未開放週次的 deck 會先被 publish_slides 放進 slides/（第 2 步做完就有），
        只看檔案在不在的話，週次索引與 Slides 頁會提早出現 ▶ Open——指向還不該上站的
        deck（2026-11-30 改；先前靠「commit 時不要 add slides.qmd／week-index.md」擋）。
        """
        rel = os.path.join("slides", "w%02d.qmd" % n)
        ok = n in PUBLISHED_WEEKS and os.path.exists(os.path.join(ROOT, rel))
        return rel if ok else None

    no_en = []
    for idx, (li, wnum, title, en_title) in enumerate(week_heads):
        raw = slice_section(lines, li)
        if not has_english(raw):
            no_en.append(wnum)
        body = trim(strip_en(strip_hr(demote(public_only(raw)))))
        body = format_demos_table(body, "W%d" % wnum)
        if not body:
            sys.exit("W%d 過濾後沒有任何可公開內容——索引會產生死連結。"
                     "請檢查 visibility.PUBLIC_SECTIONS 或該週的區塊標題。" % wnum)
        prev_link = ("weeks/w%02d.qmd" % week_heads[idx - 1][1]) if idx > 0 else None
        next_link = ("weeks/w%02d.qmd" % week_heads[idx + 1][1]) if idx + 1 < len(week_heads) else None
        guide = guide_title(wnum)
        fm = [
            "---",
            # 側欄的項目直接取自 title，所以英文標題放 title、中文降為 subtitle
            'title: "W%d｜%s"' % (wnum, yaml_escape(en_title)),
            'subtitle: "%s · %s"' % (PART_OF[wnum], yaml_escape(title)),
            "toc-depth: 2",
            "---",
            "",
            BANNER,
            "",
        ]
        if slides_for(wnum):
            fm += ["::: {.callout-note appearance=\"minimal\"}",
                   "[**▶ Slides for this week**](../slides/w%02d.qmd)" % wnum]
            if guide:
                fm += ["", "[**▶ 中文導讀**](../guides/w%02d.qmd)" % wnum]
                written.append(build_guide(wnum, guide, en_title))
            fm += [":::", ""]
        _ = (prev_link, next_link)  # page-navigation 由 Quarto 依 sidebar 順序處理
        out = "\n".join(fm + body) + "\n"
        assert_no_leak(out, "W%d" % wnum)
        written.append(write(os.path.join(WEEKS_DIR, "w%02d.qmd" % wnum), out))
        sl = ("[▶ Open](slides/w%02d.qmd){.nowrap}" % wnum) if slides_for(wnum) else "—"
        topic = (("[%s](weeks/w%02d.qmd)" % (en_title, wnum))
                 if wnum in PUBLISHED_WEEKS else en_title)
        index_rows.append("| **W%d** | %s<br>[%s]{.wk-zh} | %s | %s |"
                          % (wnum, topic, title,
                             PART_OF[wnum].split(" — ")[-1], sl))

    # ── 2. syllabus.qmd 與 resources.qmd 引用的片段 ───────────
    # 網站是英文的，這些片段改由手寫的 docs/site-en.md 提供；
    # 中文原文留在 docs/course-outline.md，是離線閱讀用的文件，不上網站。
    en_parts = read_site_en()
    # disclaimer.md（"How to Read This Site"）已從 syllabus.qmd 移除，不再產生。
    for fname in ("latency.md", "textbooks.md",
                  "reading-table.md", "toolchain.md"):
        if fname not in en_parts:
            sys.exit("docs/site-en.md 缺區段 <!-- file: %s -->" % fname)
        written.append(write(os.path.join(INC_DIR, fname),
                             BANNER + "\n\n" + en_parts[fname] + "\n"))

    # 首頁的課程地圖：HTML/CSS grid，由上面的 week_heads 產生
    missing = [n for _, n, _, _ in week_heads if n not in SHORT]
    if missing:
        sys.exit("SHORT 缺少週次 %s 的短標籤（scripts/build_weeks.py）" % missing)
    parts = [("Part I — Foundations", range(1, 7)),
             ("Part II — Modules", range(7, 11)),
             ("Part III — Dialogue Systems", range(11, 15))]
    # 連結是相對路徑，因此這個片段只能被站根目錄的 index.qmd 引用
    # 標題用 markdown 的 H2，與首頁其他區塊（Three Threads…、Weekly Schedule）一致，
    # 也才會進到頁內 TOC
    h = ['## Course Map', '', '<div class="coursemap">']
    # 全課是從終點倒推的，地圖最上面先把那個終點講明白（原 ASCII 圖的目標方塊）
    h.append('<p class="cm-goal"><strong>Endpoint — a full-duplex spoken dialogue '
             'system:</strong> listen while speaking, survive barge-in, and answer '
             'within roughly 300 ms. The 14 weeks are built backwards from it; W1 sets '
             'out the systems view and the latency budget that the rest has to fit.</p>')
    h.append('<div class="cm-grid">')
    for title, rng in parts:
        h.append('<div class="cm-col">')
        h.append('<div class="cm-part">%s</div>' % title.replace("&", "&amp;"))
        for n in rng:
            cls = "cm-wk cm-hinge" if n in HINGE else "cm-wk"
            inner = ('<span class="cm-n">W%d</span>'
                     '<span class="cm-t">%s</span>' % (n, SHORT[n]))
            if n in PUBLISHED_WEEKS:
                h.append('<a class="%s" href="weeks/w%02d.html">%s</a>'
                         % (cls, n, inner))
            else:
                # 尚未開放：保留在地圖上（看得到全課結構），但不是連結
                h.append('<div class="%s cm-soon">%s</div>' % (cls, inner))
        h.append('</div>')
    h.append('</div>')
    h.append('<p class="cm-note"><strong>W6 is the hinge.</strong> Everything in '
             'Part III rests on what is decided there — the <em>frame rate</em>, the '
             '<em>token budget</em>, and the <em>split between semantic and acoustic '
             'information</em> — so that is the week not to miss.</p>')
    h.append('</div>')
    written.append(write(os.path.join(INC_DIR, "coursemap.md"),
                         BANNER + "\n\n" + "\n".join(h) + "\n"))

    # 速查表裡的相對連結需指回 weeks/
    rt = os.path.join(INC_DIR, "reading-table.md")
    if os.path.exists(rt):
        with io.open(rt, encoding="utf-8") as f:
            t = f.read()

        def _wk_cell(m):
            n = int(m.group(1))
            if n in PUBLISHED_WEEKS:
                return "| [W%d](weeks/w%02d.qmd) |" % (n, n)
            return "| W%d |" % n

        t = re.sub(r"^\| W(\d+) \|", _wk_cell, t, flags=re.M)
        write(rt, t)

    write(os.path.join(INC_DIR, "week-index.md"),
          BANNER + "\n\n" + "\n".join(index_rows) + "\n")

    # ── 投影片索引頁：有幾份就列幾份，不必手動維護導覽 ──────────
    # 分隔列的破折號長度決定欄寬比例（Slides 欄要放得下 "Not yet available"）
    # ▶ Open 帶 {.nowrap}（styles.scss 的 a.nowrap）：Quarto 的 bootstrap 給所有連結 word-break: break-word，
    # 表格自動排版時 Slides 欄被擠到約 84 px，連結折成兩行，換成不斷行空格會從字中間斷（2026-12-03 量到）
    rows = ["| Week | Topic | Slides |",
            "|:---|:--------------------------|:--------|"]
    have = 0
    for _, wnum, title, en_title in week_heads:
        topic = "%s<br>[%s]{.wk-zh}" % (en_title, title)
        if slides_for(wnum):
            have += 1
            rows.append("| **W%d** | [%s](weeks/w%02d.qmd)<br>[%s]{.wk-zh} | "
                        "[▶ Open](slides/w%02d.qmd){.nowrap} |"
                        % (wnum, en_title, wnum, title, wnum))
        else:
            # 不斷行空格：避免窄欄位把 "Not yet available" 折成兩行
            rows.append("| W%d | %s | *Not\u00a0yet\u00a0available* |" % (wnum, topic))
    # 專題（Special Topics）：slides/sNN.qmd 存在才列。這些檔由 private repo 的
    # bin/publish_slides.py 依 sites.json 的 public_specials 名單發佈——檔案在這裡就是已公開。
    sdir = os.path.join(ROOT, "slides")
    for fn in sorted(os.listdir(sdir)) if os.path.isdir(sdir) else []:
        m = re.match(r"^s(\d+)\.qmd$", fn)
        if not m:
            continue
        with open(os.path.join(sdir, fn), encoding="utf-8") as fh:
            head = fh.read().split("\n---", 1)[0]
        page = special_page(int(m.group(1)))
        if page:
            # 有說明頁：英文標題連到它，中文次行取它的 H1（2026-12-03；先前只有 deck 的標題、沒有連結）
            topic = "[%s](supplements/%s.qmd)<br>[%s]{.wk-zh}" % (page[0], page[2], page[1])
        else:
            t = re.search(r'^title:\s*"?(.*?)"?\s*$', head, re.M)
            st = re.search(r'^subtitle:\s*"?(.*?)"?\s*$', head, re.M)
            topic = t.group(1) if t else fn
            if st:
                topic += "<br>[%s]{.wk-zh}" % st.group(1)
        rows.append("| **S%d** | Special topic: %s | [▶ Open](slides/%s){.nowrap} |"
                    % (int(m.group(1)), topic, fn))
    written.append(write(os.path.join(ROOT, "slides.qmd"), "\n".join([
        "---",
        'title: "Slides"',
        'subtitle: "English slides, Mandarin delivery — %d of 14 weeks ready"' % have,
        "toc: false",
        "---",
        "",
        BANNER,
        "",
        "The slides are written in English to accompany the Mandarin lectures. "
        "Each deck is a reveal.js page — open it in a browser, nothing to install.",
        "",
        "::: {.callout-tip}",
        "## Keyboard shortcuts",
        "`B` chalkboard layer for writing on a slide · `ESC` slide overview · "
        "`F` full screen · add `?print-pdf` to the URL to print",
        ":::",
        "",
    ] + rows + [
        "",
        "The decks embed audio, so check that sound is on. Some clips are "
        "channel-separated (left = user, right = model); headphones or stereo "
        "speakers are recommended.",
        "",
    ])))

    written += build_supplements()

    print("產生 %d 個檔案：" % len(written))
    for p in written:
        print("  " + os.path.relpath(p, ROOT))
    if no_en:
        print("\n尚未有英文內文、頁面仍是中文的週次："
              + "、".join("W%d" % n for n in no_en)
              + "\n（在大綱的公開區塊加 <!-- en --> … <!-- /en --> 即可）")


if __name__ == "__main__":
    main()
