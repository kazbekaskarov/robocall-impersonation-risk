"""Recover per-recording campaign identifiers from the FTC letters (Attachment A).

Every Project Point of No Entry letter ends with "Attachment A", a chart of the
illegal robocalls the FTC attributes to the carrier. Each row lists the date, the
caller ID, the *Robocall Campaign Identifier* assigned by the Industry Traceback
Group (e.g. ``SSA-Impers-P1``) and a link
``https://portal2.tracebacks.org/api/public/attachments/<ID>`` to the recording.
``<ID>`` is the numeric prefix of the dataset's ``file_name``.

The charts have no ruling lines and the link wraps over two text lines, so plain
text extraction mis-aligns rows. We therefore parse word bounding boxes:
each link defines one table row whose vertical centre is the midpoint of the link's
two lines, and every word in the campaign column is assigned to the nearest row.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ID_RE = re.compile(r"(?:attachments|[a-z]*ments)/(\d+)")
URL_START_RE = re.compile(r"https?://portal\d*\.tracebacks\.org")
HEADER_WORDS = {"Robocall", "Campaign", "Identifier", "Date", "of", "ITG", "Notification",
                "Call", "Caller", "ID", "Link", "to", "Recording", "Potential", "Violation"}


def _centre(w) -> float:
    return (w["top"] + w["bottom"]) / 2


def parse_letter(pdf_path: Path) -> pd.DataFrame:
    import pdfplumber

    rows = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for pno, page in enumerate(pdf.pages):
            words = page.extract_words(keep_blank_chars=False, use_text_flow=False)
            id_words = [w for w in words if ID_RE.search(w["text"])]
            if not id_words:
                continue
            url_starts = [w for w in words if URL_START_RE.match(w["text"])]
            # --- one row per recording link -------------------------------------
            row_list = []
            for w in id_words:
                rec_id = ID_RE.search(w["text"]).group(1)
                if URL_START_RE.match(w["text"]):           # link on a single line
                    top = w["top"]
                else:                                        # wrapped link: find its first line
                    above = [u for u in url_starts
                             if 0 < w["top"] - u["top"] < 20 and abs(u["x0"] - w["x0"]) < 120]
                    top = min(above, key=lambda u: w["top"] - u["top"])["top"] if above else w["top"]
                row_list.append({"id": rec_id, "centre": (top + w["bottom"]) / 2,
                                 "link_x0": min([w["x0"]] + [u["x0"] for u in url_starts]) })
            if not row_list:
                continue
            link_x0 = min(r["link_x0"] for r in row_list)
            # --- campaign column: right of the 10-digit caller IDs, left of the link column
            # Long identifiers overflow their cell and get glued to neighbouring words, so the
            # column is read character by character: right of the digits of the caller-ID
            # column, left of the link column.
            callers = [w for w in words if re.match(r"\+?1?\d{10}", w["text"]) and w["x1"] < link_x0]
            digit_x1 = [c["x1"] for c in page.chars
                        if c["text"].isdigit() and any(w["x0"] <= c["x0"] and c["x1"] <= w["x1"] + 0.5
                                                       and abs(c["top"] - w["top"]) < 2 for w in callers)]
            col_left = max(digit_x1) if digit_x1 else 0
            centres = [r["centre"] for r in row_list]
            assigned: dict[int, list] = {i: [] for i in range(len(row_list))}
            for ch in page.chars:
                if not (ch["x0"] >= col_left - 0.5 and ch["x1"] <= link_x0 + 0.5) or not ch["text"].strip():
                    continue
                c = (ch["top"] + ch["bottom"]) / 2
                i = min(range(len(centres)), key=lambda k: abs(centres[k] - c))
                if abs(centres[i] - c) < 16:
                    assigned[i].append(ch)
            for i, r in enumerate(row_list):
                chs = sorted(assigned[i], key=lambda ch: (round(ch["top"]), ch["x0"]))
                text = "".join(ch["text"] for ch in chs)
                for hw in sorted(HEADER_WORDS, key=len, reverse=True):
                    text = text.replace(hw, "") if text == hw else text
                rows.append({"recording_id": r["id"],
                             "campaign": text or None,
                             "page": pno, "pdf": pdf_path.name})
    return pd.DataFrame(rows)


def parse_all(pdf_dir: Path) -> pd.DataFrame:
    frames = [parse_letter(p) for p in sorted(pdf_dir.glob("*.pdf"))]
    return pd.concat([f for f in frames if len(f)], ignore_index=True)
