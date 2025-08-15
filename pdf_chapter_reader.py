import argparse
import re
import sys
from pathlib import Path
from typing import List, Tuple, Dict, Optional

from pypdf import PdfReader
from pdfminer.high_level import extract_text as pdfminer_extract_text

# ---------- Utilities ----------

CHAPTER_REGEXES = [
    r"^\s*chapter\s+\d+\b",          # Chapter 1
    r"^\s*chapter\s+[ivxlcdm]+\b",   # Chapter IV
    r"^\s*ch\.\s*\d+\b",             # Ch. 1
    r"^\s*book\s+\d+\b",             # Book 1 (some classics)
]

def is_likely_chapter_heading(line: str) -> bool:
    s = line.strip().lower()
    for pat in CHAPTER_REGEXES:
        if re.match(pat, s):
            return True
    # Also accept lines that look like "CHAPTER ONE" (all caps, short)
    if len(s) <= 40 and s.isupper() and any(k in s for k in ["CHAPTER", "BOOK"]):
        return True
    return False

def normalize_title(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())

# ---------- Extract via PDF Outlines (Bookmarks) ----------

def outlines_to_page_ranges(reader: PdfReader) -> Optional[List[Tuple[str, int, int]]]:
    """
    Returns a list of (title, start_page, end_page) if outlines exist and map to pages.
    Pages are 0-based, end_page is inclusive.
    """
    if not reader.outline:
        return None

    # Flatten outline (handles nested outlines)
    def flatten(outlines, level=0, acc=None):
        if acc is None:
            acc = []
        for item in outlines:
            if isinstance(item, list):
                flatten(item, level + 1, acc)
            else:
                try:
                    title = normalize_title(item.title)
                    page_index = reader.get_destination_page_number(item)
                    acc.append((title, page_index))
                except Exception:
                    # Some entries might not resolve; skip
                    continue
        return acc

    flat = flatten(reader.outline)
    if not flat:
        return None

    # Sort by page index, turn into ranges
    flat.sort(key=lambda x: x[1])
    ranges = []
    for i, (title, start) in enumerate(flat):
        end = (flat[i + 1][1] - 1) if i + 1 < len(flat) else (len(reader.pages) - 1)
        ranges.append((title, start, end))
    return ranges

# ---------- Fallback: Heuristic Heading Detection ----------

def guess_chapters_by_text(reader: PdfReader, max_pages: Optional[int] = None) -> List[Tuple[str, int, int]]:
    """
    Heuristically detect chapters by scanning page text for headings.
    Returns (title, start_page, end_page) with 0-based pages.
    More robust against:
    - Table of contents (TOC) lines with dotted leaders and trailing page numbers
    - Running headers repeating the same "Chapter N: ..." across many pages
    Strategy:
    - Scan only the top ~40 non-empty lines per page
    - Ignore TOC-looking lines (many dots + trailing digits)
    - Collect hits, then keep only the first occurrence per chapter number
    - If no chapter number is found, fall back to first unique title occurrence
    """
    n_pages = len(reader.pages)
    if max_pages:
        n_pages = min(n_pages, max_pages)

    hits: List[Tuple[int, str]] = []  # (page_idx, title)

    toc_line_re = re.compile(r"\.{5,}\s*\d+\s*$")
    chapter_num_re = re.compile(r"^\s*chapter\s+(\d+)\b", re.IGNORECASE)

    for i in range(n_pages):
        try:
            # pdfminer is more robust for text extraction than pypdf for some PDFs
            text = pdfminer_extract_text((reader.stream, i, i))  # type: ignore
        except Exception:
            # Fallback: pypdf text extraction
            try:
                text = reader.pages[i].extract_text() or ""
            except Exception:
                text = ""

        if not text:
            continue

        # Look at the first ~40 lines; headings are typically near top
        raw_lines = text.splitlines()
        lines = [ln for ln in raw_lines if ln and ln.strip()][:40]

        for ln in lines:
            s = ln.strip()
            # Skip obvious TOC entries: dotted leaders with a trailing page number
            if toc_line_re.search(s):
                continue
            if is_likely_chapter_heading(s):
                title = normalize_title(s)
                hits.append((i, title))
                break

    if not hits:
        # If we find nothing, treat whole doc as one "chapter"
        return [("Full Document", 0, len(reader.pages) - 1)]

    # Sort by page and deduplicate per-chapter by number and by title (running headers)
    hits.sort(key=lambda x: x[0])

    first_by_chapnum: Dict[int, Tuple[int, str]] = {}
    first_by_title: Dict[str, Tuple[int, str]] = {}

    for p, t in hits:
        m = chapter_num_re.match(t)
        if m:
            num = int(m.group(1))
            if num not in first_by_chapnum:
                first_by_chapnum[num] = (p, t)
        else:
            # For non-numbered headings, only take first exact title occurrence
            key = t.lower()
            if key not in first_by_title:
                first_by_title[key] = (p, t)

    # Prefer numbered chapters ordered by their first page; then append non-numbered by page
    selected: List[Tuple[int, str]] = []
    if first_by_chapnum:
        selected.extend(sorted(((p, t) for _, (p, t) in first_by_chapnum.items()), key=lambda x: x[0]))
    if first_by_title:
        selected.extend(sorted(first_by_title.values(), key=lambda x: x[0]))

    if not selected:
        # Fallback to first occurrence per page (shouldn't happen due to above)
        cleaned: List[Tuple[int, str]] = []
        seen_pages = set()
        for p, t in hits:
            if p not in seen_pages:
                cleaned.append((p, t))
                seen_pages.add(p)
        selected = cleaned

    # Build contiguous ranges using selected start pages
    ranges: List[Tuple[str, int, int]] = []
    for i, (p, t) in enumerate(selected):
        end = (selected[i + 1][0] - 1) if i + 1 < len(selected) else (len(reader.pages) - 1)
        ranges.append((t, p, end))

    return ranges

# ---------- Extract Text for a Page Range ----------

def _clean_text_block(raw: str) -> str:
    """
    Remove common PDF noise: running headers/footers, TOC dotted leaders, page numbers,
    and lines that are mostly punctuation/fill-ins. Also collapses excessive whitespace.
    """
    cleaned_lines: List[str] = []
    # Compile regexes once
    dotted_leader_re = re.compile(r"\.{5,}\s*\d+\s*$")  # e.g., '...... 43'
    mostly_punct_re = re.compile(r"^[\s\.\-–—_•·=]{5,}$")
    page_number_only_re = re.compile(r"^\s*\d+\s*$")
    header_fragments = (
        "Entrepreneurship Bootcamp",
        "Defy Ventures",
        "Defy the Odds",
        "Textbook",
        "Appendix",
    )
    chapter_header_re = re.compile(r"^\s*Chapter\s+\d+\s*:\s+.*", re.IGNORECASE)

    for ln in raw.splitlines():
        s = ln.strip()
        if not s:
            # keep single blank lines (handled later)
            cleaned_lines.append("")
            continue
        # skip running headers/footers
        if any(frag in s for frag in header_fragments):
            continue
        # skip dotted leader TOC-like lines
        if dotted_leader_re.search(s):
            continue
        # skip lines made mostly of punctuation/fill-in scaffolding
        if mostly_punct_re.match(s):
            continue
        # skip standalone page numbers
        if page_number_only_re.match(s):
            continue
        # skip repeated chapter headers that appear on many pages
        if chapter_header_re.match(s):
            continue
        cleaned_lines.append(s)

    # Collapse excessive blank lines
    compact: List[str] = []
    blank = False
    for s in cleaned_lines:
        if s == "":
            if not blank:
                compact.append("")
            blank = True
        else:
            compact.append(s)
            blank = False

    out = "\n".join(compact).strip()
    return out


def extract_text_range(reader: PdfReader, start_page: int, end_page: int) -> str:
    parts: List[str] = []
    for i in range(start_page, end_page + 1):
        # Try pdfminer first (better layout), fall back to pypdf
        try:
            text = pdfminer_extract_text((reader.stream, i, i))  # type: ignore
        except Exception:
            try:
                text = reader.pages[i].extract_text() or ""
            except Exception:
                text = ""
        if text:
            parts.append(_clean_text_block(text))
    # Join and do a final pass to remove any residual artifacts introduced by joins
    final = "\n\n".join([p for p in parts if p])
    return _clean_text_block(final)

# ---------- TTS ----------

def speak_text_offline(text: str, rate: int = 175, volume: float = 1.0, voice: Optional[str] = None):
    """
    Offline TTS using pyttsx3 (cross-platform). On macOS you may also call `say` via subprocess if you prefer.
    """
    import pyttsx3
    engine = pyttsx3.init()
    engine.setProperty("rate", rate)
    engine.setProperty("volume", volume)
    if voice:
        # List voices to find exact name/id if needed
        for v in engine.getProperty("voices"):
            if voice.lower() in (v.name.lower(), v.id.lower()):
                engine.setProperty("voice", v.id)
                break
    engine.say(text)
    engine.runAndWait()

def save_mp3_gtts(text: str, out_path: Path, lang: str = "en"):
    from gtts import gTTS
    tts = gTTS(text=text, lang=lang)
    tts.save(str(out_path))

# ---------- CLI ----------

def list_chapters(chapters: List[Tuple[str, int, int]]):
    for idx, (title, s, e) in enumerate(chapters, start=1):
        print(f"{idx:>2}. {title}  [pages {s+1}–{e+1}]")

def main():
    parser = argparse.ArgumentParser(description="PDF Chapter Reader")
    parser.add_argument("pdf", type=str, help="Path to the PDF file")
    parser.add_argument("--list", action="store_true", help="List detected/outlined chapters")
    parser.add_argument("--chapter-index", type=int, help="Read chapter by its index (see --list)")
    parser.add_argument("--chapter-title", type=str, help='Read chapter by (partial) title match, e.g. "Chapter 3"')
    parser.add_argument("--save-mp3", type=str, help="Save selected chapter to an MP3 file (uses gTTS)")
    parser.add_argument("--rate", type=int, default=175, help="Speech rate for offline TTS (pyttsx3)")
    parser.add_argument("--voice", type=str, help="Voice name/id substring for pyttsx3")
    parser.add_argument("--use-outlines-only", action="store_true", help="Fail if no PDF outlines (bookmarks) found")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"File not found: {pdf_path}", file=sys.stderr)
        sys.exit(1)

    reader = PdfReader(str(pdf_path))

    chapters = outlines_to_page_ranges(reader)
    if not chapters:
        if args.use_outlines_only:
            print("No PDF outlines found.", file=sys.stderr)
            sys.exit(2)
        # Heuristic detection
        chapters = guess_chapters_by_text(reader)

    if args.list or (args.chapter_index is None and not args.chapter_title and not args.save_mp3):
        print(f"Chapters found in {pdf_path.name}:")
        list_chapters(chapters)
        print("\nChoose with --chapter-index N or --chapter-title \"...\"")
        return

    # Resolve which chapter
    chosen: Optional[Tuple[str, int, int]] = None
    if args.chapter_index:
        i = args.chapter_index - 1
        if i < 0 or i >= len(chapters):
            print("Invalid --chapter-index", file=sys.stderr)
            sys.exit(3)
        chosen = chapters[i]
    elif args.chapter_title:
        needle = args.chapter_title.strip().lower()
        for ch in chapters:
            if needle in ch[0].lower():
                chosen = ch
                break
        if not chosen:
            print("No chapter matched --chapter-title", file=sys.stderr)
            sys.exit(4)
    else:
        # Default to first
        chosen = chapters[0]

    title, start_page, end_page = chosen
    print(f"Selected: {title} [pages {start_page+1}–{end_page+1}]")
    text = extract_text_range(reader, start_page, end_page)
    if not text:
        print("No text extracted. If this is a scanned PDF, run OCR first (see notes).", file=sys.stderr)
        sys.exit(5)

    if args.save_mp3:
        out = Path(args.save_mp3)
        save_mp3_gtts(text, out)
        print(f"Saved MP3: {out}")
    else:
        speak_text_offline(text, rate=args.rate, voice=args.voice)

if __name__ == "__main__":
    main()
