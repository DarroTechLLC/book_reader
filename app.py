import os
import re
import logging
import hashlib
import random
import time
import subprocess
from typing import List, Tuple
from flask import Flask, render_template, request, send_file, jsonify
from pypdf import PdfReader
from gtts import gTTS
from pathlib import Path
import tempfile
from pdfminer.high_level import extract_text as pdfminer_extract_text

# Import robust PDF utilities
from pdf_chapter_reader import (
    outlines_to_page_ranges,
    guess_chapters_by_text,
)

# Configure logging
# Keep our app informative, but silence extremely chatty third‑party libraries (e.g., gtts, urllib3)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
for noisy in [
    "urllib3",
    "gtts",
    "gtts.tts",
    "pypdf",
    "pdfminer",
    "werkzeug",
]:
    logging.getLogger(noisy).setLevel(logging.WARNING)

app = Flask(__name__)

# Persistent cache for generated audio files
CACHE_DIR = Path("cache/audio")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Utility: stable key by the actual text content and synthesis parameters

def audio_cache_key(chapter_index: int, chapter_title: str, text: str, engine: str, fmt: str, **params) -> str:
    h = hashlib.sha1()
    h.update(text.encode("utf-8", errors="ignore"))
    # include key params so changes produce a new file
    param_items = sorted((k, str(v)) for k, v in params.items())
    ident = f"{chapter_index}|{chapter_title}|{engine}|{fmt}|" + "|".join(f"{k}={v}" for k, v in param_items)
    h.update(ident.encode("utf-8"))
    return h.hexdigest()[:16]

class GTTSRateLimitError(Exception):
    pass

# Resilient gTTS chunk synthesizer with retries/backoff and tld rotation

def synthesize_with_gtts_chunks_retry(
    chunks: List[str],
    temp_dir: str,
    lang: str = "en",
    max_retries: int = 5,
    base_delay: float = 1.5,
    success_delay: Tuple[float, float] = (0.25, 0.6),
    tlds: Tuple[str, ...] = ("com", "us", "co.uk", "ca", "com.au"),
) -> List[str]:
    parts: List[str] = []
    for i, chunk in enumerate(chunks):
        part_path = os.path.join(temp_dir, f"part_{i}.mp3")
        attempt = 0
        while True:
            attempt += 1
            try:
                # Rotate tld to distribute load a bit
                tld = random.choice(tlds)
                tts = gTTS(text=chunk, lang=lang, slow=False, tld=tld)
                tts.save(part_path)
                parts.append(part_path)
                # Small random delay between successful chunk calls
                time.sleep(random.uniform(*success_delay))
                break
            except Exception as e:
                msg = str(e)
                is_429 = "429" in msg or "Too Many Requests" in msg
                if attempt >= max_retries:
                    if is_429:
                        raise GTTSRateLimitError(f"gTTS repeatedly returned 429 after {attempt} attempts") from e
                    raise
                sleep_s = base_delay * (2 ** (attempt - 1)) + random.uniform(0.0, 0.75)
                logger.warning(
                    f"gTTS chunk {i+1}/{len(chunks)} failed (attempt {attempt}/{max_retries}): {msg}. Retrying in {sleep_s:.1f}s…"
                )
                time.sleep(sleep_s)
    if not parts:
        raise RuntimeError("No audio parts generated")
    return parts

# macOS offline fallback using 'say' -> AIFF -> AAC/M4A
# Produces .m4a, which plays fine in HTML5 <audio>

def synthesize_with_say_mac(text: str, out_m4a_path: str, rate_wpm: int = 185, voice: str | None = None):
    aiff_path = out_m4a_path + ".aiff"
    text_file = None
    try:
        say_cmd = ["say", "-r", str(rate_wpm), "-o", aiff_path]
        if voice:
            say_cmd.extend(["-v", voice])
        # Feed text via temp file to avoid shell limits
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as tf:
            tf.write(text)
            text_file = tf.name
        subprocess.run(say_cmd + ["-f", text_file], check=True)
        # Convert to AAC in M4A container
        subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", aiff_path, out_m4a_path], check=True)
    finally:
        for p in [text_file, aiff_path]:
            try:
                if p and os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass

# Removed pydub import to avoid audioop/pyaudioop issues on Python 3.13
# We'll merge MP3 parts using a pure-Python approach that strips ID3 tags.

def _strip_id3v2_prefix(data: bytes) -> bytes:
    """If data begins with an ID3v2 tag, strip it. Returns remaining bytes."""
    if len(data) >= 10 and data[0:3] == b"ID3":
        # ID3v2 header: 10 bytes. Size is 4 synchsafe bytes at 6..9 (excluding header), big-endian 7-bit.
        size_bytes = data[6:10]
        size = ((size_bytes[0] & 0x7F) << 21) | ((size_bytes[1] & 0x7F) << 14) | ((size_bytes[2] & 0x7F) << 7) | (size_bytes[3] & 0x7F)
        total = 10 + size
        if total < len(data):
            return data[total:]
        return b""  # tag consumes whole file (shouldn't happen)
    return data

def _strip_id3v1_suffix(data: bytes) -> bytes:
    """If data ends with an ID3v1 tag (128 bytes starting with 'TAG'), strip it."""
    if len(data) >= 128 and data[-128:-125] == b"TAG":
        return data[:-128]
    return data

def merge_mp3_parts(mp3_paths, out_path: str):
    """
    Concatenate MP3 parts safely by:
    - Keeping ID3v2 tag only from the first part (if present)
    - Stripping ID3v1 from all but the last part
    - Stripping ID3v2 from subsequent parts before appending
    This avoids dependency on pydub/ffmpeg while producing a single playable MP3 in most players.
    """
    if not mp3_paths:
        raise RuntimeError("No MP3 parts to merge")
    with open(out_path, "wb") as out_f:
        for i, p in enumerate(mp3_paths):
            with open(p, "rb") as f:
                data = f.read()
            if i == 0:
                # Keep ID3v2 at start, but strip trailing ID3v1 if present (we'll add last part's tail)
                first = data
                first = _strip_id3v1_suffix(first)
                out_f.write(first)
            else:
                # Remove leading ID3v2 and trailing ID3v1 from middle parts
                part = _strip_id3v2_prefix(data)
                part = _strip_id3v1_suffix(part)
                out_f.write(part)
        # Finally, append the last part's tail including possible ID3v1 tag
        # We already wrote the last part in loop above without its ID3v1, so we need to add last part again? No.
        # Instead, handle last part specially: rewrite previous write to include ID3v1.
    # Re-open to patch in last part tail (simpler approach: rewrite last part behavior)
    # Simpler redo: perform a second pass for the last part to append its ID3v1 only if present.
    last_path = mp3_paths[-1]
    with open(last_path, "rb") as f:
        last_data = f.read()
    # Extract only the ID3v1 tail if present, else nothing
    if len(last_data) >= 128 and last_data[-128:-125] == b"TAG":
        with open(out_path, "ab") as out_f2:
            out_f2.write(last_data[-128:])


def chunk_text_for_tts(text: str, max_chars: int = 3000):
    """Split text into ~max_chars chunks on sentence boundaries."""
    import re as _re
    sentences = _re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    cur = ""
    for s in sentences:
        if not s:
            continue
        # If the sentence itself is massive, hard-split it
        if len(s) > max_chars:
            for i in range(0, len(s), max_chars):
                if cur:
                    chunks.append(cur.strip())
                    cur = ""
                chunks.append(s[i:i+max_chars].strip())
            continue
        if len(cur) + len(s) + 1 <= max_chars:
            cur = (cur + " " + s).strip() if cur else s
        else:
            if cur:
                chunks.append(cur.strip())
            cur = s
    if cur:
        chunks.append(cur.strip())
    return chunks


def synthesize_with_gtts_chunks(chunks, temp_dir, lang="en"):
    """Synthesize a list of text chunks with gTTS and return paths to MP3 parts."""
    parts = []
    for i, chunk in enumerate(chunks):
        part_path = os.path.join(temp_dir, f"part_{i}.mp3")
        tts = gTTS(text=chunk, lang=lang, slow=False)
        tts.save(part_path)
        parts.append(part_path)
    if not parts:
        raise RuntimeError("No audio parts generated")
    return parts

def extract_chapter_text(pdf_path, start_page, end_page):
    """Extract text from a range of pages in a PDF using robust fallback (pdfminer -> pypdf)."""
    try:
        logger.info(f"Extracting text from pages {start_page} to {end_page}")
        reader = PdfReader(pdf_path)

        total_pages = len(reader.pages)
        if start_page < 0 or end_page >= total_pages or start_page > end_page:
            logger.error(f"Invalid page range: {start_page}-{end_page}, PDF has {total_pages} pages")
            return "Error: Invalid page range"

        # Extract per-page using pdfminer first (handles compressed/object streams better),
        # fall back to pypdf if needed.
        parts = []
        for page_num in range(start_page, end_page + 1):
            page_text = ""
            try:
                page_text = pdfminer_extract_text(pdf_path, page_numbers=[page_num]) or ""
            except Exception:
                page_text = ""
            if not page_text:
                try:
                    page = reader.pages[page_num]
                    page_text = page.extract_text() or ""
                except Exception:
                    page_text = ""
            if page_text:
                # Basic cleanup similar to pdf_chapter_reader._clean_text_block
                lines = [ln.strip() for ln in page_text.splitlines()]
                cleaned = []
                for ln in lines:
                    if not ln:
                        cleaned.append("")
                        continue
                    if ln.startswith("Entrepreneurship Bootcamp") or ln.startswith("Defy Ventures"):
                        continue
                    if re.fullmatch(r"\d+", ln):
                        continue
                    cleaned.append(ln)
                # collapse excessive blank lines
                compact = []
                blank = False
                for ln in cleaned:
                    if ln == "":
                        if not blank:
                            compact.append("")
                        blank = True
                    else:
                        compact.append(ln)
                        blank = False
                norm = "\n".join(compact).strip()
                if norm:
                    parts.append(norm)
        text = "\n\n".join(parts).strip()
        if not text:
            logger.error("No text extracted from any pages in the chapter (possibly image-only PDF)")
            return "Error: Could not extract text from this chapter."

        logger.info(f"Successfully extracted {len(text)} characters from chapter")
        return text

    except Exception as e:
        logger.error(f"Error processing PDF: {str(e)}")
        return f"Error: Failed to process PDF: {str(e)}"

def get_chapters(pdf_path):
    try:
        logger.info(f"Reading PDF (pypdf): {pdf_path}")
        reader = PdfReader(pdf_path)
        total_pages = len(reader.pages)
        logger.info(f"PDF has {total_pages} pages")

        # 1) Prefer PDF outlines/bookmarks if available
        outline_ranges = outlines_to_page_ranges(reader)
        ranges = None
        if outline_ranges:
            ranges = outline_ranges
            logger.info(f"Found {len(ranges)} chapters from PDF outlines")
        else:
            # 2) Fallback: heuristic detection (pdfminer + heading rules)
            ranges = guess_chapters_by_text(reader)
            logger.info(f"Found {len(ranges)} chapters heuristically")

        chapters = []
        for idx, (title, start, end) in enumerate(ranges, start=1):
            # Validate and clamp page ranges just in case
            start = max(0, min(start, total_pages - 1))
            end = max(start, min(end, total_pages - 1))
            # Ensure a friendly title
            pretty_title = title
            if not title.lower().startswith("chapter"):
                pretty_title = f"Chapter {idx}: {title}"
            chapters.append({
                'title': pretty_title,
                'start_page': start,
                'end_page': end,
                'number': idx,
            })
            logger.debug(f"{pretty_title}: pages {start}-{end}")

        return chapters

    except Exception as e:
        logger.error(f"Error getting chapters: {str(e)}")
        return []

def clean_text_for_tts(text):
    """Clean and prepare text for TTS processing."""
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove page numbers and common headers/footers
    text = re.sub(r'\d+\s*$', '', text)
    text = re.sub(r'^Entrepreneurship Bootcamp.*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^Defy Ventures.*$', '', text, flags=re.MULTILINE)
    # Clean up any remaining whitespace
    text = text.strip()
    return text

@app.route('/')
def index():
    pdf_path = "BOOTCAMP_BOOK_01-compressed.pdf"
    chapters = get_chapters(pdf_path)
    return render_template('index.html', chapters=chapters)

@app.route('/get_audio/<int:chapter_index>')
def get_audio(chapter_index):
    try:
        app.logger.info(f"Processing audio request for chapter {chapter_index}")
        pdf_path = "BOOTCAMP_BOOK_01-compressed.pdf"
        
        if not os.path.exists(pdf_path):
            app.logger.error(f"PDF file not found: {pdf_path}")
            return jsonify({'error': 'PDF file not found'}), 404
            
        chapters = get_chapters(pdf_path)
        app.logger.info(f"Found {len(chapters)} chapters")
        
        if chapter_index < 0 or chapter_index >= len(chapters):
            app.logger.error(f"Invalid chapter index: {chapter_index}")
            return jsonify({'error': 'Invalid chapter index'}), 400
        
        chapter = chapters[chapter_index]
        app.logger.info(f"Processing chapter: {chapter['title']}")
        
        chapter_text = extract_chapter_text(pdf_path, chapter['start_page'], chapter['end_page'])
        if not chapter_text or chapter_text.startswith("Error:"):
            app.logger.error(f"Failed to extract text from chapter {chapter_index}")
            return jsonify({'error': 'Failed to extract text from chapter'}), 500
            
        # Clean and prepare text for TTS
        chapter_text = clean_text_for_tts(chapter_text)
        app.logger.info(f"Cleaned text length: {len(chapter_text)} characters")
        
        if not chapter_text:
            app.logger.error("No text remained after cleaning")
            return jsonify({'error': 'No valid text to convert to speech'}), 500
        
        # Choose output format; prefer MP3 when gTTS succeeds
        engine = "gtts"
        out_fmt = "mp3"

        # Compute cache key and paths
        cache_key = audio_cache_key(
            chapter_index,
            chapter['title'],
            chapter_text,
            engine=engine,
            fmt=out_fmt,
            lang="en",
            chunk=3000,
        )
        cached_mp3 = CACHE_DIR / f"chapter_{chapter_index}_{cache_key}.mp3"
        cached_m4a = CACHE_DIR / f"chapter_{chapter_index}_{cache_key}.m4a"

        # Serve from cache if available
        if cached_mp3.exists():
            app.logger.info(f"Cache hit (MP3): {cached_mp3} [{cached_mp3.stat().st_size} bytes]")
            return send_file(str(cached_mp3), mimetype='audio/mpeg', as_attachment=False, download_name=cached_mp3.name, conditional=True)
        if cached_m4a.exists():
            app.logger.info(f"Cache hit (M4A): {cached_m4a} [{cached_m4a.stat().st_size} bytes]")
            return send_file(str(cached_m4a), mimetype='audio/mp4', as_attachment=False, download_name=cached_m4a.name, conditional=True)

        # No cache: generate into a temp location first
        temp_dir = tempfile.mkdtemp()
        audio_path = os.path.join(temp_dir, f'chapter_{chapter_index}.mp3')
        app.logger.info(f"Saving audio to: {audio_path}")

        # 1) Try gTTS with retries/backoff, then merge and move to cache
        try:
            chunks = chunk_text_for_tts(chapter_text, max_chars=3000)
            app.logger.info(f"Chunked into {len(chunks)} segments for TTS")
            parts = synthesize_with_gtts_chunks_retry(chunks, temp_dir, lang='en')
            merge_mp3_parts(parts, audio_path)
            size = os.path.getsize(audio_path) if os.path.exists(audio_path) else 0
            app.logger.info(f"TTS generation (chunked) completed successfully: {size} bytes")
            os.replace(audio_path, cached_mp3)
            return send_file(
                str(cached_mp3),
                mimetype='audio/mpeg',
                as_attachment=False,
                download_name=cached_mp3.name,
                conditional=True,
            )
        except GTTSRateLimitError as e:
            app.logger.warning(f"gTTS rate-limited; falling back to macOS say: {e}")
        except Exception as e:
            app.logger.error(f"TTS generation failed: {e}")

        # 2) Fallback: macOS offline TTS (M4A)
        try:
            fallback_out = os.path.join(temp_dir, f"chapter_{chapter_index}.m4a")
            synthesize_with_say_mac(chapter_text, fallback_out, rate_wpm=185)
            if os.path.exists(fallback_out) and os.path.getsize(fallback_out) > 0:
                os.replace(fallback_out, cached_m4a)
                app.logger.info(f"Offline TTS (macOS say) succeeded: {cached_m4a} [{cached_m4a.stat().st_size} bytes]")
                return send_file(
                    str(cached_m4a),
                    mimetype='audio/mp4',
                    as_attachment=False,
                    download_name=cached_m4a.name,
                    conditional=True,
                )
            else:
                raise RuntimeError("macOS say produced empty file")
        except Exception as e:
            app.logger.error(f"Offline fallback failed: {e}")
            return jsonify({'error': 'Failed to generate audio (both online and offline paths failed).'}), 500
        
    except Exception as e:
        app.logger.error(f"Error generating audio: {str(e)}")
        return jsonify({'error': f'Failed to generate audio: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8080)