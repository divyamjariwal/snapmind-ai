"""
Query-writing tool for the human-written evaluation set.

    streamlit run scripts/annotate_queries.py

The annotator sees ONLY the screenshot: no OCR text, caption or LLM
metadata. They write two queries they would really type to find it again:

    keyword      2-5 words           "gate score 2024"
    descriptive  a short sentence    "the page showing my exam marks"

Answers are saved after every screenshot to annotations/queries_<name>.json,
so closing the browser loses nothing. Two people can split the work with the
"Part 1 of 2 / Part 2 of 2" option. Afterwards, run build_query_set.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for `backend`

import json
from datetime import datetime
from pathlib import Path

import streamlit as st


METADATA_DIR = Path("data/metadata")
OUT_DIR = Path("annotations")

GUIDELINES = """
**Picture this:** you took this screenshot a few weeks ago and now want to find it again.
Write what you would actually type into a search box.

1. **Keyword query**: 2–5 words, the way you'd search Google.
   *e.g.* `gate score 2024`, `python keyerror`, `pizza menu prices`
2. **Descriptive query**: one short natural sentence about what the screenshot shows.
   *e.g.* `the page showing my exam marks`, `error I got while running my flask app`
3. Write from **memory and meaning**. Don't copy more than 2–3 words in a row from the
   screenshot into the descriptive query.
4. Don't open the SnapMind app or its metadata while writing queries.
5. If the screenshot is unreadable or a near-duplicate of one you already did, press **Skip**.
"""


def load_screenshots():
    items = []
    for f in sorted(METADATA_DIR.glob("*.json")):
        with open(f, "r", encoding="utf-8") as fh:
            image_path = json.load(fh).get("image_path", "")
        # Only the image path is read; no metadata is ever shown.
        path = Path(str(image_path).replace("\\", "/"))
        if path.exists():
            items.append({"doc_id": f.stem, "image": path})
    return items


def load_answers(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_answers(path, answers):
    OUT_DIR.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(answers, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def validate(keyword, descriptive):
    problems = []
    kw, ds = keyword.split(), descriptive.split()
    if not kw or not ds:
        problems.append("Fill in both queries (or press Skip).")
    if len(kw) > 6:
        problems.append("Keyword query should be at most ~5 words.")
    if ds and len(ds) < 4:
        problems.append("Descriptive query should be a short sentence (4+ words).")
    if keyword.strip().lower() == descriptive.strip().lower() and kw:
        problems.append("The two queries should be different.")
    return problems


def main():
    st.set_page_config(page_title="SnapMind query annotation", layout="wide")
    st.title("✍️ Write search queries")

    with st.sidebar:
        name = st.text_input("Your name (used in the file name)").strip().lower().replace(" ", "_")
        part = st.radio("Which screenshots?", ["All", "Part 1 of 2", "Part 2 of 2"])
        with st.expander("Guidelines", expanded=True):
            st.markdown(GUIDELINES)

    if not name:
        st.info("Enter your name in the sidebar to start.")
        return

    screenshots = load_screenshots()
    if part != "All":
        half = 0 if part.startswith("Part 1") else 1
        screenshots = [s for i, s in enumerate(screenshots) if i % 2 == half]

    out_path = OUT_DIR / f"queries_{name}.json"
    answers = load_answers(out_path)
    done = sum(1 for s in screenshots if s["doc_id"] in answers)

    st.progress(done / max(len(screenshots), 1), text=f"{done} / {len(screenshots)} done")

    if "idx" not in st.session_state or st.session_state.get("who") != (name, part):
        st.session_state.who = (name, part)
        st.session_state.idx = next(
            (i for i, s in enumerate(screenshots) if s["doc_id"] not in answers),
            len(screenshots),
        )

    idx = st.session_state.idx
    if idx >= len(screenshots):
        st.success(f"All done. Saved to `{out_path}`. Next: `python scripts/build_query_set.py`")
        if st.button("◀ Back to last screenshot") and screenshots:
            st.session_state.idx = len(screenshots) - 1
            st.rerun()
        return

    item = screenshots[idx]
    previous = answers.get(item["doc_id"], {})

    left, right = st.columns([3, 2])
    with left:
        st.image(str(item["image"]), width="stretch")
    with right:
        st.caption(f"Screenshot {idx + 1} of {len(screenshots)}")
        with st.form(key=f"form_{item['doc_id']}"):
            keyword = st.text_input("Keyword query (2–5 words)", value=previous.get("keyword", ""))
            descriptive = st.text_input("Descriptive query (one short sentence)",
                                        value=previous.get("descriptive", ""))
            c1, c2, c3 = st.columns(3)
            save = c1.form_submit_button("Save & next ▶", type="primary")
            skip = c2.form_submit_button("Skip")
            back = c3.form_submit_button("◀ Back")

        if back:
            st.session_state.idx = max(0, idx - 1)
            st.rerun()
        if skip or save:
            if save:
                problems = validate(keyword, descriptive)
                if problems:
                    for p in problems:
                        st.warning(p)
                    return
            answers[item["doc_id"]] = {
                "keyword": "" if skip else keyword.strip(),
                "descriptive": "" if skip else descriptive.strip(),
                "skipped": bool(skip),
                "annotator": name,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
            save_answers(out_path, answers)
            st.session_state.idx = idx + 1
            st.rerun()


main()
