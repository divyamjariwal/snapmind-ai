"""
Relevance-grading tool for the pooled candidates.

    streamlit run judge_pool.py

One query per page with all of its candidate screenshots in a grid. Every
candidate starts at 0 (not relevant), so you only change the ones that match.
Candidates are shuffled and carry no system name or rank, so the grader can't
tell which system found them. Grades are saved after every query to
annotations/judgments_<name>.json.

Second annotator: choose "Agreement subset only" (about 20% of queries) so that
Cohen's kappa can be computed with relevance_pool.py merge.
"""

import json
from datetime import datetime
from pathlib import Path

import streamlit as st


OUT_DIR = Path("annotations")
GRADES = {0: "0 · Not relevant", 1: "1 · Partly", 2: "2 · Exactly"}

GUIDELINES = """
Would this screenshot be a **good answer** if you typed the query?

* **2 · Exactly**: yes, it's what the query is looking for.
* **1 · Partly**: same topic or app, but not quite what the query describes.
* **0 · Not relevant**: anything else (the default).

Judge only the screenshot against the query. Don't worry about how other
screenshots compare. Unsure between 0 and 1? Choose 1.
"""


def main():
    st.set_page_config(page_title="SnapMind relevance judgments", layout="wide")
    st.title("⚖️ Grade search results")

    pools = sorted(OUT_DIR.glob("pool_*.json"))
    with st.sidebar:
        if not pools:
            st.error("No annotations/pool_*.json found. Run `relevance_pool.py pool` first.")
            return
        pool_path = st.selectbox("Pool", pools, format_func=lambda p: p.name)
        name = st.text_input("Your name").strip().lower().replace(" ", "_")
        subset = st.radio("Queries", ["All queries", "Agreement subset only (2nd annotator)"])
        cols = st.slider("Images per row", 2, 6, 4)
        with st.expander("Guidelines", expanded=True):
            st.markdown(GUIDELINES)

    if not name:
        st.info("Enter your name in the sidebar to start.")
        return

    pool = json.loads(Path(pool_path).read_text(encoding="utf-8"))
    if subset.startswith("Agreement"):
        pool = [p for p in pool if p["agreement_subset"]]
    tag = pool_path.stem.removeprefix("pool_")
    out_path = OUT_DIR / f"judgments_{tag}_{name}.json"
    judgments = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    done = sum(1 for p in pool if p["qid"] in judgments)
    st.progress(done / max(len(pool), 1), text=f"{done} / {len(pool)} queries graded")

    key = (str(pool_path), name, subset)
    if st.session_state.get("who") != key:
        st.session_state.who = key
        st.session_state.idx = next(
            (i for i, p in enumerate(pool) if p["qid"] not in judgments), len(pool))

    idx = st.session_state.idx
    if idx >= len(pool):
        st.success(f"All done. Saved to `{out_path}`. Next: `python relevance_pool.py merge ...`")
        if st.button("◀ Back to last query") and pool:
            st.session_state.idx = len(pool) - 1
            st.rerun()
        return

    item = pool[idx]
    previous = judgments.get(item["qid"], {}).get("grades", {})
    st.caption(f"Query {idx + 1} of {len(pool)}  ·  {len(item['candidates'])} candidates")
    st.markdown(f"## “{item['query']}”")

    with st.form(key=f"judge_{item['qid']}"):
        grades = {}
        grid = st.columns(cols)
        for i, cand in enumerate(item["candidates"]):
            with grid[i % cols]:
                if cand["image"] and Path(cand["image"]).exists():
                    st.image(cand["image"], width="stretch")
                else:
                    st.warning("image missing")
                grades[cand["doc_id"]] = st.radio(
                    "grade", options=list(GRADES), format_func=GRADES.get,
                    index=previous.get(cand["doc_id"], 0),
                    key=f"{item['qid']}|{cand['doc_id']}", label_visibility="collapsed",
                )
        if not item["candidates"]:
            st.info("No extra candidates for this query: just press Save.")
        c1, c2 = st.columns([1, 5])
        save = c1.form_submit_button("Save & next ▶", type="primary")
        back = c2.form_submit_button("◀ Back")

    if back:
        st.session_state.idx = max(0, idx - 1)
        st.rerun()
    if save:
        judgments[item["qid"]] = {
            "grades": grades,
            "annotator": name,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        OUT_DIR.mkdir(exist_ok=True)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(judgments, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(out_path)
        st.session_state.idx = idx + 1
        st.rerun()


main()
