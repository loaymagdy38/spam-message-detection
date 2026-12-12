"""Spam Check: Streamlit front end for a Multinomial Naive Bayes spam classifier."""
from __future__ import annotations

import logging
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from spamcheck import __version__, charts, core, styles, views
from spamcheck.config import get_settings

SETTINGS = get_settings()
logging.basicConfig(level=SETTINGS.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("spamcheck.app")

st.set_page_config(page_title="Spam Check", page_icon="📨", layout="wide")
st.markdown(styles.CSS, unsafe_allow_html=True)

CHART_CONFIG = {"displayModeBar": False}

EXAMPLES = {
    "Prize notice": "WINNER!! You have been selected to receive a £900 prize reward. To claim call 09061701461 now. "
                    "Claim code KL341. Valid 12 hours only.",
    "Delivery notice": "Your parcel could not be delivered. Reply YES to reschedule delivery for tomorrow.",
    "Quiz night": "Free entry to the quiz night this weekend. Text me back and I will put your name down.",
    "Everyday message": "Hey, running 10 mins late. Can you grab me a coffee on your way? I will pay you back tonight.",
}


# --------------------------------------------------------------------------- resources


@st.cache_resource(show_spinner="Loading model…")
def get_artifacts() -> core.Artifacts:
    return core.load_artifacts(SETTINGS.vectorizer_path, SETTINGS.model_path, SETTINGS.checksum_file)


@st.cache_data(show_spinner=False)
def get_indicators(_art: core.Artifacts, fingerprint: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return core.top_indicators(_art, 15)


@st.cache_data(show_spinner=False, max_entries=4)
def read_upload(data: bytes, name: str, max_rows: int) -> pd.DataFrame:
    return core.read_table(data, name, max_rows)


try:
    ART = get_artifacts()
except core.ModelLoadError as exc:
    logger.error("Model failed to load: %s", exc)
    st.error(f"The model couldn't be loaded. {exc}")
    st.stop()


# --------------------------------------------------------------------------- sidebar

with st.sidebar:
    st.markdown("### Settings")
    threshold = st.slider(
        "Spam threshold",
        min_value=0.05,
        max_value=0.95,
        value=SETTINGS.default_threshold,
        step=0.05,
        format="%.2f",
        help="A message is called spam when its spam probability reaches this value.",
    )
    st.caption("Lower it to catch more spam, at the cost of flagging more genuine messages. "
               "Raise it to flag only the clearest cases.")
    st.divider()
    st.caption("Nothing is saved on the server. Your recent checks live only in this browser session.")
    st.caption(f"Version {__version__}. Model build {ART.fingerprint}.")


# --------------------------------------------------------------------------- header

st.title("Is this message spam?")
st.markdown(
    '<p class="lede">Paste a text message to see how likely it is to be spam, and which words drove the result. '
    "Check a whole file when you have many.</p>",
    unsafe_allow_html=True,
)

tab_single, tab_batch, tab_model = st.tabs(["Check a message", "Check a file", "About the model"])


# --------------------------------------------------------------------------- single message


def _load_example(name: str) -> None:
    st.session_state["input_text"] = EXAMPLES[name]


def _remember(text: str, probability: float, known: float) -> None:
    history = st.session_state.setdefault("history", [])
    history.insert(0, {
        "time": datetime.now().strftime("%H:%M:%S"),
        "message": text[:120],
        "spam_probability": probability,
        "known_words": known,
    })
    del history[SETTINGS.history_size:]


def render_analysis(text: str) -> None:
    scores = core.score_texts(ART, [text])
    probability = float(scores.spam_probability[0])
    known = float(scores.known_count[0])
    coverage = float(scores.known_ratio[0])
    verdict = core.classify(probability, known, threshold)

    if verdict == "unscored":
        st.warning(
            "The model doesn't recognise any of the words in this message, so it can't give a reliable answer. "
            "It was trained on English text messages, so other languages won't work."
        )
        return

    tokens = core.tokenize_with_weights(ART, text)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.html(views.verdict_html(verdict, probability, threshold))
        if ART.can_highlight:
            st.html(views.annotated_html(text, tokens))
            st.html(views.legend_html())
    with right:
        st.plotly_chart(charts.gauge(probability, threshold, verdict), width="stretch", config=CHART_CONFIG)

    if coverage < core.LOW_COVERAGE:
        st.warning(f"The model knows only {coverage:.0%} of the words here, so treat this result with caution.")

    st.divider()
    evidence, patterns = st.columns(2, gap="large")
    with evidence:
        st.markdown("#### Words that moved the score")
        terms = core.top_terms(tokens, 10)
        if terms:
            st.plotly_chart(charts.evidence_bar(terms), width="stretch", config=CHART_CONFIG)
        else:
            st.caption("No known words to show.")
    with patterns:
        st.markdown("#### Patterns in the text")
        signals = core.detect_signals(text)
        if signals:
            st.html(views.signals_html(signals))
        else:
            st.caption("No common spam patterns found in the text itself.")
        st.markdown(
            '<p class="note">These are rules of thumb for a human reader. They are separate from the model '
            "and don't change the score.</p>",
            unsafe_allow_html=True,
        )


with tab_single:
    st.session_state.setdefault("input_text", "")
    st.caption("Try an example")
    example_cols = st.columns(len(EXAMPLES))
    for column, name in zip(example_cols, EXAMPLES):
        column.button(name, key=f"example_{name}", on_click=_load_example, args=(name,))

    with st.form("single_message", border=False):
        st.text_area(
            "Message",
            key="input_text",
            height=150,
            max_chars=SETTINGS.max_chars,
            placeholder="Paste a text message here",
        )
        submitted = st.form_submit_button("Analyze message", type="primary")

    if submitted:
        try:
            cleaned = core.clean_text(st.session_state["input_text"], SETTINGS.max_chars)
        except core.InputError as exc:
            st.session_state.pop("analyzed", None)
            st.warning(str(exc))
        else:
            st.session_state["analyzed"] = cleaned
            first = core.score_texts(ART, [cleaned])
            _remember(cleaned, float(first.spam_probability[0]), float(first.known_count[0]))
            logger.info("single check: chars=%d probability=%.3f", len(cleaned), first.spam_probability[0])

    if st.session_state.get("analyzed"):
        render_analysis(st.session_state["analyzed"])

    history = st.session_state.get("history", [])
    if history:
        with st.expander(f"Recent checks ({len(history)})"):
            table = pd.DataFrame(history)
            table["verdict"] = [
                views.VERDICT_NAMES[v]
                for v in core.verdicts(table["spam_probability"].to_numpy(), table["known_words"].to_numpy(), threshold)
            ]
            st.dataframe(
                table[["time", "message", "verdict", "spam_probability"]],
                hide_index=True,
                width="stretch",
                column_config={
                    "time": "Time",
                    "message": "Message",
                    "verdict": "Result",
                    "spam_probability": st.column_config.ProgressColumn(
                        "Spam probability", min_value=0.0, max_value=1.0, format="percent"),
                },
            )
            if st.button("Clear recent checks"):
                st.session_state["history"] = []
                st.rerun()


# --------------------------------------------------------------------------- batch


def render_batch(batch: dict) -> None:
    frame: pd.DataFrame = batch["frame"].copy()
    probability = frame["spam_probability"].to_numpy()
    known = frame["known_words"].to_numpy()
    frame["verdict"] = core.verdicts(probability, known, threshold)

    total = len(frame)
    n_spam = int((frame["verdict"] == "spam").sum())
    n_border = int((frame["verdict"] == "borderline").sum())
    n_unscored = int((frame["verdict"] == "unscored").sum())

    cols = st.columns(4)
    cols[0].metric("Messages", f"{total:,}")
    cols[1].metric("Spam", f"{n_spam:,}")
    cols[2].metric("Borderline", f"{n_border:,}")
    cols[3].metric("Spam rate", f"{n_spam / total:.1%}")
    if n_unscored:
        st.warning(f"{n_unscored:,} messages contain no words the model knows, so they have no verdict.")

    st.plotly_chart(charts.probability_histogram(probability, threshold), width="stretch", config=CHART_CONFIG)

    if "actual" in frame:
        actual = np.where(known > 0, frame["actual"].to_numpy(), np.nan)
        result = core.evaluate(actual, probability >= threshold)
        if result:
            st.markdown("#### Accuracy against your labels")
            m = st.columns(4)
            m[0].metric("Accuracy", f"{result['accuracy']:.1%}")
            m[1].metric("Precision", f"{result['precision']:.1%}",
                        help="Of the messages flagged as spam, the share that really were spam.")
            m[2].metric("Recall", f"{result['recall']:.1%}",
                        help="Of the real spam, the share that was caught.")
            m[3].metric("F1 score", f"{result['f1']:.1%}")
            st.dataframe(
                pd.DataFrame(
                    [[result["tn"], result["fp"]], [result["fn"], result["tp"]]],
                    index=["Actually not spam", "Actually spam"],
                    columns=["Predicted not spam", "Predicted spam"],
                ),
                width="stretch",
            )

    st.markdown("#### Results")
    names = {key: views.VERDICT_NAMES[key] for key in ("spam", "borderline", "ham", "unscored")}
    chosen = st.multiselect(
        "Show", options=list(names), default=list(names), format_func=names.get, key="batch_filter"
    )
    view = frame[frame["verdict"].isin(chosen)].sort_values("spam_probability", ascending=False)
    shown = view.head(5000).copy()
    shown["verdict"] = shown["verdict"].map(names)
    columns = ["message", "verdict", "spam_probability", "known_word_ratio"]
    if "actual" in shown:
        shown["actual"] = shown["actual"].map({1.0: "Spam", 0.0: "Not spam"}).fillna("")
        columns.append("actual")
    st.dataframe(
        shown[columns],
        hide_index=True,
        width="stretch",
        column_config={
            "message": "Message",
            "verdict": "Result",
            "spam_probability": st.column_config.ProgressColumn(
                "Spam probability", min_value=0.0, max_value=1.0, format="percent"),
            "known_word_ratio": st.column_config.NumberColumn("Known words", format="percent",
                                                              help="Share of words the model recognises."),
            "actual": "Your label",
        },
    )
    if len(view) > len(shown):
        st.caption(f"Showing the first {len(shown):,} of {len(view):,} rows. The download has all of them.")

    export = frame.drop(columns=["known_words"]).assign(
        verdict=frame["verdict"].map(names), spam_probability=frame["spam_probability"].round(4),
        known_word_ratio=frame["known_word_ratio"].round(3))
    st.download_button(
        "Download results (CSV)",
        data=core.to_safe_csv(export),
        file_name="spam-check-results.csv",
        mime="text/csv",
        type="primary",
    )


with tab_batch:
    source = st.radio("Source", ["Upload a file", "Paste messages"], horizontal=True, label_visibility="collapsed")
    source_frame: pd.DataFrame | None = None
    text_column: str | None = None
    label_column: str | None = None
    source_name = ""

    if source == "Upload a file":
        upload = st.file_uploader(
            "CSV, TSV or TXT file",
            type=["csv", "tsv", "txt"],
            help=f"Up to {SETTINGS.max_upload_mb} MB and {SETTINGS.max_batch_rows:,} rows. "
                 "Use one message per row. A TXT file uses one message per line.",
        )
        if upload is not None:
            if upload.size > SETTINGS.max_upload_mb * 1024 * 1024:
                st.error(f"This file is larger than {SETTINGS.max_upload_mb} MB.")
            else:
                try:
                    source_frame = read_upload(upload.getvalue(), upload.name, SETTINGS.max_batch_rows)
                except core.InputError as exc:
                    st.error(str(exc))
                else:
                    source_name = upload.name
                    columns = list(source_frame.columns)
                    guess_text = core.guess_text_column(source_frame)
                    guess_label = core.guess_label_column(source_frame, exclude=guess_text)
                    pick_text, pick_label = st.columns(2)
                    text_column = pick_text.selectbox("Message column", columns, index=columns.index(guess_text))
                    label_options = ["None"] + [c for c in columns if c != text_column]
                    label_choice = pick_label.selectbox(
                        "Label column (optional)",
                        label_options,
                        index=label_options.index(guess_label) if guess_label in label_options else 0,
                        help="If your file already says which messages are spam, pick that column to see accuracy.",
                    )
                    label_column = None if label_choice == "None" else label_choice
    else:
        pasted = st.text_area("One message per line", height=180, key="batch_paste",
                              placeholder="Paste messages here, one per line")
        lines = [line for line in pasted.splitlines() if line.strip()]
        if len(lines) > SETTINGS.max_batch_rows:
            st.error(f"Pasting is limited to {SETTINGS.max_batch_rows:,} lines.")
        elif lines:
            source_frame = pd.DataFrame({"message": lines})
            text_column, source_name = "message", "pasted messages"

    run = st.button("Analyze all", type="primary", disabled=source_frame is None)
    if run and source_frame is not None and text_column is not None:
        texts = source_frame[text_column].astype(str).tolist()
        with st.spinner(f"Analyzing {len(texts):,} messages…"):
            scored = core.score_frame(ART, texts)
        if label_column:
            scored["actual"] = core.normalize_labels(source_frame[label_column]).to_numpy()
        st.session_state["batch"] = {"frame": scored, "name": source_name}
        logger.info("batch check: rows=%d", len(scored))

    if "batch" in st.session_state:
        st.divider()
        render_batch(st.session_state["batch"])
    elif source_frame is None:
        st.caption("Upload a file or paste some messages to get started.")


# --------------------------------------------------------------------------- model info

with tab_model:
    n_train = ART.n_train_ham + ART.n_train_spam
    a, b, c = st.columns(3)
    a.metric("Words it knows", f"{ART.vocabulary_size:,}")
    if n_train:
        b.metric("Training messages", f"{n_train:,}")
        c.metric("Spam in training data", f"{ART.n_train_spam / n_train:.1%}")

    spam_words, ham_words = get_indicators(ART, ART.fingerprint)
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Words that signal spam")
        st.plotly_chart(charts.indicator_bar(spam_words, styles.SPAM), width="stretch", config=CHART_CONFIG)
    with right:
        st.markdown("#### Words that signal not spam")
        st.plotly_chart(charts.indicator_bar(ham_words, styles.HAM), width="stretch", config=CHART_CONFIG)

    st.markdown("#### What to keep in mind")
    st.markdown(
        "- The model counts words and ignores their order, so it can't tell a joke about a prize from a real scam.\n"
        "- It only knows English words from short text messages. Other languages, long emails and new scam "
        "wording will get weaker or no answers.\n"
        "- A score is a probability, not a verdict. Move the threshold in the sidebar to match how costly a "
        "missed spam or a wrongly flagged message is for you.\n"
        "- Check results against messages you've labelled yourself before relying on them."
    )
