import joblib
import pandas as pd
import streamlit as st

import phish_features as pf

st.set_page_config(page_title="Phishing URL Detector", page_icon="🛡️", layout="centered")


@st.cache_resource
def load_artifacts():
    return joblib.load("artifacts.pkl")


art = load_artifacts()
m = art["metrics"]

EXAMPLES = {
    "google.com": "https://www.google.com",
    "github.com": "https://github.com/login",
    "fake PayPal": "http://paypal-secure-login.verify-account.xyz/update",
    "goggle.com": "http://goggle.com",
}

st.session_state.setdefault("url", "")
st.session_state.setdefault("history", [])


def set_example(u):
    st.session_state["url"] = u


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("⚙️ Settings")
    threshold = st.slider("Decision threshold", 0.10, 0.90, float(art["threshold"]), 0.05,
                          help="Lower = catches more phishing but raises more false alarms.")
    use_rules = st.toggle("Use extra rules", value=True,
                          help="Look-alike domains, raw IP addresses, '@' tricks, brand names hidden "
                               "inside longer domains. Turn off to see the machine-learning model alone.")
    st.divider()
    st.subheader("Model quality")
    st.caption(f"Held-out test set, {art['n_train']:,} training domains")
    c1, c2 = st.columns(2)
    c1.metric("Precision", f"{m['precision']:.2f}")
    c2.metric("Recall", f"{m['recall']:.2f}")
    c1.metric("F1", f"{m['f1']:.2f}")
    c2.metric("Accuracy", f"{m['accuracy']:.2f}")

# ---------------- header ----------------
st.title("🛡️ Phishing URL Detector")
st.caption("Paste a link and find out how likely it is to be a phishing site. "
           "The link is analysed as text. It is never opened.")

tab1, tab2, tab3 = st.tabs(["🔍 Check a URL", "📄 Check many URLs", "ℹ️ How it works"])

# ---------------- tab 1 ----------------
with tab1:
    st.text_input("URL", key="url", placeholder="https://example.com/login")
    st.write("Try an example:")
    cols = st.columns(len(EXAMPLES))
    for col, (label, u) in zip(cols, EXAMPLES.items()):
        col.button(label, on_click=set_example, args=(u,), width="stretch")

    url = st.session_state["url"].strip()
    if url:
        res = pf.predict_url(url, art, threshold, use_rules)
        if "error" in res:
            st.warning(res["error"])
        else:
            prob = res["probability"]
            if res["is_phishing"]:
                st.error("⚠️ **Likely PHISHING**")
            else:
                st.success("✅ **Looks legitimate**")
            st.progress(min(max(prob, 0.0), 1.0))
            c1, c2, c3 = st.columns(3)
            c1.metric("Model score", f"{prob:.1%}")
            c2.metric("Threshold", f"{res['threshold']:.0%}")
            c3.metric("Domain checked", res["host"])

            st.subheader("Why")
            reasons = []
            if res["model_flag"]:
                reasons.append(f"The model scores this domain {prob:.0%} phishing, above your {res['threshold']:.0%} threshold.")
            reasons += [f"**Rule:** {r}" for r in res["rule_hits"]]
            if reasons:
                for r in reasons:
                    st.markdown(f"- {r}")
            else:
                st.markdown(f"- The model scores this domain {prob:.0%} phishing, below your threshold, "
                            "and no rule fired.")

            if res["flags"]:
                st.markdown("**Other warning signs in the URL**")
                for f in res["flags"]:
                    st.markdown(f"- {f}")
            with st.expander("Features the model computed"):
                st.dataframe(pd.DataFrame(res["features"], index=["value"]).T.round(3))
            st.info("A low score is not a guarantee of safety. This tool only analyses the domain "
                    "and can be wrong. Be careful with links you did not expect.")

            hist = st.session_state["history"]
            if not hist or hist[-1]["URL"] != url:
                hist.append({"URL": url, "Verdict": "PHISHING" if res["is_phishing"] else "LEGITIMATE",
                             "Score": round(prob, 3)})
                del hist[:-15]

    if st.session_state["history"]:
        with st.expander(f"History ({len(st.session_state['history'])} checks)"):
            st.dataframe(pd.DataFrame(st.session_state["history"][::-1]), width="stretch",
                         hide_index=True)
            if st.button("Clear history"):
                st.session_state["history"] = []
                st.rerun()

# ---------------- tab 2 ----------------
with tab2:
    up = st.file_uploader("Upload a CSV file with a column of URLs", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        guess = [c for c in data.columns if c.lower() in ("url", "urls", "link")]
        col = st.selectbox("URL column", data.columns,
                           index=list(data.columns).index(guess[0]) if guess else 0)
        data = data.dropna(subset=[col]).head(5000)
        out = pf.predict_many(data[col], art, threshold, use_rules)
        n_bad = int((out["verdict"] == "PHISHING").sum())
        st.write(f"Checked **{len(out):,}** URLs (max 5,000). Flagged as phishing: **{n_bad:,}**.")
        st.dataframe(out, width="stretch")
        st.download_button("Download results (CSV)", out.to_csv(index=False).encode(),
                           "phishing_results.csv", "text/csv")

# ---------------- tab 3 ----------------
with tab3:
    st.markdown(f"""
**What it does.** It reads only the *text* of a URL and estimates whether the website is phishing.

**How it decides**
1. The domain is extracted (`www.`, the path, the query and http/https are ignored on purpose, because in
   the training data they were shortcuts that made scores look better than they really were).
2. About {len(art['columns'])} features are computed (length, hyphens, digits, entropy, risky endings,
   brand names, ...) and combined with character patterns learned from the domain text.
3. An XGBoost model gives a phishing score. If it is above the threshold, the URL is flagged.
4. **Extra rules** can also flag a URL: look-alike spellings of popular sites (`goggle.com`),
   raw IP addresses, `@` tricks, and brand names hidden in longer domains.

**Limitations**
- It cannot see the web page, the domain's age, or reputation lists.
- Look-alike detection only covers a short list of popular brands.
- The training data is a snapshot in time, and phishing tactics change.
- It is a study project, not a security product. Don't rely on it alone.
""")
