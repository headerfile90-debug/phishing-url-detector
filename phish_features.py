"""Shared code for the phishing URL detector (used by the notebook AND the Streamlit app).

The model judges the DOMAIN only (host, with 'www.' removed). Paths, queries and the
http/https scheme are ignored on purpose: in the PhiUSIIL dataset they act as shortcuts
(every legitimate URL is a bare 'www.' homepage), so a model that uses them looks great
on the test set but fails on real URLs.
"""
import re
import math
from collections import Counter
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from scipy import sparse

SHORTENERS = {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
              "rebrand.ly", "cutt.ly", "shorturl.at", "tiny.cc", "rb.gy"}
KEYWORDS = ["login", "verify", "secure", "account", "update", "bank", "confirm", "signin",
            "password", "free", "bonus", "wallet", "support", "claim", "reward", "billing"]
BRANDS = ["paypal", "amazon", "apple", "google", "microsoft", "facebook", "netflix", "ebay",
          "instagram", "whatsapp", "dhl", "fedex", "steam", "binance", "coinbase", "bank"]
COMMON_TLDS = {"com", "org", "net", "edu", "gov"}
RISKY_TLDS = {"xyz", "top", "tk", "ml", "ga", "cf", "gq", "icu", "club", "online", "site",
              "buzz", "work", "click", "live", "monster", "cyou", "rest", "fit"}
SECOND_LEVEL = {"co", "com", "org", "net", "gov", "ac", "edu"}


def entropy(s):
    """Shannon entropy: higher = more random-looking."""
    if not s:
        return 0.0
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in Counter(s).values())


def _parse(url):
    url = str(url).strip()
    try:
        return urlparse(url if "//" in url else "http://" + url)
    except ValueError:
        return urlparse("")


def get_host(url):
    """Lower-case host without port and without a leading 'www.'."""
    h = _parse(url).netloc.lower()
    h = re.sub(r":\d+$", "", h)
    return h[4:] if h.startswith("www.") else h


def host_features(h):
    h = h.lower()
    labels = [l for l in h.split(".") if l]
    tld = labels[-1] if len(labels) > 1 else ""
    if len(labels) >= 3 and len(tld) == 2 and labels[-2] in SECOND_LEVEL:
        sld = labels[-3]
    elif len(labels) >= 2:
        sld = labels[-2]
    else:
        sld = labels[0] if labels else ""
    letters = sum(c.isalpha() for c in h)
    vowels = sum(c in "aeiou" for c in h)
    has_ip = bool(re.search(r"\d+\.\d+\.\d+\.\d+", h))
    brand_hit = any(b in h for b in BRANDS)
    return {
        "host_length": len(h),
        "n_dots": h.count("."),
        "n_labels": len(labels),
        "n_subdomains": max(len(labels) - 2, 0),
        "n_hyphens": h.count("-"),
        "n_digits": sum(c.isdigit() for c in h),
        "digit_ratio": sum(c.isdigit() for c in h) / max(len(h), 1),
        "has_ip": int(has_ip),
        "has_at": int("@" in h),
        "has_punycode": int("xn--" in h),
        "host_entropy": entropy(h),
        "sld_length": len(sld),
        "sld_entropy": entropy(sld),
        "sld_hyphens": sld.count("-"),
        "sld_digits": sum(c.isdigit() for c in sld),
        "longest_label": max((len(l) for l in labels), default=0),
        "tld_length": len(tld),
        "tld_common": int(tld in COMMON_TLDS),
        "tld_risky": int(tld in RISKY_TLDS),
        "vowel_ratio": vowels / max(letters, 1),
        "max_consonant_run": max((len(m) for m in re.findall(r"[bcdfghjklmnpqrstvwxyz]+", h)), default=0),
        "max_digit_run": max((len(m) for m in re.findall(r"\d+", h)), default=0),
        "keyword_count": sum(k in h for k in KEYWORDS),
        "brand_in_host": int(brand_hit),
        "brand_mismatch": int(brand_hit and not any(sld == b for b in BRANDS)),
        "is_shortener": int(h in SHORTENERS),
    }


FEATURE_COLUMNS = list(host_features("example.com").keys())


def feature_frame(hosts):
    return pd.DataFrame([host_features(h) for h in hosts], columns=FEATURE_COLUMNS)


def make_matrix(hosts, tfidf):
    """Sparse matrix = [character n-gram TF-IDF | handcrafted host features]."""
    hosts = list(hosts)
    F = sparse.csr_matrix(feature_frame(hosts).values.astype(float))
    return sparse.hstack([tfidf.transform(hosts), F]).tocsr()


def red_flags(url):
    """Simple human-readable warning signs. Shown for explanation only; the model itself
    looks at the domain, not at these rules."""
    u = str(url).strip()
    p = _parse(u)
    h = get_host(u)
    labels = [l for l in h.split(".") if l]
    tld = labels[-1] if len(labels) > 1 else ""
    flags = []
    if u.lower().startswith("http://"):
        flags.append("Uses plain HTTP instead of HTTPS")
    if re.search(r"\d+\.\d+\.\d+\.\d+", h):
        flags.append("Uses an IP address instead of a domain name")
    if "@" in u:
        flags.append("Contains an '@' symbol (can hide the real destination)")
    if h in SHORTENERS:
        flags.append("Link shortener (real destination is hidden)")
    if "xn--" in h:
        flags.append("Punycode domain (may imitate look-alike characters)")
    if tld in RISKY_TLDS:
        flags.append(f"Domain ending '.{tld}' is common in phishing")
    if h.count("-") >= 2:
        flags.append("Many hyphens in the domain")
    if len(labels) >= 4:
        flags.append("Many subdomains")
    if host_features(h)["brand_mismatch"]:
        flags.append("Contains a well-known brand name but is not that brand's domain")
    if sum(k in u.lower() for k in KEYWORDS) >= 2:
        flags.append("Several sensitive words (login, verify, secure, ...)")
    if len(u) > 75:
        flags.append("Very long URL")
    return flags


# ---------------------------------------------------------------------------
# Extra rules layered on top of the model (hybrid system)
# ---------------------------------------------------------------------------
POPULAR = ["google.com", "youtube.com", "facebook.com", "amazon.com", "apple.com", "microsoft.com",
           "paypal.com", "netflix.com", "instagram.com", "twitter.com", "linkedin.com", "whatsapp.com",
           "ebay.com", "dropbox.com", "github.com", "yahoo.com", "outlook.com", "office.com", "adobe.com",
           "spotify.com", "wikipedia.org", "binance.com", "coinbase.com", "dhl.com", "fedex.com",
           "icloud.com", "zoom.us", "telegram.org", "tiktok.com", "walmart.com", "chase.com",
           "wellsfargo.com", "bankofamerica.com", "hbl.com", "daraz.pk"]
POPULAR_SET = set(POPULAR)
_T_L = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s"})
_T_I = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s"})


def registered_domain(host):
    """Returns (name, registered_domain), e.g. 'mail.google.co.uk' -> ('google', 'google.co.uk')."""
    labels = [l for l in host.split(".") if l]
    if len(labels) < 2:
        return host, host
    if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in SECOND_LEVEL:
        return labels[-3], ".".join(labels[-3:])
    return labels[-2], ".".join(labels[-2:])


def _lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def lookalike_of(host):
    """Popular domain this host imitates (typosquatting / homoglyphs), or None."""
    sld, reg = registered_domain(host)
    if reg in POPULAR_SET:
        return None
    tld = reg.split(".")[-1]
    n1 = sld.replace("rn", "m").replace("vv", "w")
    variants = {n1.translate(_T_L), n1.translate(_T_I)}
    for pop in POPULAR:
        name = pop.split(".")[0]
        if sld == name:
            if tld in RISKY_TLDS:
                return pop
            continue
        if name in variants:
            return pop
        if len(name) >= 6 and abs(len(sld) - len(name)) <= 1 and _lev(sld, name) == 1:
            return pop
    return None


def embedded_brand(host):
    """e.g. 'paypal.com.account-check.xyz' hides 'paypal.com' inside a longer domain."""
    for pop in POPULAR:
        if re.search(r"(^|[.\-])" + re.escape(pop) + r"[.\-]", host):
            return pop
    return None


def rule_checks(host):
    """Rules that can flag a URL on their own. Returns a list of explanations."""
    hits = []
    if re.search(r"(^|@)(\d{1,3}\.){3}\d{1,3}$", host):
        hits.append("The address is a raw IP number, not a domain name")
    if "@" in host:
        hits.append("An '@' hides the real destination (text before '@' is ignored by browsers)")
    pop = lookalike_of(host)
    if pop:
        hits.append(f"Look-alike of the well-known site {pop} (possible typosquatting)")
    pop = embedded_brand(host)
    if pop:
        hits.append(f"Contains '{pop}' inside a longer, different domain")
    return hits


def predict_url(url, art, threshold=None, use_rules=True):
    thr = art["threshold"] if threshold is None else threshold
    host = get_host(url)
    if not host or ("." not in host):
        return {"error": "That doesn't look like a valid URL. Try something like https://example.com"}
    X = make_matrix([host], art["tfidf"])
    prob = float(art["model"].predict_proba(X)[0, 1])
    hits = rule_checks(host) if use_rules else []
    model_flag = prob >= thr
    return {"host": host, "probability": prob, "threshold": thr,
            "model_flag": model_flag, "rule_hits": hits,
            "is_phishing": model_flag or bool(hits),
            "flags": red_flags(url), "features": host_features(host)}


def predict_many(urls, art, threshold=None, use_rules=True):
    thr = art["threshold"] if threshold is None else threshold
    urls = [str(u) for u in urls]
    hosts = [get_host(u) for u in urls]
    X = make_matrix(hosts, art["tfidf"])
    prob = art["model"].predict_proba(X)[:, 1]
    rules = [bool(rule_checks(h)) if (use_rules and h) else False for h in hosts]
    model_flag = prob >= thr
    out = pd.DataFrame({"url": urls, "domain_checked": hosts, "phishing_score": np.round(prob, 4)})
    out["flagged_by"] = np.select([model_flag & np.array(rules), model_flag, np.array(rules)],
                                  ["model + rules", "model", "rules"], "")
    out["verdict"] = np.where(model_flag | np.array(rules), "PHISHING", "LEGITIMATE")
    out.loc[out["domain_checked"] == "", ["verdict", "flagged_by"]] = ["INVALID", ""]
    return out
