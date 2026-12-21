import pickle
import streamlit as st
import matplotlib.pyplot as plt

from src.train_local_pure import (
    MODEL_OUT,
    apply_tfidf,
    extract_meta_features,
    extract_text_features,
    predict_proba_dual,
)

MODEL_PATH = MODEL_OUT

st.set_page_config(
    page_title="Fake Review Detector | Combined 61k NLP",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }
    .block-container { padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1240px; }
    .hero-container {
        background: radial-gradient(120% 120% at 50% 0%, #1e293b 0%, #090d16 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 22px;
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
    }
    .hero-title {
        font-size: 22px;
        font-weight: 800;
        background: linear-gradient(135deg, #ffffff 0%, #cbd5e1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 4px;
    }
    .hero-subtitle { color: #94a3b8; font-size: 13.5px; margin: 0; }
    .glass-card {
        background: #0f172a;
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 14px;
        padding: 20px 22px;
        margin-bottom: 18px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }
    .badge-fake {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(185, 28, 28, 0.05) 100%);
        border: 1.5px solid #ef4444;
        color: #f87171;
        border-radius: 12px;
        padding: 16px 20px;
        font-size: 19px;
        font-weight: 800;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .badge-real {
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.15) 0%, rgba(21, 128, 61, 0.05) 100%);
        border: 1.5px solid #22c55e;
        color: #4ade80;
        border-radius: 12px;
        padding: 16px 20px;
        font-size: 19px;
        font-weight: 800;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .stat-box {
        background: #111827;
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 14px 18px;
        text-align: center;
    }
    .stat-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: #94a3b8; font-weight: 600; }
    .stat-num { font-size: 24px; font-weight: 800; color: #38bdf8; margin-top: 4px; }
    .stat-sub { font-size: 11px; color: #64748b; margin-top: 2px; }
    .chip-genuine {
        display: inline-block;
        background: rgba(34, 197, 94, 0.12);
        border: 1px solid rgba(34, 197, 94, 0.35);
        color: #4ade80;
        padding: 5px 12px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 600;
        margin: 4px;
    }
    .chip-fake {
        display: inline-block;
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid rgba(239, 68, 68, 0.35);
        color: #f87171;
        padding: 5px 12px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 600;
        margin: 4px;
    }
    .reason-card {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.04);
        border-left: 4px solid #38bdf8;
        padding: 13px 18px;
        border-radius: 0 10px 10px 0;
        color: #e2e8f0;
        font-size: 14px;
        line-height: 1.55;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

CATEGORIES = [
    "Home_and_Kitchen_5",
    "Electronics_5",
    "Clothing_Shoes_and_Jewelry_5",
    "Books_5",
    "Kindle_Store_5",
    "Pet_Supplies_5",
    "Sports_and_Outdoors_5",
    "Tools_and_Home_Improvement_5",
    "Toys_and_Games_5",
    "Movies_and_TV_5",
    "PC",
    "Wireless",
    "Kitchen",
    "Apparel",
    "Beauty",
    "Baby",
    "Home",
    "Sports",
    "Outdoors",
]

@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

try:
    model = load_model()
    artifacts_ready = True
except Exception as e:
    artifacts_ready = False
    st.error(f"⚠️ Model artifact not found at `{MODEL_PATH}`: {e}")

def compute_text_stats(text: str):
    words = text.split()
    char_len = len(text)
    word_len = len(words)
    lex_div = len(set(words)) / (word_len + 1e-6) if word_len > 0 else 0
    avg_w_len = char_len / (word_len + 1e-6) if word_len > 0 else 0
    excl_count = text.count('!')
    return {
        'char_count': char_len, 'word_count': word_len,
        'lex_div': lex_div, 'avg_word_len': avg_w_len,
        'exclamations': excl_count
    }

def explain_active_head(bundle: dict, text: str, category: str, verified: str, rating: str, top_k: int = 6):
    if verified in ("Y", "N"):
        head = bundle["meta_head"]
        tf, extra = extract_meta_features(text, category, verified, rating)
        active_name = "Metadata + Text Head (Amazon-tuned)"
    else:
        head = bundle["text_head"]
        tf, extra = extract_text_features(text, category)
        active_name = "Text + Char N-Gram Head (Kaggle-tuned)"

    feats = apply_tfidf(tf, extra, head["idf"])
    w_lr = head["lr"]["weights"]
    w_pa = head["pa"]["weights"]

    contribs = []
    for k, v in feats.items():
        if k.startswith(("w:", "b:", "t:")):
            score = (0.65 * w_lr.get(k, 0.0) + 0.35 * w_pa.get(k, 0.0)) * v
            label = k[2:].replace("_", " ")
            contribs.append((label, score))

    genuine = sorted([c for c in contribs if c[1] < 0], key=lambda x: x[1])[:top_k]
    fake = sorted([c for c in contribs if c[1] > 0], key=lambda x: -x[1])[:top_k]
    return genuine, fake, active_name

# ================= HERO HEADER =================
st.markdown("""
<div class="hero-container">
    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px;">
        <div>
            <div class="hero-title">
                An NLP Driven Machine Learning Approach for Detecting Fake Product Reviews in E-Commerce
            </div>
            <p class="hero-subtitle">Dual-Head Pure-Python TF-IDF Ensemble (AdaGrad Logistic + PA-SVM)</p>
        </div>
        <div style="display: flex; gap: 14px;">
            <div style="text-align: right; border-right: 1px solid rgba(255,255,255,0.1); padding-right: 14px;">
                <div style="font-size: 11px; color: #94a3b8; text-transform: uppercase;">Overall Acc</div>
                <div style="font-size: 18px; font-weight: 800; color: #38bdf8;">91.11%</div>
            </div>
            <div style="text-align: right; border-right: 1px solid rgba(255,255,255,0.1); padding-right: 14px;">
                <div style="font-size: 11px; color: #94a3b8; text-transform: uppercase;">Kaggle / Amazon</div>
                <div style="font-size: 18px; font-weight: 800; color: #38bdf8;">96% / 82%</div>
            </div>
            <div style="text-align: right;">
                <div style="font-size: 11px; color: #94a3b8; text-transform: uppercase;">Corpus Size</div>
                <div style="font-size: 18px; font-weight: 800; color: #38bdf8;">61,432</div>
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

if 'review_content' not in st.session_state:
    st.session_state['review_content'] = ""
if 'category_choice' not in st.session_state:
    st.session_state['category_choice'] = "Home_and_Kitchen_5"
if 'vp_choice' not in st.session_state:
    st.session_state['vp_choice'] = "U"
if 'rating_choice' not in st.session_state:
    st.session_state['rating_choice'] = "U"

st.write("##### Quick Test Demos:")
p_col1, p_col2, p_col3 = st.columns([1.5, 1.5, 3])

if p_col1.button("📋 Load Fake Sample", use_container_width=True):
    st.session_state['review_content'] = (
        "This item is a great product and I love it very much. The product is very good "
        "and works great for the price. I have used this product many times and this product "
        "is very good quality. I would definitely recommend this product to anyone who wants "
        "a great product. Great product, great quality, love it!"
    )
    st.session_state['category_choice'] = "Home_and_Kitchen_5"
    st.session_state['vp_choice'] = "N"
    st.session_state['rating_choice'] = "5"
    st.rerun()

if p_col2.button("📋 Load Genuine Sample", use_container_width=True):
    st.session_state['review_content'] = (
        "I purchased this knife block last November after my old set rusted. The blades are "
        "perfectly balanced, though the bread knife takes extra effort to slide into the bottom slot. "
        "Overall solid purchase after 6 months of daily use!"
    )
    st.session_state['category_choice'] = "Home_and_Kitchen_5"
    st.session_state['vp_choice'] = "Y"
    st.session_state['rating_choice'] = "4"
    st.rerun()

if p_col3.button("🔄 Clear", use_container_width=True):
    st.session_state['review_content'] = ""
    st.session_state['vp_choice'] = "U"
    st.session_state['rating_choice'] = "U"
    st.rerun()

input_col1, input_col2 = st.columns([1.1, 2.4], gap="medium")

with input_col1:
    selected_category = st.selectbox(
        "Product Category:",
        CATEGORIES,
        index=CATEGORIES.index(st.session_state['category_choice']) if st.session_state['category_choice'] in CATEGORIES else 0
    )
    m_c1, m_c2 = st.columns(2)
    vp_options = ["U", "Y", "N"]
    vp_labels = {"U": "Unknown", "Y": "Yes (Y)", "N": "No (N)"}
    selected_vp = m_c1.selectbox(
        "Verified Purchase:",
        vp_options,
        index=vp_options.index(st.session_state['vp_choice']),
        format_func=lambda x: vp_labels[x]
    )
    rating_options = ["U", "5", "4", "3", "2", "1"]
    selected_rating = m_c2.selectbox(
        "Star Rating:",
        rating_options,
        index=rating_options.index(st.session_state['rating_choice']),
        format_func=lambda x: "Unknown" if x == "U" else f"{x} ★"
    )

with input_col2:
    user_input = st.text_area(
        "Review Text to Audit:",
        value=st.session_state['review_content'],
        height=135,
        placeholder="Type or paste any e-commerce product review to analyze..."
    )

analyze_btn = st.button("🚀 Run Comprehensive Audit", type="primary", use_container_width=True)

if analyze_btn:
    if not user_input.strip():
        st.warning("⚠️ Please enter review text before submitting.")
    elif not artifacts_ready:
        st.error("Model artifact missing. Run `python run.py` first.")
    else:
        prob_fake = predict_proba_dual(
            model,
            text=user_input,
            category=selected_category,
            verified=selected_vp,
            rating=selected_rating,
        ) * 100.0
        prob_real = 100.0 - prob_fake
        is_fake = prob_fake >= 50.0
        conf = prob_fake if is_fake else prob_real
        stats = compute_text_stats(user_input)
        genuine_tokens, fake_tokens, active_head = explain_active_head(
            model, user_input, selected_category, selected_vp, selected_rating
        )

        st.markdown("<br>", unsafe_allow_html=True)
        row1_left, row1_right = st.columns([1.1, 1.9], gap="medium")

        with row1_left:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("<div style='font-size: 13px; color: #94a3b8; font-weight: 600; text-transform: uppercase; margin-bottom: 12px;'>Audit Verdict</div>", unsafe_allow_html=True)
            if is_fake:
                st.markdown("""
                <div class='badge-fake'>
                    <span style='font-size: 26px;'>🚨</span>
                    <div>
                        <div style='font-size: 17px; line-height: 1.2;'>DECEPTIVE REVIEW</div>
                        <div style='font-size: 12px; font-weight: 500; opacity: 0.85;'>Fake / Computer Generated</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class='badge-real'>
                    <span style='font-size: 26px;'>✅</span>
                    <div>
                        <div style='font-size: 17px; line-height: 1.2;'>AUTHENTIC REVIEW</div>
                        <div style='font-size: 12px; font-weight: 500; opacity: 0.85;'>Genuine Human Buyer</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown(f"""
            <div style='margin-top: 18px; display: flex; justify-content: space-between;'>
                <span style='color: #94a3b8;'>Category:</span>
                <span style='font-weight: 700; color: #38bdf8;'>{selected_category.replace('_5', '')}</span>
            </div>
            <div style='margin-top: 6px; display: flex; justify-content: space-between;'>
                <span style='color: #94a3b8;'>Verified / Rating:</span>
                <span style='font-weight: 700; color: white;'>{vp_labels[selected_vp]} / {'N/A' if selected_rating == 'U' else selected_rating + '★'}</span>
            </div>
            <div style='margin-top: 6px; display: flex; justify-content: space-between;'>
                <span style='color: #94a3b8;'>Active Head:</span>
                <span style='font-weight: 600; color: #cbd5e1; font-size: 12px;'>{active_head}</span>
            </div>
            <div style='margin-top: 6px; display: flex; justify-content: space-between;'>
                <span style='color: #94a3b8;'>Model Confidence:</span>
                <span style='font-weight: 700; color: white;'>{conf:.2f}%</span>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with row1_right:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("<div style='font-size: 13px; color: #94a3b8; font-weight: 600; text-transform: uppercase; margin-bottom: 8px;'>Class Probability Distribution</div>", unsafe_allow_html=True)
            fig_p, ax_p = plt.subplots(figsize=(7.5, 2.3))
            fig_p.patch.set_facecolor('#0f172a')
            ax_p.set_facecolor('#0f172a')
            y_pos = [0, 1]
            ax_p.barh(y_pos, [100, 100], color='#1e293b', height=0.42)
            bars = ax_p.barh(y_pos, [prob_fake, prob_real], color=['#ef4444', '#22c55e'], height=0.42)
            ax_p.set_xlim(0, 110)
            ax_p.set_yticks(y_pos)
            ax_p.set_yticklabels(['Fake', 'Genuine'], color='#e2e8f0', fontweight='bold', fontsize=11)
            ax_p.set_xlabel('Probability Score (%)', color='#64748b', fontsize=9)
            ax_p.grid(axis='x', linestyle='--', alpha=0.15)
            for s in ax_p.spines.values():
                s.set_visible(False)
            for bar, val in zip(bars, [prob_fake, prob_real]):
                ax_p.text(val + 2, bar.get_y() + bar.get_height()/2, f"{val:.1f}%", va='center', color='white', fontweight='bold', fontsize=11)
            plt.tight_layout()
            st.pyplot(fig_p)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div style='font-size: 13px; font-weight: 700; color: #94a3b8; text-transform: uppercase; margin: 16px 0 10px 0;'>Linguistic Feature Extraction</div>", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(f"<div class='stat-box'><div class='stat-label'>Word Count</div><div class='stat-num'>{stats['word_count']}</div><div class='stat-sub'>Total tokens</div></div>", unsafe_allow_html=True)
        m2.markdown(f"<div class='stat-box'><div class='stat-label'>Lexical Variety</div><div class='stat-num'>{stats['lex_div']:.2f}</div><div class='stat-sub'>Unique / Total</div></div>", unsafe_allow_html=True)
        m3.markdown(f"<div class='stat-box'><div class='stat-label'>Avg Word Length</div><div class='stat-num'>{stats['avg_word_len']:.1f}</div><div class='stat-sub'>Chars per word</div></div>", unsafe_allow_html=True)
        m4.markdown(f"<div class='stat-box'><div class='stat-label'>Exclamations</div><div class='stat-num'>{stats['exclamations']}</div><div class='stat-sub'>Punctuation count</div></div>", unsafe_allow_html=True)

        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<div style='font-size: 13px; font-weight: 700; color: #94a3b8; text-transform: uppercase; margin-bottom: 14px;'>Token-Level Attribution (Top Words & Bigrams)</div>", unsafe_allow_html=True)
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            st.markdown("<div style='font-size: 13px; font-weight: 700; color: #4ade80; margin-bottom: 8px;'>🟢 Genuine Signal Terms:</div>", unsafe_allow_html=True)
            if genuine_tokens:
                st.markdown("".join(f"<span class='chip-genuine'>{w}</span>" for w, _ in genuine_tokens), unsafe_allow_html=True)
            else:
                st.caption("No strong genuine terms detected.")
        with t_col2:
            st.markdown("<div style='font-size: 13px; font-weight: 700; color: #f87171; margin-bottom: 8px;'>🔴 Fake / Deceptive Signal Terms:</div>", unsafe_allow_html=True)
            if fake_tokens:
                st.markdown("".join(f"<span class='chip-fake'>{w}</span>" for w, _ in fake_tokens), unsafe_allow_html=True)
            else:
                st.caption("No strong fake terms detected.")
        st.markdown("</div>", unsafe_allow_html=True)