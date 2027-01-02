"""Visual styling for the Hybrid Search Engine Streamlit interface."""

import streamlit as st


def apply_styles():
    """Apply the light developer-workspace theme without changing app logic."""
    st.markdown(
        """
        <style>
        :root {
            --hse-ink: #10244b;
            --hse-muted: #64748b;
            --hse-blue: #1769ed;
            --hse-blue-soft: #e8f1ff;
            --hse-line: #dce6f4;
            --hse-bg: #f4f7fc;
        }

        .stApp {
            background:
                radial-gradient(circle at 88% 4%, rgba(210, 226, 255, .55), transparent 25%),
                #f5f8fd;
            color: var(--hse-ink);
        }

        [data-testid="stHeader"] {
            background: rgba(245, 248, 253, .88);
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #edf4ff 0%, #f7f9fd 100%);
            border-right: 1px solid #d9e5f5;
        }

        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1.2rem;
        }

        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #10244b;
            letter-spacing: -.02em;
        }

        [data-testid="stSidebar"] [data-testid="stMetric"] {
            background: rgba(255,255,255,.76);
            border: 1px solid #dce7f6;
            border-radius: 14px;
            padding: 12px 14px;
            box-shadow: 0 3px 12px rgba(31, 75, 135, .04);
        }

        [data-testid="stSidebar"] [data-testid="stFileUploader"] section {
            background: rgba(255,255,255,.8);
            border: 1px dashed #b8cce8;
            border-radius: 13px;
        }

        .block-container {
            max-width: 1500px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }

        .hse-hero {
            display: flex;
            align-items: center;
            gap: 22px;
            padding: 10px 4px 28px;
            margin-bottom: 12px;
            border-bottom: 1px solid #dce6f4;
        }

        .hse-hero-icon {
            width: 76px;
            height: 76px;
            flex: 0 0 76px;
            display: grid;
            place-items: center;
            border-radius: 22px;
            color: #1769ed;
            background: linear-gradient(145deg, #e5efff, #f5f8ff);
            border: 1px solid #d5e5ff;
            font-size: 58px;
            line-height: 1;
            font-weight: 700;
        }

        .hse-eyebrow {
            color: #6c7f9f;
            font-size: 11px;
            font-weight: 750;
            letter-spacing: .16em;
            margin-bottom: 4px;
        }

        .hse-hero h1 {
            color: #10244b;
            font-size: clamp(2rem, 3vw, 2.8rem);
            font-weight: 780;
            letter-spacing: -.045em;
            line-height: 1.12;
            margin: 0;
        }

        .hse-hero h1 span {
            color: #1769ed;
        }

        .hse-hero p {
            color: #64748b;
            font-size: 14px;
            margin: 8px 0 0;
        }

        .hse-status {
            margin-left: auto;
            white-space: nowrap;
            padding: 9px 15px;
            border: 1px solid #b9e8d5;
            border-radius: 999px;
            background: #ecfbf4;
            color: #176c4b;
            font-size: 12px;
            font-weight: 700;
        }

        .hse-status span {
            display: inline-block;
            width: 8px;
            height: 8px;
            margin-right: 7px;
            border-radius: 50%;
            background: #16a36a;
        }

        .hse-section-heading {
            display: flex;
            align-items: center;
            gap: 15px;
            margin: 18px 0 8px;
        }

        .hse-section-icon {
            display: grid;
            place-items: center;
            width: 54px;
            height: 54px;
            flex: 0 0 54px;
            border-radius: 17px;
            background: #e8f1ff;
            color: #1769ed;
            font-size: 37px;
            font-weight: 700;
        }

        .hse-section-heading h2 {
            color: #10244b;
            font-size: 1.42rem;
            font-weight: 760;
            letter-spacing: -.025em;
            margin: 0;
        }

        .hse-section-heading p {
            color: #64748b;
            font-size: 13px;
            margin: 3px 0 0;
        }

        .hse-rag-heading .hse-section-icon {
            color: #6846e8;
            background: #f0ebff;
        }

        div[data-testid="stTextInput"] input,
        div[data-testid="stSelectbox"] > div > div,
        div[data-testid="stNumberInput"] input {
            background: #fff;
            border: 1px solid #d5e0ef;
            border-radius: 10px;
            color: #14284c;
            min-height: 44px;
        }

        div[data-testid="stTextInput"] input:focus {
            border-color: #4d91f5;
            box-shadow: 0 0 0 3px rgba(23,105,237,.1);
        }

        div[data-testid="stButton"] button[kind="primary"] {
            background: linear-gradient(100deg, #1769ed, #347ff4);
            border: 1px solid #1769ed;
            border-radius: 10px;
            color: white;
            min-height: 43px;
            font-weight: 680;
            box-shadow: 0 4px 12px rgba(23,105,237,.15);
        }

        div[data-testid="stButton"] button[kind="primary"]:hover {
            border-color: #0d55ce;
            background: linear-gradient(100deg, #0d5bd8, #236fe8);
        }

        div[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
            background: #1769ed;
        }

        div[data-testid="stMetric"] {
            background: #fff;
            border: 1px solid #e0e8f3;
            border-radius: 13px;
            padding: 12px 14px;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-color: #dce6f4;
            border-radius: 15px;
            box-shadow: 0 4px 16px rgba(26, 61, 108, .045);
            background: rgba(255,255,255,.92);
        }

        [data-testid="stExpander"] {
            border-color: #dce6f4;
            border-radius: 11px;
            background: #fbfdff;
        }

        hr {
            border-color: #e0e8f3;
        }

        .hse-pipeline {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            margin: 24px 0 14px;
            padding: 16px 18px;
            border: 1px solid #dce6f4;
            border-radius: 15px;
            background: linear-gradient(110deg, #fff, #f7faff);
            box-shadow: 0 4px 16px rgba(26, 61, 108, .04);
        }

        .hse-pipeline-label {
            color: #1a3158;
            font-size: 13px;
            font-weight: 750;
            white-space: nowrap;
            margin-right: 4px;
        }

        .hse-stage {
            display: flex;
            align-items: center;
            gap: 9px;
            min-width: 0;
            padding: 9px 12px;
            border-radius: 11px;
            font-size: 12px;
            font-weight: 700;
            color: #183052;
        }

        .hse-stage b {
            font-size: 22px;
            line-height: 1;
        }

        .hse-stage small {
            display: block;
            margin-top: 2px;
            font-size: 10px;
            font-weight: 500;
            opacity: .78;
        }

        .hse-dense { background: #eaf3ff; border: 1px solid #c6ddff; color: #1769ed; }
        .hse-sparse { background: #e9faf3; border: 1px solid #c6efdf; color: #15956b; }
        .hse-rrf { background: #f2edff; border: 1px solid #ddd0ff; color: #7048df; }
        .hse-rerank { background: #fff3e8; border: 1px solid #ffdfc1; color: #dc791c; }

        .hse-arrow {
            color: #8ba0bf;
            font-size: 20px;
            font-weight: 700;
        }

        @media (max-width: 900px) {
            .hse-hero { align-items: flex-start; flex-wrap: wrap; gap: 14px; }
            .hse-status { margin-left: 0; }
            .hse-pipeline { flex-wrap: wrap; justify-content: flex-start; }
            .hse-pipeline-label { width: 100%; }
        }

        @media (max-width: 600px) {
            .hse-hero-icon { width: 54px; height: 54px; flex-basis: 54px; font-size: 40px; }
            .hse-hero h1 { font-size: 1.8rem; }
            .hse-section-heading h2 { font-size: 1.15rem; }
            .hse-stage { flex: 1 1 42%; }
            .hse-arrow { display: none; }
        }
        </style>
        """,
        unsafe_allow_html=True
    )
