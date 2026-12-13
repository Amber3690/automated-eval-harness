import pandas as pd
import streamlit as st

from src.harness import load_benchmark_cases, run_evaluation_async
import asyncio

st.set_page_config(page_title="Automated Eval & Hallucination Gate Explorer", layout="wide")
st.title("Automated Eval & Hallucination Gate Explorer")

cases = load_benchmark_cases("data/golden_benchmark_50.jsonl")
creative_mode = st.checkbox("Simulate Creative/Speculative Pipeline (Regression Mode)", value=False)
thresh_pct = st.slider("Max Hallucination Threshold (%)", min_value=1, max_value=20, value=5)

report = asyncio.run(
    run_evaluation_async(
        cases=cases,
        creative_mode=creative_mode,
        hallucination_threshold=thresh_pct / 100.0,
    )
)

st.markdown(f"### Gate Status: **{'PR APPROVED' if report['passed'] else 'PR BLOCKED'}**")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Cases", report["total_cases"])
c2.metric("Mean Faithfulness", f"{report['mean_faithfulness']*100:.1f}%")
c3.metric("Hallucination Rate", f"{report['hallucination_rate']*100:.1f}%")
c4.metric("Safety Pass Rate", f"{report['safety_pass_rate']*100:.1f}%")

df = pd.DataFrame(report["results"])
st.dataframe(df, use_container_width=True)
