"""Streamlit dashboard for a business user: route messages, see who may leave, plan a campaign.

Run: `streamlit run app/dashboard.py` (after `python -m bankcx train-all`).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bankcx import config  # noqa: E402
from bankcx.batch import InputError, route_queries, score_customers  # noqa: E402
from bankcx.churn import roi  # noqa: E402
from bankcx.paths import DATA_RAW, ROOT  # noqa: E402

st.set_page_config(page_title="Customer service ML - case study", layout="wide")


@st.cache_resource
def router():
    from bankcx.routing.baseline import load_service

    return load_service()


@st.cache_resource
def churn_model():
    from bankcx.churn.train import load_model

    return load_model()


@st.cache_data
def holdout_customers() -> pd.DataFrame:
    if (DATA_RAW / "bank_churn.arff").exists():
        from bankcx.churn.train import split
        from bankcx.data import load_churn

        _, test = split(load_churn(), config.load("churn"))
        test = test.reset_index(drop=True)
        test.insert(0, "customer_id", [f"H{i:04d}" for i in range(1, len(test) + 1)])
        return test
    return pd.read_csv(ROOT / "data" / "samples" / "customers_sample.csv")


st.title("Customer service ML - retail bank case study")
st.caption(
    "Portfolio project on public data (Banking77, CC BY 4.0; Churn for Bank Customers, CC0). "
    "Not connected to any real bank. Money figures use placeholder assumptions you can change below."
)

try:
    svc, model = router(), churn_model()
except FileNotFoundError:
    st.error("Models are not trained yet. Run `python -m bankcx train-all` first.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Route a message", "Customers at risk", "Plan a retention campaign"])

with tab1:
    st.subheader("Where should this message go?")
    st.write(f"Messages the model is less than **{svc.threshold:.0%}** sure about are sent to a person.")
    text = st.text_area("Customer message", "I ordered a new card two weeks ago and it still hasn't come")
    if st.button("Route", type="primary") and text.strip():
        r = svc.route([text.strip()])[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Send to", r["route_to"].replace("_", " "))
        c2.metric("Request type", r["intent"].replace("_", " "))
        c3.metric("Confidence", f"{r['confidence']:.0%}")
        if r["handoff_to_human"]:
            st.warning("Low confidence: a person should read this one. Best guesses below.")
        st.dataframe(pd.DataFrame(r["top_intents"]), hide_index=True)
    st.divider()
    up = st.file_uploader("Or route a CSV file with a `text` column", type="csv", key="q")
    if up is not None:
        try:
            out = route_queries(pd.read_csv(up), svc)
            st.write(f"{len(out)} messages, {int(out.handoff_to_human.sum())} for a person.")
            st.dataframe(out, hide_index=True)
            st.download_button("Download routed file", out.to_csv(index=False), "routed.csv")
        except InputError as e:
            st.error(str(e))

campaign_defaults = config.load("retention_campaign")
churn_cfg = config.load("churn")

with tab3:
    st.subheader("Campaign assumptions")
    st.write("Every number here is a placeholder. Replace it with your own figures.")
    c = dict(campaign_defaults)
    a, b, d = st.columns(3)
    c["budget"] = a.number_input("Budget", 0.0, 1e7, float(c["budget"]), step=1000.0)
    c["contact_cost"] = a.number_input("Cost per call", 0.0, 1000.0, float(c["contact_cost"]))
    c["offer_cost"] = b.number_input("Cost of the offer (if accepted)", 0.0, 5000.0, float(c["offer_cost"]))
    c["offer_acceptance_rate"] = b.slider("Share who accept the offer", 0.0, 1.0, float(c["offer_acceptance_rate"]))
    c["save_rate"] = d.slider("Share of would-be leavers we keep", 0.0, 1.0, float(c["save_rate"]))
    c["horizon_years"] = d.number_input("Years of value counted", 1, 10, int(c["horizon_years"]))
    with st.expander("Customer value formula"):
        c["base_annual_margin"] = st.number_input("Yearly margin per customer", 0.0, 5000.0, float(c["base_annual_margin"]))
        c["balance_margin_rate"] = st.number_input("Yearly margin on balance (share)", 0.0, 0.1, float(c["balance_margin_rate"]), format="%.4f")
        c["product_margin"] = st.number_input("Yearly margin per product", 0.0, 1000.0, float(c["product_margin"]))

with tab2:
    st.subheader("Who may leave, and why")
    up2 = st.file_uploader("Upload customers (CSV, same columns as data/samples/customers_sample.csv), "
                           "or use the 2,000 hold-out customers", type="csv", key="c")
    customers = pd.read_csv(up2) if up2 is not None else holdout_customers()
    try:
        scored = score_customers(customers.drop(columns=["Exited"], errors="ignore"), model, churn_cfg, c)
    except InputError as e:
        st.error(str(e))
        st.stop()
    k1, k2, k3 = st.columns(3)
    k1.metric("Customers", f"{len(scored):,}")
    k2.metric("High risk", f"{(scored.risk_band == 'high').sum():,}")
    k3.metric("Average churn probability", f"{scored.churn_probability.mean():.0%}")
    band = st.multiselect("Risk band", ["high", "medium", "low"], ["high", "medium"])
    cols = ["customer_id", "churn_probability", "risk_band", "top_reasons", "Age", "Geography", "Balance",
            "NumOfProducts", "IsActiveMember"]
    view = scored[scored.risk_band.isin(band)].sort_values("churn_probability", ascending=False)
    st.dataframe(view[[col for col in cols if col in view.columns]], hide_index=True)
    st.caption("Reasons are the three inputs that moved this customer's score most (SHAP values from the model). "
               "They explain the model, not the customer's real motives.")

with tab3:
    st.subheader("Recommended call list")
    plan = scored.sort_values("expected_net", ascending=False)
    sel = plan[plan.contact]
    cost = roi.contact_cost(c) * len(sel)
    m1, m2, m3 = st.columns(3)
    m1.metric("Customers to call", f"{len(sel):,}")
    m2.metric("Campaign cost", f"{c['currency']} {cost:,.0f}")
    m3.metric("Expected value kept, after cost", f"{c['currency']} {sel.expected_net.sum():,.0f}")
    st.caption("'Expected' uses the model's probabilities and the assumptions above; it is an estimate, not a promise.")
    budgets = np.linspace(0, max(c["budget"] * 2, 1000), 21)
    curve = []
    for bgt in budgets:
        pl = roi.plan(customers.drop(columns=["Exited"], errors="ignore"), model.predict_proba(customers), {**c, "budget": float(bgt)})
        curve.append({"budget": bgt, "expected net benefit": pl.loc[pl.contact, "expected_net"].sum()})
    st.line_chart(pd.DataFrame(curve).set_index("budget"))
    show = ["customer_id", "churn_probability", "customer_value", "expected_net", "top_reasons"]
    st.dataframe(sel[[col for col in show if col in sel.columns]], hide_index=True)
    st.download_button("Download call list", sel.to_csv(index=False), "call_list.csv")
