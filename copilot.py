"""copilot.py -- End-to-end Retention Copilot combining SQLite, ML scoring, segments, and RAG."""
import json
import os
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

import mock_llm
from features import ALL_FEATURES, build_feature_table
from llm_client import STATS, call_llm, reset_stats
from part_d_rag import build_policy_collection, retrieve

os.makedirs("outputs", exist_ok=True)

VALID_POLICY_FILES = {
    "recharge_and_refund_policy.txt",
    "plan_change_policy.txt",
    "retention_offers_policy.txt",
    "technical_support_policy.txt",
    "cancellation_policy.txt",
}


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def derive_risk_band(prob):
    """Map churn probability to High (>=0.40), Medium (>=0.20), or Low (<0.20)."""
    if prob >= 0.40:
        return "High"
    if prob >= 0.20:
        return "Medium"
    return "Low"


def build_brief(
    subscriber_id,
    conn,
    churn_model,
    priority_df,
    segments_df,
    policy_collection,
    parser,
    prompt_template,
):
    """Generate and validate a retention brief for a single subscriber."""
    # (i) Read tenure_months and n_failed_6m from SQLite with SQL, plus full tables for feature row
    sql_stats = pd.read_sql_query(
        """
        SELECT
            s.subscriber_id,
            s.tenure_months,
            COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0) AS n_failed_6m
        FROM subscribers s
        LEFT JOIN recharges r
            ON s.subscriber_id = r.subscriber_id
            AND r.recharge_date <= '2026-03-31'
        WHERE s.subscriber_id = ?
        GROUP BY s.subscriber_id, s.tenure_months
        """,
        conn,
        params=(subscriber_id,),
    )
    tenure_months = int(sql_stats.loc[0, "tenure_months"])
    n_failed_6m = int(sql_stats.loc[0, "n_failed_6m"])

    # Build full feature row using shared features.py helper (with None -> np.nan)
    sub_row = pd.read_sql_query(
        "SELECT * FROM subscribers WHERE subscriber_id = ?",
        conn,
        params=(subscriber_id,),
    )
    rech_rows = pd.read_sql_query(
        "SELECT * FROM recharges WHERE subscriber_id = ?",
        conn,
        params=(subscriber_id,),
    )
    feat_row = build_feature_table(sub_row, rech_rows).replace({None: np.nan})

    # (ii) Read stored probability and re-score with outputs/churn_model.joblib (must agree to 4 decimals)
    stored_prob = float(
        priority_df.loc[priority_df["subscriber_id"] == subscriber_id, "churn_probability"].iloc[0]
    )
    rescored_prob = float(churn_model.predict_proba(feat_row[ALL_FEATURES])[:, 1][0])
    assert round(stored_prob, 4) == round(rescored_prob, 4), (
        f"Probability mismatch for {subscriber_id}: stored={stored_prob}, rescored={rescored_prob}"
    )

    risk_band = derive_risk_band(rescored_prob)

    # (iii) Read segment name from outputs/segments.csv
    segment_name = str(
        segments_df.loc[segments_df["subscriber_id"] == subscriber_id, "segment_name"].iloc[0]
    )

    # (iv) Retrieve top 3 policy chunks
    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed_6m} failed recharges"
    )
    hits = retrieve(policy_collection, query, k=3)
    ctx_blocks = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)

    # (v) Format prompt with integer tenure_months and failed_recharges_6m
    facts_block = (
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed_6m}\n"
        f"segment: {segment_name}"
    )
    user_content = f"FACTS:\n{facts_block}\n\nPOLICY CONTEXT:\n{ctx_blocks}"

    lc_msgs = prompt_template.format_messages(user_content=user_content)
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    messages = [{"role": role_map[m.type], "content": m.content} for m in lc_msgs]

    # (vi) Parse with Pydantic + consistency checks + up to 2 retries
    brief_obj = None
    attempts = 0
    for attempt in range(1, 4):
        attempts = attempt
        raw_reply = call_llm(messages)
        try:
            candidate = parser.parse(raw_reply)
            if candidate.subscriber_id != subscriber_id:
                raise ValueError(
                    f"subscriber_id mismatch: expected {subscriber_id}, got {candidate.subscriber_id}"
                )
            if candidate.risk_band != risk_band:
                raise ValueError(
                    f"risk_band mismatch: expected {risk_band}, got {candidate.risk_band}"
                )
            if candidate.policy_source not in VALID_POLICY_FILES:
                raise ValueError(
                    f"Invalid policy_source: {candidate.policy_source}"
                )
            brief_obj = candidate
            break
        except (OutputParserException, ValueError) as exc:
            if attempt < 3:
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

    if brief_obj is None:
        raise RuntimeError(f"Failed to produce a valid RetentionBrief for {subscriber_id}")

    return {
        "facts": {
            "subscriber_id": subscriber_id,
            "churn_probability": round(rescored_prob, 6),
            "risk_band": risk_band,
            "tenure_months": tenure_months,
            "failed_recharges_6m": n_failed_6m,
            "segment": segment_name,
        },
        "brief": brief_obj.model_dump(),
        "attempts": attempts,
    }


if __name__ == "__main__":
    print("==========================================")
    print("PART D - TASK 5: RETENTION COPILOT BRIEFS")
    print("==========================================")

    mock_llm.reset()
    reset_stats()

    conn = sqlite3.connect("data/tataplay.db")
    churn_model = joblib.load("outputs/churn_model.joblib")
    priority_df = pd.read_csv("outputs/retention_priority.csv")
    segments_df = pd.read_csv("outputs/segments.csv")
    policy_col, _ = build_policy_collection("copilot_policies", size=400, overlap=60)

    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    prompt_tpl = ChatPromptTemplate.from_messages([
        (
            "system",
            "RETENTION BRIEF. Reply with one JSON object only and use only the policy context.\n"
            "{format_instructions}",
        ),
        ("human", "{user_content}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    results = []
    for sid in priority_df["subscriber_id"]:
        record = build_brief(
            subscriber_id=sid,
            conn=conn,
            churn_model=churn_model,
            priority_df=priority_df,
            segments_df=segments_df,
            policy_collection=policy_col,
            parser=parser,
            prompt_template=prompt_tpl,
        )
        results.append(record)

    conn.close()

    out_path = "outputs/retention_briefs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    briefs_df = pd.DataFrame([r["brief"] for r in results])
    print(f"Total valid & consistent briefs: {len(results)}/15")
    print(f"Rate-limit 429s recovered      : {STATS['rate_limit_retries']}")

    print("\nCount per risk_band:")
    print(briefs_df["risk_band"].value_counts().to_string())

    print("\nCount per recommended_action:")
    print(briefs_df["recommended_action"].value_counts().to_string())

    print("\nPolicy sources used:")
    print(briefs_df["policy_source"].value_counts().to_string())

    print("\nAll 15 Generated Briefs:")
    for r in results:
        f_info = r["facts"]
        b_info = r["brief"]
        print(
            f"  {b_info['subscriber_id']} | prob={f_info['churn_probability']:.4f} | "
            f"band={b_info['risk_band']:6s} | tenure={f_info['tenure_months']:2d} | "
            f"fails={f_info['failed_recharges_6m']} | src={b_info['policy_source']} | "
            f"action={b_info['recommended_action']}"
        )
    print(f"\nSaved: {out_path} (15 lines)")
