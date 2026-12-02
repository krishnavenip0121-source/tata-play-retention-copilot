import json
import os
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import STATS, call_llm, reset_stats

os.makedirs("outputs", exist_ok=True)


def invoke_mock_llm(prompt_value):
    """Bridge LangChain ChatPromptValue to call_llm()."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    messages = [
        {"role": role_map[m.type], "content": m.content}
        for m in prompt_value.to_messages()
    ]
    return call_llm(messages)


print("==========================================")
print("PART D - TASK 1: CLIENT DEMONSTRATIONS")
print("==========================================")

# 1(a) 401 and 404 checks
mock_llm.reset()
try:
    call_llm([{"role": "user", "content": "Hello"}], api_key="")
except RuntimeError as e:
    print(f"1(a) Missing Auth -> {e}")

try:
    call_llm([{"role": "user", "content": "Hello"}], url="https://openrouter.ai")
except RuntimeError as e:
    print(f"1(a) Wrong URL    -> {e}")

# 1(b) max_tokens=3 triggers finish_reason="length"
mock_llm.reset()
reset_stats()
short_reply = call_llm([{"role": "user", "content": "Tell me about Tata Play plans."}], max_tokens=3)
print(f"1(b) max_tokens=3 -> reply={short_reply!r}, finish_reason={STATS['last_finish_reason']!r}")

# 1(c) Stateless memory check
mock_llm.reset()
ans_no_mem = call_llm([{"role": "user", "content": "What is my name?"}])
ans_with_mem = call_llm([
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Nice to meet you, Asha."},
    {"role": "user", "content": "What is my name?"},
])
print(f"1(c) Without history -> {ans_no_mem!r}")
print(f"1(c) With history    -> {ans_with_mem!r}")

# 1(d) 30 calls trigger 3 rate-limit 429s -> 33 total calls to post()
mock_llm.reset()
reset_stats()
for i in range(30):
    call_llm([{"role": "user", "content": f"Ping {i}"}])
print(
    f"1(d) 30 loop calls -> recovered_429={STATS['rate_limit_retries']}, "
    f"total_post_calls={mock_llm._state['calls']}"
)

print("\n==========================================")
print("PART D - TASK 2: TICKET CLASSIFICATION")
print("==========================================")

tickets_df = pd.read_csv("data/raw/tickets.csv")
readable = tickets_df[tickets_df["text"].str.strip() != "..."].copy().reset_index(drop=True)
examples_df = pd.read_csv("data/raw/few_shot_examples.csv")

allowed_labels = {"billing", "signal", "plan_change", "cancellation"}

weak_sys = "TICKET CLASSIFIER. Classify the ticket."
zero_sys = (
    "TICKET CLASSIFIER. You are a Tata Play customer support triage assistant. "
    "Classify the customer support ticket into exactly one of these four allowed labels: "
    "billing, signal, plan_change, cancellation. "
    "Respond with only the label and do not create new labels."
)
few_shot_lines = "\n".join(
    f"Ticket: {row.text}\nLabel: {row.label}" for row in examples_df.itertuples()
)
few_sys = f"{zero_sys}\n\nExamples:\n{few_shot_lines}"


def run_classifier(system_prompt):
    mock_llm.reset()
    reset_stats()
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{sys_prompt}"),
        ("human", "{ticket_text}"),
    ])
    chain = prompt | invoke_mock_llm | StrOutputParser()
    preds = []
    for txt in readable["text"]:
        out = chain.invoke({"sys_prompt": system_prompt, "ticket_text": txt}).strip()
        preds.append(out)
    valid_cnt = sum(p in allowed_labels for p in preds)
    correct_cnt = sum(p == y for p, y in zip(preds, readable["true_category"]))
    acc = correct_cnt / len(readable) * 100
    return preds, valid_cnt, correct_cnt, acc, STATS["rate_limit_retries"]


weak_preds, weak_valid, weak_corr, weak_acc, weak_429 = run_classifier(weak_sys)
zero_preds, zero_valid, zero_corr, zero_acc, zero_429 = run_classifier(zero_sys)
few_preds, few_valid, few_corr, few_acc, few_429 = run_classifier(few_sys)

print(f"Weak      -> valid: {weak_valid}/146 | correct: {weak_corr}/146 ({weak_acc:.2f}%) | 429 recovered: {weak_429}")
print(f"Zero-shot -> valid: {zero_valid}/146 | correct: {zero_corr}/146 ({zero_acc:.2f}%) | 429 recovered: {zero_429}")
print(f"Few-shot  -> valid: {few_valid}/146 | correct: {few_corr}/146 ({few_acc:.2f}%) | 429 recovered: {few_429}")

cls_out = pd.DataFrame({
    "ticket_id": readable["ticket_id"],
    "true_category": readable["true_category"],
    "zero_shot": zero_preds,
    "few_shot": few_preds,
})
cls_out.to_csv("outputs/ticket_classification.csv", index=False)
print("Saved: outputs/ticket_classification.csv (146 rows)")

wrong_few = readable[readable["true_category"] != pd.Series(few_preds)].copy()
wrong_few["few_shot_pred"] = [few_preds[i] for i in wrong_few.index]
print("\nTickets Few-Shot Got Wrong:")
print(wrong_few[["ticket_id", "true_category", "few_shot_pred", "text"]].to_string(index=False))

print("\n==========================================")
print("PART D - TASK 3: PYDANTIC EXTRACTION")
print("==========================================")


class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


# Three hand-made Pydantic validation demonstrations
rec_coerced = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=True)
print(f"Pydantic Demo 1 (urgency='3') -> coerced urgency={rec_coerced.urgency} (type={type(rec_coerced.urgency).__name__})")

for bad_kwargs, label in [
    ({"subscriber_id": None, "category": "billing", "urgency": 9, "wants_refund": False}, "urgency=9"),
    ({"subscriber_id": None, "category": "refund", "urgency": 3, "wants_refund": True}, "category='refund'"),
]:
    try:
        TicketRecord(**bad_kwargs)
    except ValidationError as ve:
        err = ve.errors()[0]
        print(f"Pydantic Demo ({label}) -> field={err['loc'][0]!r}, error_type={err['type']!r}")

# Run extraction across all 150 tickets in file order
mock_llm.reset()
reset_stats()

parser = PydanticOutputParser(pydantic_object=TicketRecord)
base_prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR. Extract ticket fields into valid JSON.\n{format_instructions}"),
    ("human", "{ticket_text}"),
]).partial(format_instructions=parser.get_format_instructions())

valid_first = 0
valid_retry = 0
manual_review = 0
json_parse_fails = 0
schema_fails = 0
urgency7_fails = 0
bad_cat_fails = 0
valid_records = []

out_lines = []
for row in tickets_df.itertuples():
    # Start conversation from base prompt (human message is ONLY ticket_text)
    lc_msgs = base_prompt.format_messages(ticket_text=row.text)
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    messages = [{"role": role_map[m.type], "content": m.content} for m in lc_msgs]

    status = "manual_review"
    parsed_record = None
    attempts = 0

    for attempt in range(1, 4):  # 1 initial + up to 2 retries = 3 max attempts
        attempts = attempt
        raw_reply = call_llm(messages)
        try:
            parsed_record = parser.parse(raw_reply)
            status = "valid"
            if attempt == 1:
                valid_first += 1
            else:
                valid_retry += 1
            valid_records.append(parsed_record)
            break
        except OutputParserException as exc:
            if attempt == 1:
                # Classify first-attempt failure kind
                try:
                    json.loads(raw_reply)
                    schema_fails += 1
                    if '"urgency": 7' in raw_reply:
                        urgency7_fails += 1
                    if "Billing Issue" in raw_reply:
                        bad_cat_fails += 1
                except Exception:
                    json_parse_fails += 1

            if attempt < 3:
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

    if status == "manual_review":
        manual_review += 1

    rec_json = parsed_record.model_dump_json() if parsed_record is not None else "null"
    out_lines.append(
        f'{{"ticket_id": {json.dumps(row.ticket_id)}, "status": {json.dumps(status)}, '
        f'"attempts": {attempts}, "record": {rec_json}}}'
    )

with open("outputs/ticket_extractions.jsonl", "w", encoding="utf-8") as f:
    f.write("\n".join(out_lines) + "\n")

refund_true_cnt = sum(r.wants_refund for r in valid_records)
null_sid_cnt = sum(r.subscriber_id is None for r in valid_records)

print(f"\nExtraction Outcomes (150 tickets):")
print(f"  Valid on 1st attempt : {valid_first}")
print(f"  Valid after retry    : {valid_retry}")
print(f"  Manual review        : {manual_review}")
print(f"  1st-attempt failures : {json_parse_fails + schema_fails} total ({json_parse_fails} invalid JSON, {schema_fails} schema errors: {urgency7_fails} urgency=7, {bad_cat_fails} invalid category)")
print(f"  Rate limits recovered: {STATS['rate_limit_retries']}")
print(f"  Among 146 valid      : wants_refund=True -> {refund_true_cnt}, subscriber_id=None -> {null_sid_cnt}")
print("Saved: outputs/ticket_extractions.jsonl (150 lines)")