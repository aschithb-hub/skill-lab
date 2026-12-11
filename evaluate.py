"""Evaluate the LLM triage pipeline against the 20-ticket hand-labeled benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from llm_service import TicketInput, triage_ticket

TEST_SET_PATH = Path(__file__).resolve().parent / "data" / "labeled_test_set.csv"


def main() -> None:
    if not TEST_SET_PATH.exists():
        print(
            f"Error: {TEST_SET_PATH} not found. Run 'python generate_data.py' first.",
            file=sys.stderr,
        )
        sys.exit(1)

    df = pd.read_csv(TEST_SET_PATH, dtype=str, keep_default_na=False)
    total = len(df)
    if total == 0:
        print("Error: labeled_test_set.csv is empty.", file=sys.stderr)
        sys.exit(1)

    cat_correct = 0
    pri_correct = 0
    team_correct = 0
    exact_all_correct = 0
    errors = 0

    rows_summary: list[dict[str, str]] = []

    print(f"Running evaluation on {total} labeled tickets...\n")
    for idx, row in df.iterrows():
        ticket_id = row["id"].strip()
        subject = row["subject"].strip()
        body = row["body"].strip()
        exp_cat = row["expected_category"].strip()
        exp_pri = row["expected_priority"].strip()
        exp_team = row["expected_team"].strip()

        ticket = TicketInput(ticket_id=ticket_id, subject=subject, body=body)
        try:
            pred = triage_ticket(ticket)
            pred_cat = pred.category
            pred_pri = pred.priority
            pred_team = pred.team
        except Exception as exc:
            errors += 1
            pred_cat = "ERROR"
            pred_pri = "ERROR"
            pred_team = "ERROR"
            print(f"[{idx + 1}/{total}] {ticket_id} FAILED: {exc}")

        c_ok = pred_cat == exp_cat
        p_ok = pred_pri == exp_pri
        t_ok = pred_team == exp_team
        all_ok = c_ok and p_ok and t_ok

        cat_correct += int(c_ok)
        pri_correct += int(p_ok)
        team_correct += int(t_ok)
        exact_all_correct += int(all_ok)

        rows_summary.append(
            {
                "id": ticket_id,
                "cat": f"{pred_cat} ({'OK' if c_ok else f'exp:{exp_cat}'})",
                "pri": f"{pred_pri} ({'OK' if p_ok else f'exp:{exp_pri}'})",
                "team": f"{pred_team} ({'OK' if t_ok else f'exp:{exp_team}'})",
            }
        )
        status_icon = "PASS" if all_ok else "DIFF"
        print(
            f"[{idx + 1:02d}/{total:02d}] {ticket_id:7s} | {status_icon} | "
            f"Cat: {pred_cat:14s} | Pri: {pred_pri:2s} | Team: {pred_team}"
        )

    cat_acc = (cat_correct / total) * 100
    pri_acc = (pri_correct / total) * 100
    team_acc = (team_correct / total) * 100
    exact_acc = (exact_all_correct / total) * 100
    mean_field_acc = ((cat_correct + pri_correct + team_correct) / (total * 3)) * 100

    print("\n" + "=" * 96)
    print(f"{'ID':<9} | {'Category (Pred / Status)':<30} | {'Priority':<16} | {'Team (Pred / Status)':<32}")
    print("-" * 96)
    for item in rows_summary:
        print(
            f"{item['id']:<9} | {item['cat']:<30} | {item['pri']:<16} | {item['team']:<32}"
        )
    print("=" * 96)

    print("\nBenchmark Summary (20 Hand-Labeled Test Tickets)")
    print("-" * 52)
    print(f"Category Accuracy:       {cat_acc:5.1f}% ({cat_correct}/{total})")
    print(f"Priority Accuracy:       {pri_acc:5.1f}% ({pri_correct}/{total})")
    print(f"Routing (Team) Accuracy: {team_acc:5.1f}% ({team_correct}/{total})")
    print(f"Mean Field Accuracy:     {mean_field_acc:5.1f}% ({cat_correct + pri_correct + team_correct}/{total * 3})")
    print(f"Exact-Match Accuracy:    {exact_acc:5.1f}% ({exact_all_correct}/{total})")
    if errors:
        print(f"Runtime Errors:          {errors}")


if __name__ == "__main__":
    main()
