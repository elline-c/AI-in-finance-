# StatementGuard — visual assets

Rendered from the real UI snapshots in `ui_demo/` (generated from actual pipeline
runs) and from the pipeline diagram in `WORKFLOW.md`. Suitable for slides, the
project write-up, or a LinkedIn post.

| File | What it shows |
|------|---------------|
| `analyst-tampered-overview.png` | Analyst console, tampered case (Meridian Trading): risk **100/100 VERY_HIGH**, confidence 95, **15 findings (11 high-severity)**, human-decision panel + audit log. **Best single image.** |
| `statementguard-architecture.png` | The full screening pipeline: ingestion → visual forensics / financial logic / security layer / ML (GNN + statement) → risk synthesis → AUTO_CLEAR vs HUMAN_REVIEW, with the cross-case memory loop. |
| `analyst-tampered-stages.png` | Per-stage breakdown of which agent fired on the tampered case. |
| `analyst-tampered-transactions.png` | Flagged transaction rows, each with its evidence. |
| `analyst-clean-overview.png` | A clean statement auto-cleared (risk 1/100) — pair with the tampered one to show the auto-clear-vs-escalate split. |
| `customer-verified.png` | Applicant's view of a cleared application — neutral "verified", no scores or "fraud" language. |
| `customer-under-review.png` | Applicant's view when more info is requested — neutral status only. |
| `statementguard-architecture.mmd` | Mermaid source for the architecture diagram. |

Recommended for a post: lead with `analyst-tampered-overview.png`, follow with
`statementguard-architecture.png`.
