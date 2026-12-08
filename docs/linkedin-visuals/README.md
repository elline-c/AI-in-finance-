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

## Live-prototype screenshots (Green Link Digital Bank branding)

Captured from the real FastAPI analyst console (`fraud_detect/webapp.py`), so they
carry the actual GLDB logo and brand theme — unlike the generic demo snapshots above.
Rendered from live cases seeded by `demo.py` (tampered CASE-2BF06D6D92, risk 100/100).

| File | What it shows |
|------|---------------|
| `gldb-analyst-overview-tampered.png` | **Best branded image.** Full analyst console on the tampered case: GLDB logo, risk 100/100, every stage's evidence, screening checklist, human decision + audit log. |
| `gldb-analyst-dashboard.png` | The screening queue (branded). |
| `gldb-analyst-transactions.png` | Flagged transaction rows with evidence (branded). |
| `gldb-analyst-stages.png` | Per-stage findings with confidence bands (branded). |
| `gldb-analyst-overview-clean.png` | A clean auto-cleared case (branded). |

Note: the console header still reads "4-agent pipeline" (a template label); the
system actually runs more stages (cross-case memory, ML/GNN, security layer).
