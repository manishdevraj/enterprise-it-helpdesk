# DOC05: IT Help Desk SLA & Escalation Matrix Policy
**Version:** 2026.1 | **Owner:** Enterprise IT Operations | **Effective:** 2026-01-01

## 1. Service Level Agreement (SLA) Targets
ITAssist categorizes all hardware replacement and software access tickets into two operational urgency tiers with strict response and resolution SLAs during core business hours (Monday–Friday, 08:00–20:00 local time; 24/7 on-call for security incidents):
- **Urgent (`urgency = urgent` — P1/P2):** Applies to complete work stoppages including `os_boot_failure`, `theft_loss`, swollen battery hazards, or production-blocking access outages.
  - **First Response SLA:** Within **1 business hour**.
  - **Technical Triage SLA:** Within **2 business hours**.
  - **Loaner / Hardware Swap Dispatch:** Within **4 business hours** at local IT desks.
  - **Full Resolution Target:** Within **1 business day (8 business hours)**.
- **Standard (`urgency = standard` — P3):** Applies to degraded but functional hardware (`battery_failure`, `keyboard_fault`, minor `screen_damage`) and routine software license requests.
  - **First Response SLA:** Within **4 business hours**.
  - **Software Provisioning Target:** Within **24 business hours** after required manager or InfoSec approval is granted.
  - **Hardware Fulfillment Target:** Within **3 business days**.

## 2. Multi-Tier Escalation Matrix
Tickets automatically escalate across three operational tiers whenever SLA thresholds or security triggers are met:
1. **Tier 1 (IT Help Desk & ITAssist):** Handles policy Q&A, initial troubleshooting, slot validation, and `auto_approved` standard requests.
2. **Tier 2 (Endpoint Engineering & Identity Ops):** Engaged automatically when **50% of the resolution SLA** has elapsed without closure, when a hardware asset requires warranty depot exchange, or when `manager_approval` seat procurement is needed.
3. **Tier 3 (InfoSec & IT Director):** Engaged immediately for all `security_escalation` events—including `theft_loss` hardware reports, `elevated` software access grants, suspected credential compromise, or any confirmed SLA breach on an `urgent` ticket.

## 3. Mandatory Confirmation & Audit Governance
Before ITAssist commits any state-changing ticket (`create_it_ticket`) to the `service_tickets` ledger, the employee must review the validated summary (asset tag or software SKU, estimated chargeback cost, and approval tier) and provide **explicit confirmation** (`AWAITING_CONFIRMATION`). Duplicate confirmation commands for the same request are blocked deterministically via an `idempotency_key`, and every tool invocation is logged in the immutable `audit_log` table.
