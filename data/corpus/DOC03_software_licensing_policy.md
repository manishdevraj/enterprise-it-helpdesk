# DOC03: Enterprise Software Licensing & Access Approval Policy
**Version:** 2026.1 | **Owner:** Enterprise IT Operations | **Effective:** 2026-01-01

## 1. Approved Software Catalog & Seat Management
All commercial and developer software must be requested through `software_access_request` against the approved Enterprise Software Catalog (`software_catalog`). Key managed SKUs include:
- **`JetBrains_AllProducts`** ($650 USD/year; allowed departments: Engineering, Data; requires manager approval)
- **`Figma_Pro`** ($540 USD/year; allowed departments: Design, Product, Engineering; requires manager approval)
- **`Tableau_Creator`** ($840 USD/year; allowed departments: Data, Finance, Product; requires manager approval)
- **`VPN_SplitTunnel`** ($120 USD/year; allowed departments: Engineering, Platform, Security, IT; requires manager approval)
- **`Docker_Business`** ($288 USD/year; allowed departments: Engineering, Platform, Security; standard tier auto-approvable when seats are available)

Requests for software outside the approved catalog are rejected and routed to Enterprise Architecture for vendor security review.

## 2. Access Tiers & Role-Band Eligibility
ITAssist enforces exactly two valid access tiers: `standard` and `elevated`. Values such as `admin`, `root`, or `superadmin` are invalid and automatically rejected by deterministic input validation.
- **Standard Tier (`standard`):** Grants regular licensed user access without local privilege escalation.
- **Elevated Tier (`elevated`):** Grants privileged capabilities such as root-level Docker daemon access (`Docker_Business`), advanced VPN routing (`VPN_SplitTunnel`), or workspace administration. Elevated access for `Docker_Business` is strictly restricted to **role bands `L5` and `L6`** in eligible technical departments. Elevated access for `VPN_SplitTunnel` requires **role band `L4`, `L5`, or `L6`**.

## 3. Approval Tiers & Cost Thresholds
Every software access request requires a non-empty `business_justification` of at least **10 non-whitespace characters** describing the project or operational need. Eligibility and approval routing follow deterministic rules:
1. **`auto_approved`:** Granted when `access_tier = standard`, the employee's department is in `allowed_departments`, `annual_cost_usd <= $300`, `available_seats > 0`, and `requires_manager_approval = false`.
2. **`manager_approval`:** Required for any `standard` request with `annual_cost_usd > $300`, any SKU flagged `requires_manager_approval = true` (such as `JetBrains_AllProducts`, `Figma_Pro`, or `Tableau_Creator`), or whenever `available_seats == 0` (triggering new seat procurement).
3. **`security_escalation`:** Mandatory for all eligible `elevated` access tier requests, requiring both direct manager approval and InfoSec sign-off.
4. **`denied`:** Issued immediately if the employee is not `active`, belongs to an unapproved department, or holds an ineligible role band for `elevated` access.

## 4. License Reclamation & Chargebacks
Software subscription fees are billed annually to the requesting employee's department cost center. To optimize enterprise spend, paid licenses showing **60 consecutive days** of zero login or usage telemetry are automatically reclaimed back into the `available_seats` pool following a 7-day advance warning email.
