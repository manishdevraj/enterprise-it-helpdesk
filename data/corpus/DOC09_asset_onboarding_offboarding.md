# DOC09: Asset Onboarding & Offboarding Lifecycle Policy
**Version:** 2026.1 | **Owner:** Enterprise IT Operations | **Effective:** 2026-01-01

## 1. New-Hire Asset Onboarding
When HR creates a verified employee record (`employment_status = active`) in the identity directory, IT Asset Management automatically provisions the employee's baseline hardware kit:
- One pre-imaged, AES-256 encrypted corporate laptop (`AST-LT-XXXX`) bound to the employee's `employee_id` in the `assets` registry.
- One hardware FIDO2 MFA security key (`DOC04`) and standard power adapter.
- Baseline productivity software (`standard` tier) ready for first login.

Onboarding hardware kits are dispatched to arrive at least **3 business days before the employee's start date** for remote hires, or staged at the local campus IT desk for Day 1 pickup.

## 2. Role Transfers & Internal Asset Reassignment
When an employee transfers between departments or receives a promotion (for example, moving from `L4` to `L5`), their assigned hardware stays bound to their `employee_id`, while department-restricted software entitlements (`DOC03`) and `VPN_SplitTunnel` access (`DOC04`) are automatically re-evaluated against the new department and `role_band`. Informal peer-to-peer laptop swaps between colleagues are strictly prohibited; all asset reassignments must be processed by IT Asset Management so `assets.employee_id` remains authoritative.

## 3. Offboarding Asset Return & Account Deactivation
When an employee enters offboarding (`employment_status = offboarding` or `terminated`), ITAssist enforces strict security and asset recovery deadlines:
- **Access Revocation:** Corporate SSO, VPN, `VPN_SplitTunnel`, and all commercial SaaS/software licenses (`software_catalog`) are revoked automatically at **5:00 PM local time** on the employee's final working day (or immediately upon involuntary termination).
- **On-Site Staff Return Deadline:** All assigned `AST-*` laptops, workstations, chargers, MFA keys, and active loaner devices must be returned to the local IT desk by **5:00 PM on the final working day**.
- **Remote Staff Return Deadline:** IT Operations ships a prepaid, tracked return box 7 days prior to departure; remote staff must hand the package to the carrier within **5 business days** of their final working day.

## 4. Unreturned Asset Escalation & Remote Lock
If a departing employee fails to return corporate hardware by the deadline, IT Operations triggers an automated **full-device MDM remote lock on Day 6 post-departure** and escalates the unreturned asset tag to Corporate Security, HR, and Legal for recovery action.
