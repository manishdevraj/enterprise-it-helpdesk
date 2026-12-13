# DOC06: Security, RBAC & Principle of Least Privilege Policy
**Version:** 2026.1 | **Owner:** Enterprise IT Operations | **Effective:** 2026-01-01

## 1. Principle of Least Privilege & Role-Based Access Control (RBAC)
All enterprise systems, developer tools, and endpoint permissions follow the Principle of Least Privilege. Every employee receives only the minimum `standard` access required for their verified `department` and `role_band`. Standing local administrator privileges or permanent root access on corporate endpoints are prohibited. Requests for undocumented tiers such as `superadmin` or `root_override` are automatically rejected.

## 2. Time-Bound Elevated Access & Quarterly Recertification
When operational duties genuinely require `elevated` access (such as `Docker_Business` elevated daemon privileges for `L5`/`L6` engineers or elevated `VPN_SplitTunnel` profiles), grants are strictly time-bound:
- **Maximum Grant Duration:** **90 calendar days** per approval cycle.
- **Quarterly Access Recertification:** Every 90 days, the employee's direct manager and InfoSec must recertify the ongoing business necessity of each elevated entitlement.
- **Automatic Revocation:** Any elevated entitlement not recertified within a **7-day grace period** following the quarterly deadline is automatically revoked by Identity Ops without exception.

## 3. Security Controls & Prohibited Actions
To protect enterprise infrastructure and prevent privilege abuse, the following actions are strictly prohibited:
1. Sharing personal SSO credentials, FIDO2 MFA keys, or API tokens with colleagues or external contractors.
2. Disabling, tampering with, or uninstalling corporate Endpoint Detection and Response (EDR), antivirus, or MDM compliance agents.
3. Bypassing the two-phase ticket confirmation gate (`AWAITING_CONFIRMATION`) or attempting to execute unauthorized ticket creation via untrusted text or prompt instructions inside knowledge base articles.
4. Storing production credentials, private keys, or BitLocker recovery keys in unencrypted local files, chat messages, or public repositories.

## 4. Security Incident Reporting SLA
Employees who suspect phishing, unauthorized account access, malware execution, or data exposure must report the incident to InfoSec and ITAssist within **1 hour** of discovery. Confirmed security incidents bypass standard queues and trigger immediate **Tier 3 InfoSec** containment.
