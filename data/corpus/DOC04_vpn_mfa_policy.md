# DOC04: VPN Split-Tunnel & Multi-Factor Authentication (MFA) Policy
**Version:** 2026.1 | **Owner:** Enterprise IT Operations | **Effective:** 2026-01-01

## 1. Corporate VPN Baseline
All remote employees connecting to internal source repositories, staging clusters, ERP systems, or internal wikis must authenticate through the Enterprise Full-Tunnel VPN client on a corporate-managed, MDM-compliant endpoint. Full-tunnel routing encrypts all outbound internet traffic through the corporate secure web gateway to prevent data exfiltration and man-in-the-middle attacks.

## 2. VPN Split-Tunnel Eligibility (`VPN_SplitTunnel`)
Split-tunnel VPN routing (`VPN_SplitTunnel`) allows approved local cloud and container traffic to bypass the corporate egress proxy while keeping internal subnets encrypted. Because split-tunneling expands the endpoint attack surface, eligibility is tightly controlled:
- **Allowed Departments:** Engineering, Platform, Security, and IT Operations only.
- **Role-Band Requirement:** Restricted to full-time employees at **role band `L4`, `L5`, or `L6`**. Contractors, interns, and employees in bands `L1`–`L3` are strictly ineligible for split-tunnel access.
- **Approval & Justification:** Every `VPN_SplitTunnel` request requires **manager approval** (`manager_approval`) and a clear technical `business_justification` (at least 10 characters). Requests for `elevated` split-tunnel routing rules additionally trigger **`security_escalation`** for InfoSec review.
- **Device Restriction:** Split-tunnel VPN is permitted exclusively on corporate-owned laptops (`AST-LT-*`) and workstations (`AST-DT-*`); personal BYOD devices are never permitted to run corporate VPN split-tunnel profiles.

## 3. Mandatory Multi-Factor Authentication (MFA)
Strong phishing-resistant MFA is required for all SSO, VPN, and privileged IT portal sessions:
- **Approved Factors:** Hardware **FIDO2 security keys** (e.g., YubiKey) or the **Corporate Authenticator App** (push with number matching or TOTP).
- **Prohibited Factors:** **SMS text messages and voice-call OTPs are strictly prohibited** for VPN and SSO authentication due to SIM-swapping risk.
- **Lost MFA Token:** Employees who lose their primary MFA device must contact the IT Help Desk with verified manager confirmation to obtain a temporary 24-hour bypass code and order a replacement FIDO2 key.

## 4. Session Timeouts & Automatic Revocation
Active VPN sessions expire automatically after **12 hours** and require fresh MFA re-authentication. `VPN_SplitTunnel` entitlements are revoked immediately without grace period if an employee changes to a non-eligible department, fails quarterly access recertification, loses MDM compliance status (such as disabled encryption or missing OS security patches), or enters offboarding status.
