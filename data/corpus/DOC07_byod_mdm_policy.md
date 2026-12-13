# DOC07: Bring Your Own Device (BYOD) & Mobile Device Management (MDM) Policy
**Version:** 2026.1 | **Owner:** Enterprise IT Operations | **Effective:** 2026-01-01

## 1. Permitted BYOD Scope
Employees may optionally enroll personal smartphones and tablets (iOS and Android) to access corporate email, calendar, and messaging apps through an isolated Enterprise **MDM (Mobile Device Management)** work profile. Personal laptops and home desktops are strictly **excluded** from BYOD access: employees may never clone corporate source repositories, run `Docker_Business` enterprise containers, or install `VPN_SplitTunnel` profiles on personal computers.

## 2. Mandatory MDM Enrollment & Compliance Controls
Before corporate email or chat synchronization is enabled on a personal mobile device, the device must pass automated MDM compliance checks:
- **Device Lock:** Minimum **6-digit numeric PIN** or hardware biometric authentication (Face ID / Touch ID / fingerprint) with an auto-lock timeout of **5 minutes** or less.
- **OS Patch Currency:** Critical operating system security updates must be installed within **14 calendar days** of vendor release.
- **Device Integrity:** Jailbroken, rooted, or bootloader-unlocked devices are automatically blocked from corporate SSO and MDM enrollment.
- **Containerization:** Corporate data is stored strictly inside the encrypted MDM work container; copy/paste and unmanaged cloud backup from the work container to personal apps are disabled.

## 3. Remote Wipe Scope (BYOD vs. Corporate Assets)
ITAssist enforces a strict distinction between personal and corporate-owned hardware during loss, theft, or offboarding:
- **BYOD Personal Phones & Tablets:** IT Operations executes a **selective container wipe** only. This removes corporate email, chat history, SSO tokens, and OneDrive/Drive caches without erasing personal photos, contacts, or personal apps.
- **Corporate-Owned Hardware (`AST-LT-*`, `AST-DT-*`):** IT Operations executes a **full-device remote lock and factory wipe** immediately upon `theft_loss` notification or overdue offboarding escalation (`DOC01`, `DOC09`).

## 4. Telecom Stipend & Repair Responsibility
Active employees with an enrolled, compliant BYOD mobile device are eligible for a **$50 USD per month** corporate telecom stipend reimbursed through payroll. However, hardware repairs, cracked screens, battery replacements, and insurance deductibles for personal BYOD phones remain the sole financial responsibility of the employee and are **not** covered by ITAssist hardware replacement or loaner policies.
