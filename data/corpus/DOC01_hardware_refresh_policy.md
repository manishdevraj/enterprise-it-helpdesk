# DOC01: Enterprise Hardware Refresh & Replacement Policy
**Version:** 2026.1 | **Owner:** Enterprise IT Operations | **Effective:** 2026-01-01

## 1. Purpose & Asset Identification
This policy governs standard lifecycle hardware refreshes, warranty repairs, out-of-warranty replacements, and theft or loss reporting for all corporate-owned endpoint hardware managed by ITAssist. Every managed device is tracked in the Enterprise Asset Registry using a standardized asset tag matching `^AST-[A-Z]{2}-\d{4}$` (for example, `AST-LT-1001` for corporate laptops and `AST-DT-2001` for desktop workstations). Employees must authenticate requests using their synthetic corporate identifier matching `^EMP\d{4}$` (for example, `EMP1001`) and may only request replacements for assets assigned to their own employee record.

## 2. Standard Refresh Cycles
Corporate laptops follow a **36-month (3-year)** standard hardware refresh cycle from the original purchase date. Desktop engineering workstations follow a **48-month (4-year)** refresh cycle. Employees whose assigned hardware is within 60 calendar days of its refresh eligibility date receive an automated notification from IT Asset Management to schedule a zero-cost upgrade. Early cosmetic upgrades are not permitted under standard budget policy.

## 3. Early Replacement & Warranty Coverage
Employees may submit a `hardware_replacement_request` prior to the 36-month refresh cycle for five recognized issue categories: `screen_damage`, `battery_failure`, `keyboard_fault`, `os_boot_failure`, and `theft_loss`.
- **In-Warranty (`warranty_status = active`):** Verified hardware defects—including `screen_damage`, `keyboard_fault`, `os_boot_failure`, and `battery_failure` where battery full-charge capacity drops below **75%** of design capacity—are replaced at **$0 USD chargeback** to the employee's department.
- **Out-of-Warranty (`warranty_status = expired`):** Replacements for expired-warranty devices incur a standard department cost-center chargeback of **$450 USD** for laptops and **$650 USD** for desktop workstations, and require explicit **manager approval** (`manager_approval`) before fulfillment.
- **Repeat Replacements:** Any device record showing **`replacement_count >= 2`** within a rolling 24-month window automatically requires **manager approval** and IT Asset Management review regardless of active warranty status.

## 4. Theft or Loss Protocol (`theft_loss`)
If a corporate laptop or workstation is lost or stolen, the employee must notify ITAssist and Corporate Security immediately—and no later than **24 hours** from discovery. A formal **police report or Corporate Security incident number** is mandatory before a replacement device can be issued. Upon notification, IT Operations triggers an immediate full-device MDM remote lock and wipe. All `theft_loss` hardware replacement requests are routed to **`security_escalation`** and require InfoSec clearance alongside manager sign-off.
