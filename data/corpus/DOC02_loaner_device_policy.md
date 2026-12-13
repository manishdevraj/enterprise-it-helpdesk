# DOC02: Loaner Device Eligibility & Return SLA Policy
**Version:** 2026.1 | **Owner:** Enterprise IT Operations | **Effective:** 2026-01-01

## 1. Eligibility Criteria
ITAssist maintains a regional pool of pre-imaged, BitLocker/FileVault-encrypted loaner laptops to minimize employee downtime during hardware disruptions. An active employee (`employment_status = active`) is eligible for a loaner device when:
1. Their primary assigned asset (`AST-LT-*` or `AST-DT-*`) has an open `hardware_replacement_request` or depot repair ticket.
2. Their primary device was reported under `theft_loss` with an active Corporate Security incident reference.
3. They are traveling for critical business operations and experience an acute `os_boot_failure` or `screen_damage` that cannot be resolved remotely within 2 hours.

Loaner laptops are NOT issued for personal convenience, secondary home setups, or personal BYOD device repairs.

## 2. Dispatch & Pickup SLAs
Loaner fulfillment speed depends on the validated ticket urgency level:
- **Urgent (`urgency = urgent`):** Same-day pickup at the local IT Service Desk within **4 business hours** of ticket approval, or priority overnight courier for remote employees.
- **Standard (`urgency = standard`):** Next-business-day desk pickup or standard 2-day courier delivery for remote staff.

All loaner devices are provisioned with standard corporate SSO, VPN client, and endpoint encryption before handoff.

## 3. Checkout Duration & Extensions
The maximum standard loaner checkout period is **14 calendar days**. If primary hardware repair or vendor replacement is delayed beyond 14 days, the employee may request a single **7-day extension** (maximum **21 calendar days** total) with written manager approval logged on the active ticket.

## 4. Return Requirements & Overdue Escalation
Employees must return the loaner laptop together with its original power adapter within 2 business days of receiving their repaired or replacement primary device. Personal cloud accounts must not be configured on loaner machines.
- **Day 12 & Day 14:** Automated email and chat reminders sent to the employee.
- **Day 15 to Day 17:** Escalation notice sent to the employee's direct manager (`manager_id`).
- **Day 18 and beyond:** IT Operations initiates a remote MDM lock on the overdue loaner and bills a **$150 USD per week** late-retention chargeback to the employee's department cost center until the device is returned.
