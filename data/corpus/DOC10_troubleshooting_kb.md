# DOC10: Common Hardware & Endpoint Troubleshooting Knowledge Base
**Version:** 2026.1 | **Owner:** Enterprise IT Operations | **Effective:** 2026-01-01

## 1. OS Boot Failure & BitLocker Recovery (`os_boot_failure`)
Before submitting an `urgent` `hardware_replacement_request` for an operating system boot failure, perform these four Tier 1 self-service diagnostic checks:
1. **Hard Power Cycle:** Hold the physical power button down for **10 full seconds** until the chassis LEDs turn off, wait 15 seconds, and power on again.
2. **Disconnect Peripherals:** Unplug all USB-C docking stations, external monitors, and USB drives, as faulty docks frequently interrupt UEFI boot order.
3. **Verify Secure Boot / BIOS:** Confirm Secure Boot remains enabled in UEFI firmware; do not disable TPM 2.0.
4. **BitLocker / FileVault Recovery Prompt:** If prompted for a 48-digit BitLocker recovery key, contact ITAssist with your `employee_id` and `asset_tag` to retrieve the escrowed key from the MDM vault (`DOC08`).

If the laptop still fails to boot into the OS after **2 recovery attempts**, open an `urgent` `hardware_replacement_request` (`issue_category = os_boot_failure`) and request a same-day 4-hour loaner laptop (`DOC02`).

## 2. Rapid Battery Drain & Swollen Battery (`battery_failure`)
To diagnose suspected `battery_failure`, generate a battery health report:
- **Windows:** Run `powercfg /batteryreport` in PowerShell and compare `FULL CHARGE CAPACITY` against `DESIGN CAPACITY`.
- **macOS:** Open *System Information → Power* and inspect *Maximum Capacity* and *Cycle Count*.

If full-charge capacity is **below 75% of design capacity**, submit a `standard` `hardware_replacement_request` (`issue_category = battery_failure`). **Safety Warning:** If the battery casing appears swollen, warped, or unusually hot, unplug the charger immediately, stop using the device, and open an **`urgent`** replacement ticket.

## 3. Cracked Screen & Keyboard Faults (`screen_damage`, `keyboard_fault`)
For `screen_damage` or `keyboard_fault` where the machine still powers on, employees may connect an external HDMI/USB-C display or external USB keyboard as a short-term workaround to avoid work stoppage. Submit a `hardware_replacement_request` specifying the verified `asset_tag`, `issue_category`, and `urgency` (`standard` if external peripherals allow work; `urgent` if completely unusable while traveling).

## 4. VPN & MFA Connectivity Diagnostics
If the corporate VPN client fails to connect:
1. Confirm your FIDO2 key or Corporate Authenticator App clock is synchronized (`DOC04`).
2. Verify your MDM compliance badge shows **Green / Compliant** (encryption active and OS patches within 14 days).
3. Flush local DNS (`ipconfig /flushdns` on Windows or `sudo dscacheutil -flushcache` on macOS) and reconnect.
4. If authentication errors persist after 2 retries, escalate to Tier 2 Network Ops with your `employee_id`.
