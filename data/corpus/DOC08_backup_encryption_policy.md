# DOC08: Endpoint Backup & Full-Disk Encryption Policy
**Version:** 2026.1 | **Owner:** Enterprise IT Operations | **Effective:** 2026-01-01

## 1. Mandatory Full-Disk Encryption (FDE)
100% of corporate-owned laptops (`AST-LT-*`), desktop workstations (`AST-DT-*`), and loaner devices must enforce **AES-256 full-disk encryption** prior to user handoff:
- **Windows Endpoints:** Encrypted via **BitLocker** with TPM 2.0 hardware key binding.
- **macOS Endpoints:** Encrypted via **FileVault 2** managed through Enterprise MDM.

Disabling disk encryption or pausing BitLocker protection without an active Tier 2 Endpoint Engineering maintenance ticket immediately marks the device non-compliant and revokes corporate VPN access (`DOC04`).

## 2. Recovery Key Escrow & Lockout Procedure
Every 48-digit BitLocker recovery key and FileVault personal recovery key is automatically escrowed in the encrypted IT MDM vault during initial device imaging. Employees must never write recovery keys on sticky notes, save them in plain-text files, or email them to personal addresses. If an employee encounters a BitLocker recovery screen after a BIOS/firmware update or `os_boot_failure`, they must contact ITAssist with their verified `employee_id`, `asset_tag`, and either MFA or direct manager confirmation to retrieve the escrowed recovery key.

## 3. Automated Endpoint Cloud Backup & Retention
Corporate endpoints automatically synchronize the `Documents`, `Desktop`, and designated `Projects` directories to Enterprise Cloud Backup (OneDrive / Corporate Drive) whenever connected to the network:
- **Version Retention Window:** **90 calendar days** total recovery window—comprising **30 days** in self-service recycle bin/version history plus **60 additional days** in IT-managed archival retention.
- **Exclusions:** Temporary build artifacts, virtual machine images, and Docker container layers are excluded from automated cloud backup; engineering teams must commit source code to corporate Git repositories daily.

## 4. Removable Media & External USB Restrictions
Unencrypted external USB flash drives and personal hard drives are blocked from write access by Endpoint DLP policy. Employees with a verified operational need for portable storage must request an InfoSec-approved, hardware-encrypted (FIPS 140-3) USB drive through Tier 3 InfoSec escalation.
