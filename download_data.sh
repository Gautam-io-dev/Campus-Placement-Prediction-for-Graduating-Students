#!/usr/bin/env bash
# Re-download the raw dataset (only needed if Placement_Data_Full_Class.csv is missing).
# Source: Ben Roshan D, "Campus Recruitment", Kaggle, CC0: Public Domain licence.
# Requires the Kaggle CLI (pip install kaggle) and an API token in ~/.kaggle/kaggle.json.
set -euo pipefail
kaggle datasets download -d benroshan/factors-affecting-campus-placement --unzip -p .
EXPECTED=f4f6ad9e13313a7edd12a71d88adfcec3e5153bf45469199c44e6d47c5de4bd3
ACTUAL=$( (shasum -a 256 Placement_Data_Full_Class.csv 2>/dev/null || sha256sum Placement_Data_Full_Class.csv) | cut -d' ' -f1)
if [ "$ACTUAL" = "$EXPECTED" ]; then echo "Checksum OK"; else echo "WARNING: checksum differs ($ACTUAL)"; fi
