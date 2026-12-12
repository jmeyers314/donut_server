#!/usr/bin/env python
"""Record the deployed environment, or compare two records.

    donutManifest.py snapshot -o bts.json
    donutManifest.py diff bts.json summit.json

All arguments are handled by manifest.main().
"""
import sys

from lsst.ts.donut_server import manifest

if __name__ == "__main__":
    sys.exit(manifest.main())
