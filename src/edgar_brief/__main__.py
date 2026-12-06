"""Allow ``python -m edgar_brief``."""

import sys

from edgar_brief.cli import main

sys.exit(main())
