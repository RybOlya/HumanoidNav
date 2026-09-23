"""Make Pixi editable installs visible to Isaac Sim Kit Python.

Kit's python.sh appends to PYTHONPATH but does not treat the Pixi
site-packages directory as a site dir, so ``*.pth`` files (including
setuptools ``__editable__`` finders) are not executed. ``site.addsitedir``
processes those files without copying packages into the Isaac Sim tree.
"""

from __future__ import annotations

import os
import site
from pathlib import Path


def _addsitedir_if_present(path: str | None) -> None:
    if not path:
        return
    site_dir = Path(path)
    if site_dir.is_dir():
        site.addsitedir(str(site_dir))


_addsitedir_if_present(os.environ.get("HUMANOIDNAV_PIXI_SITE_PACKAGES"))
