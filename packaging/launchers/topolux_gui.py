"""Start the desktop window from the installed bundle."""

import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from topolux.gui import main

    sys.exit(main())
