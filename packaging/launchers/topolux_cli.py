"""Start the command line from the installed bundle."""

import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from topolux.cli import main

    sys.exit(main())
