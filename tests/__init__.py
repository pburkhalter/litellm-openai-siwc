import logging
import os
import sys

# the package from src/ without installing it
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

# keep the package's warnings out of the test output; tests that check logs use assertLogs
logging.getLogger("litellm_openai_siwc").addHandler(logging.NullHandler())
