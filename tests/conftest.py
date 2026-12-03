import os
import tempfile

# Must be set before app modules are imported
os.environ["LLM_MODE"] = "mock"
os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/test.db"
os.environ["ALLOW_PRIVATE_FETCH"] = "1"
