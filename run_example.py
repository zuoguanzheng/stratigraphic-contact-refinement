"""Load the synthetic probability grid for the worked contact example."""
import hashlib, json
from pathlib import Path
from readout import Contact, exact

HERE = Path(__file__).resolve().parent


def load_example():
    payload = (HERE / "example.json").read_bytes()
    spec = json.loads(payload, parse_float=exact)
    step = exact(spec["step_m"])
    support = range(spec["support_rows"][0], spec["support_rows"][1] + 1)
    legal = range(spec["legal_rows"][0], spec["legal_rows"][1] + 1)
    contact = Contact.from_values(
        [r * step for r in support],
        [spec["point_mass"].get(str(r), 0) for r in support],
        [r * step for r in legal], tolerance=spec["half_width_m"],
        no_match=spec["no_match"])
    if spec["move_required"] is not True:
        raise ValueError("This fixture illustrates forced movement")
    return contact, hashlib.sha256(payload).hexdigest()
