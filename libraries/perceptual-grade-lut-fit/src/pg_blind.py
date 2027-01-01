"""Package a self-contained two-question review with only anonymous viewer data."""
from hashlib import sha256
from importlib.resources import files
import json


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def viewer(guide, key, *, label, title, folder, hint, question, choices):
    pairs = key["pairs"]
    sdr = sum(p["range"] == "SDR" for p in pairs)
    if not pairs or any(r["range"] != ("SDR" if i < sdr else "HDR") for i, r in enumerate(pairs)):
        raise ValueError("Expected SDR then HDR")
    field, preference = choices
    if preference != "preference":
        raise ValueError("Expected a preference vote")
    fields = dict(GUIDE=guide.read_text(), LABEL=label, TITLE=title, FOLDER=folder, HINT=hint,
                  FIELD=field, QUESTION=question, CHOICES=json.dumps(choices), TOTAL=str(len(pairs)),
                  SDR=str(sdr), STARTS="".join(r["first"] for r in pairs), FINGERPRINT=key["study_id"])
    html = files(__package__).joinpath("pg_blind.html").read_text()
    for name, value in fields.items():
        html = html.replace("__" + name + "__", value)
    return html
