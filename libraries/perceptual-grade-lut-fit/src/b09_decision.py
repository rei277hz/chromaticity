"""Apply B09 gates to selected fits only. Neither validation scores nor starts get a vote."""
from . import b09_model


def reasons(item):
    limits = []
    if not item["reset"] or item["passed_fits"] != 18:
        limits.append("numerical checks")
    if item["headroom"] < 2. - 1.e-12:
        limits.append("under 2 EV below reset")
    if item["width"] < .10 - 1.e-12:
        limits.append("terminal fade below 10%")
    if item["curvature"] > 20. + 1.e-12:
        limits.append("curvature above 20")
    if item["holdout"] > 5. + 1.e-12:
        limits.append("mean holdout above +5%")
    if item["photo"] > 5. + 1.e-12:
        limits.append("photo holdout above +5%")
    if item["worst"] > 20. + 1.e-12:
        limits.append("worst holdout pair above +20%")
    if item["pressure"]:
        limits.append("1 exhausted control" if item["pressure"] == 1 else f'{item["pressure"]} exhausted controls')
    return limits


def rank(models, references):
    """Keep excluded designs available for diagnosis without giving them a win."""
    for code, item in models.items():
        item["reasons"] = ["reference"] if code in references else reasons(item)
        item["eligible"] = not item["reasons"]

    def key(code):
        item = models[code]
        other = len(item["reasons"]) - int(item["pressure"] > 0)
        return (not item["eligible"], other, item["pressure"], item["holdout"], item["near"], code)

    pool = sorted((k for k in models if k not in references), key=key)
    picks, closest = {}, {}
    for family, penalized in (("raw", False), ("penalized", True)):
        candidates = [k for k in pool if bool(models[k]["penalty"]) == penalized
                      and models[k]["reset"] and models[k]["passed_fits"] == 18]
        picks[family] = next((k for k in candidates if models[k]["eligible"]), None)
        closest[family] = next(iter(candidates), None)
    return dict(picks=picks, closest=closest, ranking=[*pool, *references])


def confirmation(short):
    """Keep a raw contender, a penalized contender and its raw control at minimum."""
    if tuple(short["budget"]) != b09_model.budget(2):
        raise ValueError("Expected the short B09 study")
    entries = {item["code"]: item for item in short["selection"]["next"]}
    models = short["models"]
    pool = [k for k in short["ranking"] if k in entries and models[k]["reset"] and models[k]["passed_fits"] == 18]
    raw = [k for k in pool if not entries[k]["penalty"]]
    penalty = [k for k in pool if entries[k]["penalty"] and entries[k]["parent"] in raw]
    if len(raw) < 2 or not penalty:
        raise ValueError("Not enough numerically sound B09 comparisons")
    chosen = list(dict.fromkeys([raw[0], entries[penalty[0]]["parent"], penalty[0], raw[1]]))
    for k in [*penalty, *raw]:
        if len(chosen) == 4:
            break
        if k not in chosen and (not entries[k]["penalty"] or entries[k]["parent"] in chosen):
            chosen.append(k)
    if len(chosen) != 4:
        raise ValueError("Missing matched B09 parent")
    return dict(chart=short["chart"], next=[entries[k] for k in chosen])
