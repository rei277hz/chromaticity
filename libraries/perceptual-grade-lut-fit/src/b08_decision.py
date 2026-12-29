"""B08 pre-rounding gates and the independent shortlist for confirmation."""
import numpy as np

from . import b08_layout as layout, b08_model as model


def geometry(design):
    """Check the complete editable interval, including crossover extremes."""
    levels = np.array(design.saturation)
    positions = [levels]
    if design.crossover:
        for end in (-1., 1.):
            z = design.reset.copy()
            z[-1] = end
            positions.append(np.asarray(design.effective_levels(z)))
    return dict(bounds=layout.boundaries(design, expanded=True),
                min_width=float(np.min(np.diff(positions, axis=-1))),
                min_outer=float(min(p[4] - p[3] for p in positions)),
                peak=float(layout.peaks(positions).max()), plateau=float(1. - levels[4]))


def reasons(item, ref, starts):
    """Gate the matched holdout and response measurements before comparing passing models."""
    s, r = item["audit"]["shadow"], item["audit"]["regional"]
    a = ref["audit"]
    g = item["geometry"]
    d = item["effective_design"]
    failed = []

    def require(condition, message):
        if not condition:
            failed.append(message)

    require(item["reset"]["passed"] and item["passed_fits"] == 18, "numerical checks")
    require(loss(item) <= 5., "holdout above +5%")
    require(not g["bounds"], "placement limit " + ", ".join(g["bounds"]))
    require(item["headroom"] >= 2., "less than 2 EV below Input Shadows")
    require(d["ending"] == "peak" and g["plateau"] == 0. or g["plateau"] >= .05,
            "negligible highlight plateau")
    require(g["min_outer"] >= .08, "last fade shorter than 8%")
    require(max(g["peak"], item["standardized"]["max_curvature"]) <= 20., "standard curvature above 20")
    require(item["fitted"] and item["fitted"]["max_curvature"] <= 20., "fitted curvature above 20")
    require(s["exact"] <= 2 and s["near"] <= 4, "Shadow Contrast limits")
    require(s["starts_exact"] <= 2 * starts and s["repeats"] <= 1, "repeated Shadow Contrast limits")
    require(s["strength"] >= .25 * a["shadow"]["strength"] and s["overlap"] <= .9,
            "weak or redundant Shadow Contrast")
    require(r["exact"] <= 4 and r["old_limit"] <= 4, "more than 4 regional stops")
    require(r["near"] <= 8, "more than 8 near regional limits")
    require(r["starts_exact"] <= 4 * starts and r["repeats"] <= 2, "repeated regional limits")
    require(item["audit"]["pressure"] <= a["pressure"], "more total flags than S3")
    require(r["other_flags"] <= a["regional"]["other_flags"] + 2, "limits shifted to other controls")
    if d["crossover"]:
        require(r["crossover_active"] >= 9 and r["crossover_overlap"] <= .9
                and r["crossover_strength"] >= .01, "inactive, redundant or weak crossover")
    return failed


def loss(item):
    return item["scores"]["holdout"]["joint_change_pct"]


def ranking(models, reference, starts):
    ref = models[reference]
    if ref["passed_fits"] != 18 or not ref["reset"]["passed"]:
        raise ValueError("Invalid matched S3 reference")
    for code, item in models.items():
        item["reasons"] = ["reference"] if code == reference else reasons(item, ref, starts)
        item["eligible"] = not item["reasons"]
    passing = [k for k, m in models.items() if m["eligible"]]

    def ergonomic(code):
        a = models[code]["audit"]
        r = a["regional"]
        return (r["exact"], r["near"], r["repeats"], a["pressure"], -a["predictability"],
                loss(models[code]), code)

    def accuracy(code):
        return loss(models[code]), code

    picks = dict(best=min(passing, key=accuracy, default=None),
                 ergonomic=min(passing, key=ergonomic, default=None),
                 simpler=min(passing, key=lambda k: (models[k]["count"], models[k]["constants"],
                                                      ergonomic(k)), default=None))
    return dict(picks=picks, ranking=sorted(models, key=lambda k: (not models[k]["eligible"], accuracy(k))))


def confirmation(short):
    """Keep a matched S3 and three challengers, including both endpoint treatments.

    When a family has no winner, give its best numerically sound near miss a
    diagnostic run. Its reasons for exclusion remain in the short report.
    """
    if tuple(short["budget"]) != model.budget(2):
        raise ValueError("Expected the short B08 comparison")
    models = short["models"]
    chosen = [short["reference"]]

    def order(code):
        m = models[code]
        r = m["audit"]["regional"]
        g = m["geometry"]
        return (not m["eligible"], bool(g["bounds"]) or g["peak"] > 20. or m["headroom"] < 2.,
                len(m["reasons"]), r["exact"], r["near"], m["audit"]["pressure"], loss(m), code)

    for ending in ("peak", "plateau", None):
        pool = [code for code, m in models.items() if code not in chosen
                and m["reset"]["passed"] and m["passed_fits"] == 18
                and (ending is None or m["effective_design"]["ending"] == ending)]
        if not pool:
            raise ValueError("Insufficient numerically valid B08 finalists")
        best = short["picks"]["best"]
        chosen.append(best if best in pool and ending is None else min(pool, key=order))
    return dict(chart=short["chart"], next=[dict(code=k, design=models[k]["effective_design"]) for k in chosen])
