"""Per-job placement metrics from the independent physics scores."""
ITEM_METRICS = {"open_tcp", "off_tcp", "off_item", "early_slip", "preimpact"}


def item_value(s, key):
    if key == "early_slip":
        return s["early_slip_mm"]
    if key == "preimpact":
        v = s["preimpact_vz_m_s"]
    else:
        moment, which = key.split("_")
        event = s[moment]
        v = event[which + "_relative_y_m_s"] if event is not None else None
    return 1000 * abs(v) if v is not None else None


def job_value(row, key):
    robot = row["robot"]
    if key == "six_pct":
        return 100. * robot["six"]
    if key == "slip3":
        return max(c["slip_mm"] for c in robot["cycles"][:3]) if robot["complete"] else None
    if key in ITEM_METRICS:
        observed = [item_value(s, key) for s in row["release_scores"]]
        return max((x for x in observed if x is not None), default=None)
    return robot[key]


def opening_coverage(row):
    """Count openings over a package and those that used the tray proxy throughout."""
    if row["mode"] not in ("tangent", "coupled"):
        return None, None
    from sim.contact_transition import SERVO_TICK
    from sim.workcell import OPEN_S

    packages = proxy_only = 0
    ticks = round(OPEN_S / SERVO_TICK)
    for decision in row["decisions"]:
        approach = decision["approach"]
        end = approach["open_end_tick"]
        if end is None:
            continue
        samples = [s for s in approach["samples"] if end - ticks <= s[0] < end]
        if samples and not approach["packets"][samples[0][4]]["pad"]:
            packages += 1
            proxy_only += all(s[-1] == "tray_proxy" for s in samples)
    return packages, proxy_only
