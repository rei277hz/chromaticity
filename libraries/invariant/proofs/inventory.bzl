"""Reviewed requirements for Invariant's standalone example."""

POLICY_REQUIREMENTS = {
    "lifecycle": {
        "runtime_source": "lifecycle.py",
        "properties": [
            "cancellation_retains_occupancy",
            "terminal_is_not_quiescence",
            "reclaim_waits_for_terminal",
            "no_double_start",
            "stale_event_ignored",
            "closed_is_absorbing",
        ],
        "witnesses": [
            "admit_initial_worker",
        ],
        "mutations": [
            "early_reclaim",
            "admit_busy_worker",
            "drop_generation_fence",
        ],
    },
}
