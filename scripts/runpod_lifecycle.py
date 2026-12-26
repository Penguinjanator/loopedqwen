"""Shared pod life cycle for the RunPod launchers: no pod is billed unnoticed, no result is lost."""
from __future__ import annotations

import itertools
import re
import secrets
import time

from runpod_v3_smoke import RunPodUnreachable, gql, terminate_pod

# Every pod this process creates carries this tag in its name, so it can be found again
# even when RunPod's reply with the pod id never arrived.
RUN_TAG = "r" + secrets.token_hex(4)
_serial = itertools.count(1)


class PodCreateUnknown(Exception):
    """A pod may have been created, but RunPod could not be asked. Not a RuntimeError on
    purpose: the launchers treat that as "no capacity" and would go on to create another."""


def base_pod_name(name: str) -> str:
    """The name a pod was asked for, without the per-pod suffix added by create_pod_once()."""
    return re.sub(r"-r[0-9a-f]{8}-\d+$", "", name)


def list_pods(api_key: str) -> list[dict]:
    query = "query { myself { pods { id name desiredStatus imageName costPerHr } } }"
    pods = gql(api_key, query)["myself"]["pods"] or []
    return [p for p in pods if p.get("desiredStatus") != "TERMINATED"]


def create_pod_once(api_key: str, mutation: str, variables: dict) -> dict:
    """Send podFindAndDeployOnDemand so that a lost reply never leaves an unknown pod.

    The pod gets a unique name. When the reply is lost, that name is looked up before the
    request is sent again: a pod that exists is adopted, and any double is terminated.
    """
    name = f"{variables['input']['name']}-{RUN_TAG}-{next(_serial)}"
    variables = {**variables, "input": {**variables["input"], "name": name}}
    error: Exception | None = None
    for _ in range(3):
        try:
            return gql(api_key, mutation, variables, attempts=1)["podFindAndDeployOnDemand"]
        except RunPodUnreachable as exc:
            error = exc
        print(f"[runpod] No usable reply to the creation of {name} ({error}); looking for the pod...", flush=True)
        for wait in (2, 10, 20):
            time.sleep(wait)
            try:
                found = [p for p in list_pods(api_key) if p.get("name") == name]
            except Exception as exc:
                raise PodCreateUnknown(
                    f"[CRITICAL] Pod {name} may be running and billing: RunPod did not confirm its creation "
                    f"and cannot be reached now ({exc}). Check https://console.runpod.io/pods"
                ) from exc
            if found:
                for double in found[1:]:
                    terminate_pod(api_key, double["id"])
                print(f"[runpod] Found {name} as pod {found[0]['id']}; using it.", flush=True)
                return found[0]
    raise RuntimeError(f"RunPod did not create {name}: {error}")
