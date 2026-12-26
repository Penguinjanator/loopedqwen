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


class PodGuard:
    """Knows every pod a launcher created, from the moment of creation.

    A pod leaves the guard only when RunPod confirmed that it is gone. close() belongs in the
    launcher's outer `finally:` and terminates whatever is left, also after Ctrl-C.
    """

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self.pods: list[str] = []

    def add(self, pod_id: str) -> None:
        if pod_id not in self.pods:
            self.pods.append(pod_id)

    def forget(self, pod_id: str) -> None:
        if pod_id in self.pods:
            self.pods.remove(pod_id)

    def terminate(self, pod_id: str) -> bool:
        """Terminate a pod; a failure is reported and tried again by tidy() and close()."""
        try:
            terminate_pod(self.api_key, pod_id)
        except Exception as exc:
            print(f"[CRITICAL] Could not terminate pod {pod_id} yet, it is still billing: {exc}", flush=True)
            return False
        self.forget(pod_id)
        return True

    def _add_strays(self) -> None:
        """Pick up pods of this run whose id never reached the launcher."""
        for pod in list_pods(self.api_key):
            if f"-{RUN_TAG}-" in (pod.get("name") or ""):
                self.add(pod["id"])

    def tidy(self, *in_use: str) -> None:
        """Terminate every pod of this run except those in use."""
        try:
            self._add_strays()
        except Exception as exc:
            print(f"[runpod] Could not list pods ({exc}); will look again at the end.", flush=True)
        for pod_id in [p for p in self.pods if p not in in_use]:
            self.terminate(pod_id)

    def close(self) -> None:
        """Terminate every pod of this run, check that they are gone, and say so if one is not."""
        try:
            for _ in range(3):
                for pod_id in list(self.pods):
                    self.terminate(pod_id)
                time.sleep(4)
                try:
                    self._add_strays()
                except Exception as exc:
                    print(f"[CRITICAL] Could not check that no pod of this run is left: {exc}", flush=True)
                    continue
                if not self.pods:
                    break
        finally:
            self.report()

    def report(self) -> None:
        for pod_id in self.pods:
            print(
                f"[CRITICAL] Pod {pod_id} is STILL RUNNING AND BILLING. "
                "Terminate it by hand: https://console.runpod.io/pods",
                flush=True,
            )

    def exit_code(self, rc: int) -> int:
        """Call last: repeats the warning below all other output and never reports success over it."""
        self.report()
        return (rc or 5) if self.pods else rc
