"""Background travel searches shared by the Streamlit sessions."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from safestay.http import HttpCache, ServiceError
from safestay.tasks import Results, Section, TeamTasks

_WORKERS = 2
_executor = ThreadPoolExecutor(max_workers=_WORKERS, thread_name_prefix="map-quotes")
_in_flight = {}
_lock = Lock()


def _start_update(key, work):
    with _lock:
        for old_key in list(_in_flight):
            if _in_flight[old_key].done():
                del _in_flight[old_key]
        if key in _in_flight:
            return _in_flight[key]
        if len(_in_flight) >= _WORKERS:
            raise ServiceError("Other live searches are in progress. Saved results are shown below. Try again shortly.")
        future = _executor.submit(work)
        _in_flight[key] = future
        return future


def start_map_update(trip):
    task = dict(trip, background_quotes=True)
    return _start_update(("map", json.dumps(task, sort_keys=True)),
                         lambda: TeamTasks(HttpCache()).map(task))


def start_chat_quote_update(trip, intents):
    task = dict(trip, background_quotes=True)

    def load():
        tasks = TeamTasks(HttpCache())
        result = Results()
        for intent in intents:
            try:
                result.sections.extend(tasks.run(intent, task).sections)
            except (ServiceError, OSError) as error:
                result.sections.append(Section("Hotel quotes", [], [], str(error)))
        return result

    return _start_update((intents, json.dumps(task, sort_keys=True)), load)
