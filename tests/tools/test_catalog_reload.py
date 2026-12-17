"""A forced reload cannot publish a partial catalog or replace a working chat snapshot."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor, wait
from threading import Event
from types import SimpleNamespace

import pytest

from agent.tool_snapshot import refresh_agent_mcp_tools, restore_agent_tool_prefix
from tests.tools.plugin_sweep import NAME, TOOLSET, installed_probe, paused_reload
from tools import schemas
from tools.calls import handle_function_call


def catalog():
    return schemas.get_tool_definitions(enabled_toolsets=[TOOLSET], quiet_mode=True, skip_tool_search_assembly=True)


def names(items):
    return {item["function"]["name"] for item in items}


def test_cold_catalog_waits_out_the_sweep(tmp_path, monkeypatch):
    with installed_probe(tmp_path, monkeypatch) as manager, ThreadPoolExecutor(max_workers=1) as pool:
        started = Event()

        def read():
            started.set()
            return catalog()

        with paused_reload(manager, monkeypatch):
            future = pool.submit(read)
            assert started.wait(5)
            wait([future], timeout=1)
        assert NAME in names(future.result(timeout=5))
        assert NAME in names(catalog())


def test_refresh_during_reload_preserves_chat_and_event_loop(tmp_path, monkeypatch):
    async def refresh():
        return refresh_agent_mcp_tools(agent, preserve_prefix=True)

    with installed_probe(tmp_path, monkeypatch) as manager:
        initial = catalog()
        assert NAME in names(initial)
        agent = SimpleNamespace(tools=initial, valid_tool_names=names(initial), enabled_toolsets=[TOOLSET])
        with paused_reload(manager, monkeypatch):
            assert asyncio.run(refresh()) == set()
            assert agent.tools is initial and NAME in agent.valid_tool_names
        manager.unload("probe")
        refresh_agent_mcp_tools(agent, preserve_prefix=True)
        assert NAME not in agent.valid_tool_names


def test_discard_a_build_straddling_reload_before_memoization(tmp_path, monkeypatch):
    with installed_probe(tmp_path, monkeypatch) as manager:
        schemas._clear_tool_defs_cache()
        compute = schemas._compute_tool_definitions
        attempts = []

        def overlap(*args, **kwargs):
            attempts.append(1)
            if len(attempts) == 1:
                manager.discover_and_load(force=True)
                return []
            return compute(*args, **kwargs)

        monkeypatch.setattr(schemas, "_compute_tool_definitions", overlap)
        assert NAME in names(catalog())
        assert NAME in names(catalog())
        assert len(attempts) == 2
        assert all(NAME in names(defs) for defs in schemas._tool_defs_cache.values())


def test_repeated_overlap_is_bounded(tmp_path, monkeypatch):
    with installed_probe(tmp_path, monkeypatch) as manager:
        schemas._clear_tool_defs_cache()
        attempts = []

        def overlap(*args, **kwargs):
            attempts.append(1)
            manager.discover_and_load(force=True)
            return []

        monkeypatch.setattr(schemas, "_compute_tool_definitions", overlap)
        with pytest.raises(RuntimeError, match="discovery"):
            catalog()
        assert len(attempts) == 2
        assert not schemas._tool_defs_cache


def test_reentrant_lookup_does_not_publish_an_empty_catalog(tmp_path, monkeypatch):
    with installed_probe(tmp_path, monkeypatch) as manager:
        load = manager._discover_and_load_inner
        seen = []

        def observe():
            seen.append(json.loads(handle_function_call("tool_search", {"queries": [NAME]}, enabled_toolsets=[TOOLSET])))
            return load()

        monkeypatch.setattr(manager, "_discover_and_load_inner", observe)
        manager.discover_and_load(force=True)
        assert seen[0]["code"] == "PLUGIN_RELOADING"
        assert seen[0]["execution_started"] is False
        assert NAME in names(catalog())


def test_restore_during_reload_leaves_the_fresh_snapshot_alone(tmp_path, monkeypatch):
    async def restore():
        return restore_agent_tool_prefix(agent, [NAME])

    with installed_probe(tmp_path, monkeypatch) as manager:
        initial = catalog()
        agent = SimpleNamespace(tools=initial, valid_tool_names=names(initial), enabled_toolsets=[TOOLSET])
        with paused_reload(manager, monkeypatch):
            assert asyncio.run(restore()) is False
            assert agent.tools is initial and NAME in agent.valid_tool_names


def test_refresh_abandons_an_overlapping_membership_read(tmp_path, monkeypatch):
    with installed_probe(tmp_path, monkeypatch) as manager:
        initial = catalog()
        agent = SimpleNamespace(tools=initial, valid_tool_names=names(initial), enabled_toolsets=[TOOLSET])
        monkeypatch.setattr(schemas, "get_tool_definitions", lambda **kw: [])

        def reload_before_publication():
            manager.discover_and_load(force=True)
            return []

        monkeypatch.setattr(schemas.registry, "get_all_entries", reload_before_publication)
        assert refresh_agent_mcp_tools(agent, preserve_prefix=True, enabled_override=["file"],
                                       disabled_override=[TOOLSET]) == set()
        assert agent.tools is initial and NAME in agent.valid_tool_names
        assert agent.enabled_toolsets == [TOOLSET]
        assert not getattr(agent, "disabled_toolsets", None)


def test_failed_sweep_cannot_be_cached_as_a_valid_empty_selection(tmp_path, monkeypatch):
    with installed_probe(tmp_path, monkeypatch) as manager:
        def fail():
            raise RuntimeError("fixture discovery failure")

        with monkeypatch.context() as patch:
            patch.setattr(manager, "_discover_and_load_inner", fail)
            with pytest.raises(RuntimeError, match="fixture discovery failure"):
                manager.discover_and_load(force=True)
        with pytest.raises(schemas.ToolCatalogUnavailable):
            catalog()
        manager.discover_and_load(force=True)
        assert NAME in names(catalog())


def test_profile_reload_does_not_block_another_catalog(tmp_path, monkeypatch):
    async def read():
        return catalog()

    with installed_probe(tmp_path / "one", monkeypatch) as first:
        with monkeypatch.context() as other, installed_probe(tmp_path / "two", other):
            with paused_reload(first, monkeypatch):
                assert NAME in names(asyncio.run(read()))
