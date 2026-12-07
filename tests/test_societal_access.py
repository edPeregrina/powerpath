import math
import warnings
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, Polygon, box
from config import get_config

import src.island_analysis as island_analysis
import src.impacts as impacts_module
import src.simulation as simulation_module
from src.adaptation import simulate_asset_damage_recovery_access_breakdown_ema
from src.caching import (
    create_island_cache_key,
    flush_dirty_caches,
    get_asset_centroid_hash,
    load_simulation_caches,
    save_simulation_caches,
)
from src.simulation import simulate_asset_damage_recovery_access_breakdown
from src.realized_state_cache import REALIZED_STATE_CACHE_SCHEMA_VERSION
from src.societal_access import (
    POPULATION_GROUP_COLUMNS,
    _aggregate_population_by_island,
    _build_population_value_arrays,
    apply_population_to_allocations,
    build_allocation_cache_key,
    build_origin_island_allocations,
    clip_population_to_service_area,
    get_or_build_allocation,
    list_societal_metric_names,
    postprocess_societal_access_results,
)


def _make_islands_gdf():
    return gpd.GeoDataFrame(
        {"island_id": [1, 2]},
        geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10)],
        crs="EPSG:28992",
    )


def _make_population_gdf():
    return gpd.GeoDataFrame(
        {
            "cell_id": ["split", "inside_1", "near_2", "far"],
            "aantal_inwoners": [100, 50, 30, 20],
            "aantal_inwoners_65_jaar_en_ouder": [20, 10, 6, 4],
            "aantal_inwoners_0_tot_15_jaar": [25, 10, 5, 2],
            "aantal_inwoners_25_tot_45_jaar": [40, 20, 10, 5],
        },
        geometry=[
            box(8, 2, 12, 6),
            box(1, 1, 4, 4),
            box(20.5, 1, 21.5, 2),
            box(100, 100, 101, 101),
        ],
        crs="EPSG:28992",
    )


def test_default_config_uses_healthcare_function_categories():
    config = get_config()
    taxonomy = config["service_node_config"]["taxonomy"]
    assert taxonomy["ems"] == "ems"
    assert taxonomy["hospital"] == "hospital"
    assert taxonomy["primary_care"] == "primary_care"
    assert taxonomy["pharmacy"] == "pharmacy"


def test_build_origin_island_allocations_covers_intersection_nearest_and_unassigned():
    islands = _make_islands_gdf()
    pop = _make_population_gdf()

    allocation_df = build_origin_island_allocations(
        pop,
        cell_id_column="cell_id",
        islands_gdf=islands,
        nearest_max_distance=2.0,
        road_state_key="roads_a",
    )

    split_rows = allocation_df[allocation_df["cell_id"] == "split"].sort_values("island_id")
    assert len(split_rows) == 2
    assert split_rows["allocation_method"].tolist() == ["intersection", "intersection"]
    assert split_rows["allocation_fraction"].sum() == pytest.approx(1.0)
    assert split_rows["allocation_fraction"].tolist() == pytest.approx([0.5, 0.5])

    near_row = allocation_df[allocation_df["cell_id"] == "near_2"].iloc[0]
    assert near_row["island_id"] == 2
    assert near_row["allocation_method"] == "nearest_island"

    far_row = allocation_df[allocation_df["cell_id"] == "far"].iloc[0]
    assert far_row["island_id"] == -1
    assert far_row["allocation_method"] == "unassigned"


def test_apply_population_to_allocations_weights_and_sanitises_values():
    pop = _make_population_gdf().copy()
    pop.loc[0, "aantal_inwoners_65_jaar_en_ouder"] = -5
    pop["aantal_inwoners"] = pop["aantal_inwoners"].astype(object)
    pop.loc[1, "aantal_inwoners"] = "suppressed"

    allocation_df = pd.DataFrame(
        {
            "cell_id": ["split", "split", "inside_1"],
            "island_id": [1, 2, 1],
            "allocation_fraction": [0.25, 0.75, 1.0],
            "allocation_method": ["intersection", "intersection", "intersection"],
        }
    )

    merged = apply_population_to_allocations(allocation_df, pop, "cell_id")
    split_island_2 = merged[(merged["cell_id"] == "split") & (merged["island_id"] == 2)].iloc[0]
    assert split_island_2["total_weighted"] == pytest.approx(75.0)
    assert split_island_2["elderly_weighted"] == 0.0
    inside_1 = merged[merged["cell_id"] == "inside_1"].iloc[0]
    assert inside_1["aantal_inwoners"] == 0.0


def test_get_or_build_allocation_uses_cache_key():
    islands = _make_islands_gdf()
    pop = _make_population_gdf()
    cache = {}

    alloc_1, key_1, updated_1 = get_or_build_allocation(cache, pop, "cell_id", islands, road_state_key="roads_a")
    alloc_2, key_2, updated_2 = get_or_build_allocation(cache, pop, "cell_id", islands, road_state_key="roads_a")
    changed_key = build_allocation_cache_key(pop, "cell_id", islands, road_state_key="roads_b")

    assert updated_1 is True
    assert updated_2 is False
    assert key_1 == key_2
    assert key_1 in cache
    assert alloc_1.equals(alloc_2)
    assert changed_key != key_1


def test_island_cache_key_includes_non_default_road_exemptions():
    default_key = create_island_cache_key("EV0_ma", 0.2, "assets")
    all_exempt = dict(exempt_motorways=True, exempt_bridges=True, exempt_tunnels=True)
    assert create_island_cache_key("EV0_ma", 0.2, "assets", exemptions=all_exempt) == default_key

    tunnels_cut = create_island_cache_key(
        "EV0_ma", 0.2, "assets", exemptions={**all_exempt, "exempt_tunnels": False}
    )
    bridges_cut = create_island_cache_key(
        "EV0_ma", 0.2, "assets", exemptions={**all_exempt, "exempt_bridges": False}
    )
    assert len({default_key, tunnels_cut, bridges_cut}) == 3


def test_island_cache_key_includes_l2_road_adaptation():
    l2 = gpd.GeoDataFrame(
        {"depth_red": [0.5]},
        geometry=[box(0, 0, 5, 5)],
        crs="EPSG:28992",
    )

    baseline_key = create_island_cache_key("EV0_ma", 0.2, "assets")
    l2_key = create_island_cache_key(
        "EV0_ma",
        0.2,
        "assets",
        l2_asset_geojson=l2,
        l2_active_timesteps=[0, 24],
    )
    other_timesteps_key = create_island_cache_key(
        "EV0_ma",
        0.2,
        "assets",
        l2_asset_geojson=l2,
        l2_active_timesteps=[48],
    )
    same_bounds_l2 = gpd.GeoDataFrame(
        {"depth_red": [0.5]},
        geometry=[Polygon([(0, 0), (5, 0), (5, 5), (0, 0)])],
        crs="EPSG:28992",
    )
    other_geometry_key = create_island_cache_key(
        "EV0_ma",
        0.2,
        "assets",
        l2_asset_geojson=same_bounds_l2,
        l2_active_timesteps=[0, 24],
    )

    assert l2_key != baseline_key
    assert other_timesteps_key != l2_key
    assert other_geometry_key != l2_key


def test_filter_hazard_graph_rejects_l2_kwarg():
    """L2 (asset-level) adaptations must never be applied to road edges, even
    when their geometry spatially overlaps a road. ``filter_hazard_graph``
    does not accept an ``l2_asset_geojson`` kwarg at all, making this
    structurally impossible rather than merely unused."""
    nx = pytest.importorskip("networkx")
    from src.road_islands import filter_hazard_graph

    graph = nx.Graph()
    graph.add_node(1, x=0.0, y=0.0)
    graph.add_node(2, x=1.0, y=0.0)
    graph.add_edge(
        1,
        2,
        geometry=LineString([(0, 0), (1, 0)]),
        EV0_ma=0.3,
    )
    l2 = gpd.GeoDataFrame(
        {"depth_red": [0.2]},
        geometry=[box(-0.1, -0.1, 1.1, 0.1)],
        crs="EPSG:4326",
    )

    with pytest.raises(TypeError):
        filter_hazard_graph(graph.copy(), 0.2, "EV0_ma", l2_asset_geojson=l2)


@pytest.mark.parametrize(
    "flag, attrs",
    [
        ("exempt_motorways", {"highway": "motorway"}),
        ("exempt_bridges", {"bridge": "yes"}),
        ("exempt_tunnels", {"tunnel": "yes"}),
    ],
)
def test_filter_hazard_graph_exemption_flags(flag, attrs):
    nx = pytest.importorskip("networkx")
    from src.road_islands import filter_hazard_graph

    def build():
        g = nx.Graph()
        for i in range(4):
            g.add_node(i, x=float(i), y=0.0)
        g.add_edge(0, 1, geometry=LineString([(0, 0), (1, 0)]), EV0_ma=0.0)
        g.add_edge(1, 2, geometry=LineString([(1, 0), (2, 0)]), EV0_ma=0.9, **attrs)
        g.add_edge(2, 3, geometry=LineString([(2, 0), (3, 0)]), EV0_ma=0.9, protected="yes")
        return g

    default = filter_hazard_graph(build(), 0.2, "EV0_ma")
    assert default.has_edge(1, 2)
    off = filter_hazard_graph(build(), 0.2, "EV0_ma", **{flag: False})
    assert not off.has_edge(1, 2)
    assert off.has_edge(2, 3)  # explicit 'protected' tag stays exempt
    others = {"exempt_motorways", "exempt_bridges", "exempt_tunnels"} - {flag}
    still = filter_hazard_graph(build(), 0.2, "EV0_ma", **{o: False for o in others})
    assert still.has_edge(1, 2)


def test_exclude_state_and_movable_bridges():
    nx = pytest.importorskip("networkx")
    from src.caching import create_island_cache_key
    from src.road_islands import filter_hazard_graph

    def build(**attrs):
        g = nx.Graph()
        for i in range(3):
            g.add_node(i, x=float(i), y=0.0)
        g.add_edge(0, 1, geometry=LineString([(0, 0), (1, 0)]), EV0_ma=0.0)
        g.add_edge(1, 2, geometry=LineString([(1, 0), (2, 0)]), EV0_ma=0.0, **attrs)
        return g

    # exclude removes the class even on a dry edge; other classes are untouched
    assert not filter_hazard_graph(build(highway="motorway"), 0.2, "EV0_ma", exempt_motorways="exclude").has_edge(1, 2)
    assert filter_hazard_graph(build(bridge="yes"), 0.2, "EV0_ma", exempt_motorways="exclude").has_edge(1, 2)
    assert not filter_hazard_graph(build(tunnel="yes"), 0.2, "EV0_ma", exempt_tunnels="exclude").has_edge(1, 2)
    assert filter_hazard_graph(build(tunnel="building_passage"), 0.2, "EV0_ma", exempt_tunnels="exclude").has_edge(1, 2)

    # movable bridges follow exempt_bridges unless set separately
    flooded = dict(EV0_ma=0.9)
    for bridge, flag, kept in [
        ("movable", {"exempt_bridges": False}, False),
        ("movable", {"exempt_bridges": False, "exempt_movable_bridges": True}, True),
        ("yes", {"exempt_movable_bridges": False}, True),
        ("movable", {"exempt_movable_bridges": False}, False),
        ("yes", {"exempt_bridges": "exclude"}, False),
        ("movable", {"exempt_movable_bridges": "exclude"}, False),
    ]:
        g = build(bridge=bridge)
        g[1][2].update(flooded if "exempt_movable_bridges" in flag or "exempt_bridges" in flag else {})
        assert filter_hazard_graph(g, 0.2, "EV0_ma", **flag).has_edge(1, 2) is kept, (bridge, flag)

    default = create_island_cache_key("col", 0.2, "assets", exemptions={"exempt_motorways": True})
    assert create_island_cache_key("col", 0.2, "assets", exemptions={"exempt_motorways": "exclude"}) \
        == default + "_noexempt-motorways-excluded"
    assert island_analysis._road_exemption_kwargs({"simulation_config": {}}).get("exempt_movable_bridges") is None
    assert "exempt_movable_bridges" not in island_analysis._road_exemption_kwargs({"simulation_config": {}})


def test_nearest_road_rfids_picks_closest_within_radius():
    roads = gpd.GeoDataFrame(
        {"rfid": [10, 20]},
        geometry=[LineString([(0, 0), (100, 0)]), LineString([(0, 50), (100, 50)])],
        crs="EPSG:28992",
    )
    assets = gpd.GeoDataFrame(
        {"type": ["a", "a", "a"]},
        geometry=[Point(50, 10), Point(50, 45), Point(500, 500)],
        crs="EPSG:28992",
    )
    result = island_analysis.nearest_road_rfids(assets, roads, search_radius=100)
    assert result.tolist() == [10, 20, -1]
    assert result.index.tolist() == assets.index.tolist()


def test_bridge_and_tunnel_classes():
    from src.road_islands import bridge_class, tunnel_class

    assert [bridge_class(v) for v in
            [None, float("nan"), "no", "yes", "viaduct", "trestle", "movable",
             ["yes", "movable"], ["viaduct", "movable"], ["yes", "viaduct"]]] == [
        None, None, None, "fixed", "fixed", "fixed", "movable", "movable", "movable", "fixed"]
    assert [tunnel_class(v) for v in
            [None, float("nan"), "yes", "covered", "building_passage", ["building_passage", "yes"]]] == [
        None, None, "tunnel", "tunnel", None, "tunnel"]


def test_nearest_road_rfids_snaps_unmatched_assets_within_cap():
    roads = gpd.GeoDataFrame(
        {"rfid": [10, 20]},
        geometry=[LineString([(0, 0), (100, 0)]), LineString([(0, 500), (100, 500)])],
        crs="EPSG:28992",
    )
    assets = gpd.GeoDataFrame(
        {"type": ["a", "a", "a"]},
        geometry=[Point(50, 10), Point(50, 150), Point(50, 1000)],
        crs="EPSG:28992",
    )
    default = island_analysis.nearest_road_rfids(assets, roads, search_radius=100)
    assert default.tolist() == [10, -1, -1]
    snapped = island_analysis.nearest_road_rfids(assets, roads, search_radius=100, snap_radius=200)
    assert snapped.tolist() == [10, 10, -1]


def test_adaptation_geodataframe_is_not_mutated():
    from src.adaptation import build_l1_l2_reduction_array

    assets = gpd.GeoDataFrame(
        {"type": ["hospital"]},
        geometry=[Point(0, 0)],
        crs="EPSG:28992",
    )
    adaptation = gpd.GeoDataFrame(
        geometry=[box(-1, -1, 1, 1)],
        crs="EPSG:28992",
    )

    build_l1_l2_reduction_array(
        assets,
        l1_area_geojson=adaptation,
        l1_active_timesteps=[0],
        hazard_maps=["unused"],
        major_timestep=1,
    )

    assert "depth_red" not in adaptation.columns


def test_societal_allocation_cache_uses_simulation_cache_pickle(tmp_path):
    allocation_df = build_origin_island_allocations(
        _make_population_gdf(),
        cell_id_column="cell_id",
        islands_gdf=_make_islands_gdf(),
        road_state_key="roads_a",
    )
    cache = {"allocation_key": allocation_df}

    saved = save_simulation_caches(
        {"societal_allocation_cache": cache},
        tmp_path,
        hazard_dir="hazard_a",
    )
    loaded = load_simulation_caches(tmp_path, hazard_dir="hazard_a")

    assert (
        tmp_path / "societal_allocation_cache_hazard_a.pkl"
    ).exists()
    assert saved["societal_allocation_cache"]["count"] == 1
    assert loaded["societal_allocation_cache"]["allocation_key"].equals(
        allocation_df
    )
    assert (
        loaded["societal_allocation_cache"]["allocation_key"].attrs
        == allocation_df.attrs
    )


def test_island_cache_remains_lightweight_without_islands_gdf(tmp_path, monkeypatch):
    config = get_config(
        root_dir=tmp_path,
        hazard_dir_override=tmp_path / "hazard_case",
    )
    config["simulation_config"]["verbose"] = False

    temp_gdf = gpd.GeoDataFrame(
        {
            "type": ["msls", "hospital"],
            "access_rfid": [10, 10],
        },
        geometry=[Point(0, 0), Point(1, 1)],
        crs="EPSG:28992",
    )

    monkeypatch.setattr(
        island_analysis,
        "compute_island_geodataframe_from_graph",
        lambda *args, **kwargs: gpd.GeoDataFrame(
            {
                "rfid": [10],
                "island_id": [1],
                "length_m": [100.0],
            },
            geometry=[LineString([(0, 0), (10, 0)])],
            crs="EPSG:28992",
        ),
    )

    island_cache = {}
    asset_island_ids, rfids_islands = island_analysis.match_island_ids_assets(
        temp_gdf,
        boundary_asset_indices=[],
        boundary_islands_rfids=[],
        hazard_threshold=0.2,
        hazard_column="EV0_ma",
        config=config,
        island_cache=island_cache,
        cache_dir=config["interim_dir"],
        hazard_dir=config["hazard_dir"],
    )

    cache_key = create_island_cache_key(
        "EV0_ma",
        0.2,
        get_asset_centroid_hash(temp_gdf),
    )
    assert asset_island_ids.tolist() == [1, 1]
    assert rfids_islands == {10: 1}
    assert set(island_cache[cache_key].keys()) == {"island_ids", "rfids_islands"}
    assert "islands_gdf" not in island_cache[cache_key]


def test_match_island_ids_assets_cache_hit_with_cached_allocation_skips_graph(
    tmp_path, monkeypatch, capsys
):
    config = get_config(
        root_dir=tmp_path,
        hazard_dir_override=tmp_path / "hazard_case",
    )
    config["simulation_config"]["verbose"] = True

    temp_gdf = gpd.GeoDataFrame(
        {
            "type": ["msls", "hospital"],
            "access_rfid": [10, 10],
        },
        geometry=[Point(0, 0), Point(1, 1)],
        crs="EPSG:28992",
    )
    cache_key = create_island_cache_key(
        "EV0_ma",
        0.2,
        get_asset_centroid_hash(temp_gdf),
    )
    island_cache = {
        cache_key: {
            "island_ids": np.array([1, 1], dtype=int),
            "rfids_islands": {10: 1},
        }
    }

    pop = _make_population_gdf().iloc[:1].copy()
    allocation_df = build_origin_island_allocations(
        pop,
        cell_id_column="cell_id",
        islands_gdf=_make_islands_gdf(),
        road_state_key=cache_key,
    )
    allocation_cache = {"allocation_key": allocation_df}

    compute_calls = {"count": 0}
    save_calls = {"count": 0}

    def _unexpected_compute(*args, **kwargs):
        compute_calls["count"] += 1
        raise AssertionError("Graph reconstruction should not run on allocation cache hit")

    def _unexpected_save(*args, **kwargs):
        save_calls["count"] += 1
        raise AssertionError("Island cache should not be rewritten on cache hit")

    monkeypatch.setattr(
        island_analysis,
        "compute_island_geodataframe_from_graph",
        _unexpected_compute,
    )
    monkeypatch.setattr(island_analysis, "save_island_cache", _unexpected_save)

    asset_island_ids, rfids_islands = island_analysis.match_island_ids_assets(
        temp_gdf,
        boundary_asset_indices=[],
        boundary_islands_rfids=[],
        hazard_threshold=0.2,
        hazard_column="EV0_ma",
        config=config,
        island_cache=island_cache,
        cache_dir=config["interim_dir"],
        hazard_dir=config["hazard_dir"],
        societal_allocation_cache=allocation_cache,
        pop_grid_gdf=pop,
        cell_id_column="cell_id",
    )

    output = capsys.readouterr().out
    assert compute_calls["count"] == 0
    assert save_calls["count"] == 0
    assert "Island cache hit" in output
    assert "Societal allocation cache hit" in output
    assert "Skipping hazard graph reconstruction" in output
    assert asset_island_ids.tolist() == [1, 1]
    assert rfids_islands == {10: 1}


def test_match_island_ids_assets_cache_hit_missing_allocation_builds_once(
    tmp_path, monkeypatch
):
    config = get_config(
        root_dir=tmp_path,
        hazard_dir_override=tmp_path / "hazard_case",
    )
    config["simulation_config"]["verbose"] = False

    temp_gdf = gpd.GeoDataFrame(
        {
            "type": ["msls", "hospital"],
            "access_rfid": [10, 10],
        },
        geometry=[Point(0, 0), Point(1, 1)],
        crs="EPSG:28992",
    )
    cache_key = create_island_cache_key(
        "EV0_ma",
        0.2,
        get_asset_centroid_hash(temp_gdf),
    )
    island_cache = {
        cache_key: {
            "island_ids": np.array([1, 1], dtype=int),
            "rfids_islands": {10: 1},
        }
    }
    pop = _make_population_gdf().iloc[:1].copy()
    allocation_cache = {}

    compute_calls = {"count": 0}
    save_calls = {"count": 0}

    def _mock_compute(*args, **kwargs):
        compute_calls["count"] += 1
        return gpd.GeoDataFrame(
            {"rfid": [10], "island_id": [1], "length_m": [100.0]},
            geometry=[LineString([(0, 0), (10, 0)])],
            crs="EPSG:28992",
        )

    monkeypatch.setattr(
        island_analysis,
        "compute_island_geodataframe_from_graph",
        _mock_compute,
    )
    monkeypatch.setattr(
        island_analysis,
        "save_island_cache",
        lambda *args, **kwargs: save_calls.__setitem__("count", save_calls["count"] + 1),
    )

    for _ in range(2):
        asset_island_ids, rfids_islands = island_analysis.match_island_ids_assets(
            temp_gdf,
            boundary_asset_indices=[],
            boundary_islands_rfids=[],
            hazard_threshold=0.2,
            hazard_column="EV0_ma",
            config=config,
            island_cache=island_cache,
            cache_dir=config["interim_dir"],
            hazard_dir=config["hazard_dir"],
            societal_allocation_cache=allocation_cache,
            pop_grid_gdf=pop,
            cell_id_column="cell_id",
        )
        assert asset_island_ids.tolist() == [1, 1]
        assert rfids_islands == {10: 1}

    assert compute_calls["count"] == 1
    assert save_calls["count"] == 0
    assert len(allocation_cache) == 1


def test_match_island_ids_assets_repeated_run_reuses_island_and_allocation_caches(
    tmp_path, monkeypatch
):
    config = get_config(
        root_dir=tmp_path,
        hazard_dir_override=tmp_path / "hazard_case",
    )
    config["simulation_config"]["verbose"] = False

    temp_gdf = gpd.GeoDataFrame(
        {
            "type": ["msls", "hospital"],
            "access_rfid": [10, 10],
        },
        geometry=[Point(0, 0), Point(1, 1)],
        crs="EPSG:28992",
    )
    island_cache = {}
    pop = _make_population_gdf().iloc[:1].copy()
    allocation_cache = {}

    compute_calls = {"count": 0}
    save_calls = {"count": 0}

    def _mock_compute(*args, **kwargs):
        compute_calls["count"] += 1
        return gpd.GeoDataFrame(
            {"rfid": [10], "island_id": [1], "length_m": [100.0]},
            geometry=[LineString([(0, 0), (10, 0)])],
            crs="EPSG:28992",
        )

    monkeypatch.setattr(
        island_analysis,
        "compute_island_geodataframe_from_graph",
        _mock_compute,
    )
    monkeypatch.setattr(
        island_analysis,
        "save_island_cache",
        lambda *args, **kwargs: save_calls.__setitem__("count", save_calls["count"] + 1),
    )

    for _ in range(2):
        asset_island_ids, rfids_islands = island_analysis.match_island_ids_assets(
            temp_gdf,
            boundary_asset_indices=[],
            boundary_islands_rfids=[],
            hazard_threshold=0.2,
            hazard_column="EV0_ma",
            config=config,
            island_cache=island_cache,
            cache_dir=config["interim_dir"],
            hazard_dir=config["hazard_dir"],
            societal_allocation_cache=allocation_cache,
            pop_grid_gdf=pop,
            cell_id_column="cell_id",
        )
        assert asset_island_ids.tolist() == [1, 1]
        assert rfids_islands == {10: 1}

    assert compute_calls["count"] == 1
    # save_island_cache is batched (save_cache_if_due): a single miss does
    # not trigger an immediate save anymore.
    assert save_calls["count"] == 0
    assert len(island_cache) == 1
    assert len(allocation_cache) == 1

    # flush_dirty_caches forces any still-pending batch to persist (e.g. at
    # the end of a run), so the one pending miss above is now saved.
    flush_dirty_caches({
        ("island_cache", config["hazard_dir"]): lambda: island_analysis.save_island_cache(
            island_cache, config["interim_dir"], config["hazard_dir"]
        ),
    })
    assert save_calls["count"] == 1


def test_postprocess_societal_access_results_uses_cached_allocations():
    islands = _make_islands_gdf()
    pop = _make_population_gdf().iloc[:2].copy()
    allocation_df = build_origin_island_allocations(
        pop,
        cell_id_column="cell_id",
        islands_gdf=islands,
        nearest_max_distance=2.0,
        road_state_key="0",
    )
    cache = {"k": allocation_df}

    gdf_assets = gpd.GeoDataFrame(
        {"type": ["hospital", "school", "fire_station"]},
        geometry=[Point(1, 1), Point(12, 1), Point(11, 1)],
        crs="EPSG:28992",
    )
    summary_results = [{"timestep": 0, "map": 0}]
    detailed_results = [{
        "timestep": 0,
        "map": 0,
        "road_state_key": "0",
        "operational": np.array([True, False, True]),
        "island_id": np.array([1, 2, 2]),
    }]

    updated_summary, updated_cache = postprocess_societal_access_results(
        summary_results=summary_results,
        detailed_results=detailed_results,
        gdf_assets=gdf_assets,
        pop_grid_gdf=pop,
        cell_id_column="cell_id",
        allocation_cache=cache,
        all_functions=["education", "emergency_response", "hospital"],
        nearest_max_distance=2.0,
    )

    row = updated_summary[0]
    assert row["societal_total_population__total"] == pytest.approx(150.0)
    assert row["societal_access_pct__hospital__total"] == pytest.approx(66.67, abs=0.01)
    assert row["societal_access_pct__education__total"] == pytest.approx(0.0)
    assert row["societal_access_pct__emergency_response__total"] == pytest.approx(33.33, abs=0.01)
    assert updated_cache is cache


def test_postprocess_without_matching_allocation_emits_nan():
    pop = _make_population_gdf().iloc[:1].copy()
    gdf_assets = gpd.GeoDataFrame(
        {"type": ["hospital"]},
        geometry=[Point(1, 1)],
        crs="EPSG:28992",
    )
    summary_results = [{"timestep": 0, "map": 99}]
    detailed_results = [{"timestep": 0, "map": 99, "operational": [True], "island_id": [1]}]

    with pytest.warns(
        RuntimeWarning,
        match="road_state_key is absent",
    ):
        updated_summary, _ = postprocess_societal_access_results(
            summary_results=summary_results,
            detailed_results=detailed_results,
            gdf_assets=gdf_assets,
            pop_grid_gdf=pop,
            cell_id_column="cell_id",
            allocation_cache={},
            all_functions=["hospital"],
        )

    assert math.isnan(updated_summary[0]["societal_access_pct__hospital__total"])


def test_postprocess_does_not_reuse_another_road_state_allocation():
    pop = _make_population_gdf().iloc[:1].copy()
    allocation_df = build_origin_island_allocations(
        pop,
        cell_id_column="cell_id",
        islands_gdf=_make_islands_gdf(),
        road_state_key="roads_a",
    )
    gdf_assets = gpd.GeoDataFrame(
        {"type": ["hospital"]},
        geometry=[Point(1, 1)],
        crs="EPSG:28992",
    )
    summary_results = [{"timestep": 0, "map": 0}]
    detailed_results = [{
        "timestep": 0,
        "map": 0,
        "road_state_key": "roads_b",
        "operational": [True],
        "island_id": [1],
    }]

    updated_summary, _ = postprocess_societal_access_results(
        summary_results=summary_results,
        detailed_results=detailed_results,
        gdf_assets=gdf_assets,
        pop_grid_gdf=pop,
        cell_id_column="cell_id",
        allocation_cache={"allocation_key": allocation_df},
        all_functions=["hospital"],
    )

    assert math.isnan(
        updated_summary[0]["societal_access_pct__hospital__total"]
    )


def test_postprocess_does_not_reuse_another_population_grid_allocation():
    source_pop = _make_population_gdf().iloc[:1].copy()
    allocation_df = build_origin_island_allocations(
        source_pop,
        cell_id_column="cell_id",
        islands_gdf=_make_islands_gdf(),
        road_state_key="roads_a",
    )
    changed_pop = source_pop.copy()
    changed_pop.geometry = [box(2, 2, 4, 4)]
    gdf_assets = gpd.GeoDataFrame(
        {"type": ["hospital"]},
        geometry=[Point(1, 1)],
        crs="EPSG:28992",
    )
    summary_results = [{"timestep": 0, "map": 0}]
    detailed_results = [{
        "timestep": 0,
        "map": 0,
        "road_state_key": "roads_a",
        "operational": [True],
        "island_id": [1],
    }]

    updated_summary, _ = postprocess_societal_access_results(
        summary_results=summary_results,
        detailed_results=detailed_results,
        gdf_assets=gdf_assets,
        pop_grid_gdf=changed_pop,
        cell_id_column="cell_id",
        allocation_cache={"allocation_key": allocation_df},
        all_functions=["hospital"],
    )

    assert math.isnan(
        updated_summary[0]["societal_access_pct__hospital__total"]
    )


def test_list_societal_metric_names_contains_expected_patterns():
    names = list_societal_metric_names(
        ["hospital"],
        {"total": "aantal_inwoners", "elderly": "aantal_inwoners_65_jaar_en_ouder"},
    )
    assert "societal_access_pct__hospital__total" in names
    assert "societal_total_population__elderly" in names
    assert "societal_equity_absolute_gap__hospital__elderly" in names


# ---------------------------------------------------------------------------
# MSLS-only electricity access tests
# ---------------------------------------------------------------------------

def _make_mixed_assets_gdf():
    """Mixed LS, MS, and MSLS assets for taxonomy tests."""
    return gpd.GeoDataFrame(
        {"type": ["ls", "ms", "msls", "msls"]},
        geometry=[Point(1, 1), Point(5, 5), Point(9, 9), Point(12, 5)],
        crs="EPSG:28992",
    )


def test_postprocess_verbose_logs_asset_and_provider_scope(capsys):
    islands = _make_islands_gdf()
    pop = _make_population_gdf().iloc[:2].copy()
    allocation_cache = {}
    get_or_build_allocation(
        allocation_cache,
        pop,
        "cell_id",
        islands,
        road_state_key="roads_scope",
    )

    assets = gpd.GeoDataFrame(
        {"type": ["ls", "ms", "msls", "hospital"]},
        geometry=[Point(1, 1), Point(5, 5), Point(9, 9), Point(12, 5)],
        crs="EPSG:28992",
    )
    postprocess_societal_access_results(
        summary_results=[{"timestep": 0, "map": 0}],
        detailed_results=[{
            "timestep": 0,
            "map": 0,
            "road_state_key": "roads_scope",
            "operational": np.array([True, True, True, True]),
            "island_id": np.array([1, 1, 1, 2]),
        }],
        gdf_assets=assets,
        pop_grid_gdf=pop,
        cell_id_column="cell_id",
        allocation_cache=allocation_cache,
        taxonomy={"msls": "electricity", "hospital": "hospital"},
        all_functions=["electricity", "hospital"],
        verbose=True,
    )
    output = capsys.readouterr().out
    assert "Simulation assets: 4" in output
    assert "Asset counts by type:" in output
    assert "Electricity providers: 1 MSLS" in output
    assert "Hospital providers: 1" in output


def test_ls_and_ms_assets_do_not_provide_electricity_access():
    """LS and MS assets must not contribute electricity access."""
    islands = _make_islands_gdf()
    pop = _make_population_gdf().iloc[:2].copy()
    cache = {}
    get_or_build_allocation(cache, pop, "cell_id", islands, road_state_key="roads_ls_ms")

    ls_ms_assets = _make_mixed_assets_gdf()

    # Filter to msls only (empty)
    msls_services = ls_ms_assets.loc[ls_ms_assets["type"].eq("msls"), ["type", "geometry"]].copy()
    assert msls_services.empty is False  # we have msls assets in the full gdf

    # Use only ls/ms assets — no electricity should appear
    only_ls_ms = ls_ms_assets.loc[ls_ms_assets["type"].isin(["ls", "ms"])].copy()
    summary = [{"timestep": 0, "map": 0}]
    detailed = [{
        "timestep": 0,
        "map": 0,
        "road_state_key": "roads_ls_ms",
        "operational": np.array([True, True]),
        "island_id": np.array([1, 2]),
    }]

    updated, _ = postprocess_societal_access_results(
        summary_results=summary,
        detailed_results=detailed,
        gdf_assets=only_ls_ms,
        pop_grid_gdf=pop,
        cell_id_column="cell_id",
        allocation_cache=cache,
        taxonomy={"msls": "electricity"},
        asset_type_column="type",
        all_functions=["electricity"],
    )

    # island_function_map is empty because no msls assets exist
    # → access is 0 %
    assert updated[0]["societal_access_pct__electricity__total"] == pytest.approx(0.0)


def test_operational_msls_provides_electricity_access():
    """Operational MSLS assets grant electricity access to their road island."""
    islands = _make_islands_gdf()
    pop = _make_population_gdf().iloc[:2].copy()
    cache = {}
    get_or_build_allocation(cache, pop, "cell_id", islands, road_state_key="roads_msls_op")

    assets = _make_mixed_assets_gdf()  # has ls, ms, msls, msls
    summary = [{"timestep": 0, "map": 0}]
    detailed = [{
        "timestep": 0,
        "map": 0,
        "road_state_key": "roads_msls_op",
        "operational": np.array([False, False, True, True]),  # only msls operational
        "island_id": np.array([1, 2, 1, 2]),
    }]

    updated, _ = postprocess_societal_access_results(
        summary_results=summary,
        detailed_results=detailed,
        gdf_assets=assets,
        pop_grid_gdf=pop,
        cell_id_column="cell_id",
        allocation_cache=cache,
        taxonomy={"msls": "electricity"},
        asset_type_column="type",
        all_functions=["electricity"],
    )

    # Both islands have an operational MSLS asset, so all allocated population has access
    assert updated[0]["societal_access_pct__electricity__total"] == pytest.approx(100.0, abs=0.01)


def test_failed_msls_assets_remove_electricity_access():
    """When MSLS assets are non-operational, electricity access drops to zero."""
    islands = _make_islands_gdf()
    pop = _make_population_gdf().iloc[:2].copy()
    cache = {}
    get_or_build_allocation(cache, pop, "cell_id", islands, road_state_key="roads_fail")

    assets = _make_mixed_assets_gdf()
    summary = [{"timestep": 0, "map": 0}]
    detailed = [{
        "timestep": 0,
        "map": 0,
        "road_state_key": "roads_fail",
        "operational": np.array([False, False, False, False]),  # all failed
        "island_id": np.array([1, 2, 1, 2]),
    }]

    updated, _ = postprocess_societal_access_results(
        summary_results=summary,
        detailed_results=detailed,
        gdf_assets=assets,
        pop_grid_gdf=pop,
        cell_id_column="cell_id",
        allocation_cache=cache,
        taxonomy={"msls": "electricity"},
        asset_type_column="type",
        all_functions=["electricity"],
    )

    assert updated[0]["societal_access_pct__electricity__total"] == pytest.approx(0.0)


def test_electricity_access_uses_voronoi_service_areas_not_road_islands():
    islands = gpd.GeoDataFrame(
        {"island_id": [1]},
        geometry=[box(-10, -10, 210, 10)],
        crs="EPSG:28992",
    )
    pop = gpd.GeoDataFrame(
        {
            "cell_id": ["west", "east"],
            "aantal_inwoners": [100, 100],
            "aantal_inwoners_65_jaar_en_ouder": [20, 20],
            "aantal_inwoners_0_tot_15_jaar": [15, 15],
            "aantal_inwoners_25_tot_45_jaar": [40, 40],
        },
        geometry=[box(-5, -5, 5, 5), box(195, -5, 205, 5)],
        crs="EPSG:28992",
    )
    assets = gpd.GeoDataFrame(
        {"type": ["msls", "msls"]},
        geometry=[Point(0, 0), Point(200, 0)],
        crs="EPSG:28992",
    )
    allocation_cache = {}
    get_or_build_allocation(
        allocation_cache,
        pop,
        "cell_id",
        islands,
        road_state_key="roads_connected",
    )

    updated, _ = postprocess_societal_access_results(
        summary_results=[{"timestep": 0, "map": 0}],
        detailed_results=[{
            "timestep": 0,
            "map": 0,
            "road_state_key": "roads_connected",
            "operational": np.array([True, False]),
            "island_id": np.array([1, 1]),
        }],
        gdf_assets=assets,
        pop_grid_gdf=pop,
        cell_id_column="cell_id",
        allocation_cache=allocation_cache,
        taxonomy={"msls": "electricity"},
        all_functions=["electricity"],
    )

    assert updated[0]["societal_access_pct__electricity__total"] == pytest.approx(50.0)


def test_service_area_function_provider_types_can_override_default_functions():
    islands = gpd.GeoDataFrame(
        {"island_id": [1]},
        geometry=[box(-10, -10, 210, 10)],
        crs="EPSG:28992",
    )
    pop = gpd.GeoDataFrame(
        {
            "cell_id": ["west", "east"],
            "aantal_inwoners": [100, 100],
            "aantal_inwoners_65_jaar_en_ouder": [20, 20],
            "aantal_inwoners_0_tot_15_jaar": [15, 15],
            "aantal_inwoners_25_tot_45_jaar": [40, 40],
        },
        geometry=[box(-5, -5, 5, 5), box(195, -5, 205, 5)],
        crs="EPSG:28992",
    )
    assets = gpd.GeoDataFrame(
        {"type": ["hospital", "hospital"]},
        geometry=[Point(0, 0), Point(200, 0)],
        crs="EPSG:28992",
    )
    allocation_cache = {}
    get_or_build_allocation(
        allocation_cache,
        pop,
        "cell_id",
        islands,
        road_state_key="roads_connected_hospital",
    )
    common_kwargs = dict(
        summary_results=[{"timestep": 0, "map": 0}],
        detailed_results=[{
            "timestep": 0,
            "map": 0,
            "road_state_key": "roads_connected_hospital",
            "operational": np.array([True, False]),
            "island_id": np.array([1, 1]),
        }],
        gdf_assets=assets,
        pop_grid_gdf=pop,
        cell_id_column="cell_id",
        allocation_cache=allocation_cache,
        taxonomy={"hospital": "hospital"},
        all_functions=["hospital"],
    )

    updated_default, _ = postprocess_societal_access_results(**common_kwargs)
    assert updated_default[0]["societal_access_pct__hospital__total"] == pytest.approx(100.0)

    updated_override, _ = postprocess_societal_access_results(
        **{
            **common_kwargs,
            "summary_results": [{"timestep": 0, "map": 0}],
            "detailed_results": [{
                "timestep": 0,
                "map": 0,
                "road_state_key": "roads_connected_hospital",
                "operational": np.array([True, False]),
                "island_id": np.array([1, 1]),
            }],
        },
        service_area_function_provider_types={"hospital": frozenset({"hospital"})},
    )

    assert updated_override[0]["societal_access_pct__hospital__total"] == pytest.approx(50.0)


def test_postprocess_reuses_cached_voronoi_across_calls(monkeypatch, capsys):
    impacts_module._VORONOI_CACHE.clear()

    islands = gpd.GeoDataFrame(
        {"island_id": [1]},
        geometry=[box(-10, -10, 210, 210)],
        crs="EPSG:28992",
    )
    pop = gpd.GeoDataFrame(
        {
            "cell_id": ["center_a", "center_b"],
            "aantal_inwoners": [100, 100],
            "aantal_inwoners_65_jaar_en_ouder": [20, 20],
            "aantal_inwoners_0_tot_15_jaar": [15, 15],
            "aantal_inwoners_25_tot_45_jaar": [40, 40],
        },
        geometry=[
            box(95, 95, 100, 100),
            box(100, 100, 105, 105),
        ],
        crs="EPSG:28992",
    )
    assets = gpd.GeoDataFrame(
        {"type": ["msls", "msls", "msls", "msls", "msls"]},
        geometry=[
            Point(0, 0),
            Point(200, 0),
            Point(0, 200),
            Point(200, 200),
            Point(100, 100),
        ],
        crs="EPSG:28992",
    )
    allocation_cache = {}
    get_or_build_allocation(
        allocation_cache,
        pop,
        "cell_id",
        islands,
        road_state_key="roads_cached_voronoi",
    )

    original_voronoi = impacts_module.Voronoi
    build_calls = {"count": 0}

    def counting_voronoi(*args, **kwargs):
        build_calls["count"] += 1
        return original_voronoi(*args, **kwargs)

    monkeypatch.setattr(impacts_module, "Voronoi", counting_voronoi)

    kwargs = dict(
        summary_results=[{"timestep": 0, "map": 0}],
        detailed_results=[{
            "timestep": 0,
            "map": 0,
            "road_state_key": "roads_cached_voronoi",
            "operational": np.array([False, False, False, False, True]),
            "island_id": np.array([1, 1, 1, 1, 1]),
        }],
        gdf_assets=assets,
        pop_grid_gdf=pop,
        cell_id_column="cell_id",
        allocation_cache=allocation_cache,
        taxonomy={"msls": "electricity"},
        all_functions=["electricity"],
    )

    updated_first, _ = postprocess_societal_access_results(**kwargs)
    first_output = capsys.readouterr().out
    updated_second, _ = postprocess_societal_access_results(**kwargs)
    second_output = capsys.readouterr().out

    assert build_calls["count"] == 1
    assert len(impacts_module._VORONOI_CACHE) == 1
    assert updated_first[0]["societal_access_pct__electricity__total"] == pytest.approx(100.0)
    assert updated_second[0]["societal_access_pct__electricity__total"] == pytest.approx(100.0)
    assert "Sample points" not in first_output
    assert "Sample points" not in second_output


def test_electricity_metric_present_when_all_msls_providers_fail():
    """The 'electricity' key must be present even when every MSLS provider is down."""
    islands = _make_islands_gdf()
    pop = _make_population_gdf().iloc[:2].copy()
    cache = {}
    get_or_build_allocation(cache, pop, "cell_id", islands, road_state_key="roads_all_fail")

    assets = gpd.GeoDataFrame(
        {"type": ["msls"]},
        geometry=[Point(5, 5)],
        crs="EPSG:28992",
    )
    summary = [{"timestep": 0, "map": 0}]
    detailed = [{
        "timestep": 0,
        "map": 0,
        "road_state_key": "roads_all_fail",
        "operational": np.array([False]),
        "island_id": np.array([1]),
    }]

    updated, _ = postprocess_societal_access_results(
        summary_results=summary,
        detailed_results=detailed,
        gdf_assets=assets,
        pop_grid_gdf=pop,
        cell_id_column="cell_id",
        allocation_cache=cache,
        taxonomy={"msls": "electricity"},
        asset_type_column="type",
        all_functions=["electricity"],
    )

    row = updated[0]
    assert "societal_access_pct__electricity__total" in row
    assert row["societal_access_pct__electricity__total"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Strict road_state_key, islands_gdf_cache, distinct allocations
# ---------------------------------------------------------------------------

def test_postprocess_missing_road_state_key_emits_nan_and_warns():
    """Absent road_state_key must emit NaN (not reuse any cached allocation)."""
    pop = _make_population_gdf().iloc[:2].copy()
    allocation_df = build_origin_island_allocations(
        pop,
        cell_id_column="cell_id",
        islands_gdf=_make_islands_gdf(),
        road_state_key="roads_a",
    )
    gdf_assets = gpd.GeoDataFrame(
        {"type": ["hospital"]},
        geometry=[Point(1, 1)],
        crs="EPSG:28992",
    )
    summary_results = [{"timestep": 0, "map": 0}]
    detailed_results = [{
        "timestep": 0,
        "map": 0,
        # road_state_key deliberately absent
        "operational": [True],
        "island_id": [1],
    }]

    with pytest.warns(RuntimeWarning, match="road_state_key is absent"):
        updated_summary, _ = postprocess_societal_access_results(
            summary_results=summary_results,
            detailed_results=detailed_results,
            gdf_assets=gdf_assets,
            pop_grid_gdf=pop,
            cell_id_column="cell_id",
            allocation_cache={"k": allocation_df},
            all_functions=["hospital"],
        )

    assert math.isnan(updated_summary[0]["societal_access_pct__hospital__total"])


def test_postprocess_builds_allocation_from_islands_gdf_cache():
    """When islands_gdf_cache is provided, allocation is built on the fly."""
    islands = _make_islands_gdf()
    pop = _make_population_gdf().iloc[:2].copy()
    gdf_assets = gpd.GeoDataFrame(
        {"type": ["hospital", "school"]},
        geometry=[Point(1, 1), Point(12, 1)],
        crs="EPSG:28992",
    )
    summary_results = [{"timestep": 0, "map": 0}]
    detailed_results = [{
        "timestep": 0,
        "map": 0,
        "road_state_key": "roads_fresh",
        "operational": np.array([True, True]),
        "island_id": np.array([1, 2]),
    }]

    # Start with an empty allocation cache — the allocation must be built
    empty_cache: dict = {}
    updated_summary, updated_cache = postprocess_societal_access_results(
        summary_results=summary_results,
        detailed_results=detailed_results,
        gdf_assets=gdf_assets,
        pop_grid_gdf=pop,
        cell_id_column="cell_id",
        allocation_cache=empty_cache,
        all_functions=["hospital"],
        islands_gdf_cache={"roads_fresh": islands},
        nearest_max_distance=200.0,
    )

    row = updated_summary[0]
    # A numeric (non-NaN) result means the allocation was built successfully.
    assert not math.isnan(row["societal_access_pct__hospital__total"])
    # The new allocation must have been stored in the cache.
    assert len(updated_cache) == 1


def test_postprocess_distinct_allocations_for_different_road_states():
    """Baseline and adapted road states must produce separate cache entries."""
    islands_baseline = _make_islands_gdf()
    # Adapted state: second island geometry slightly shifted
    islands_adapted = gpd.GeoDataFrame(
        {"island_id": [1, 2]},
        geometry=[box(0, 0, 10, 10), box(11, 0, 21, 10)],
        crs="EPSG:28992",
    )
    pop = _make_population_gdf().iloc[:2].copy()
    gdf_assets = gpd.GeoDataFrame(
        {"type": ["hospital", "hospital"]},
        geometry=[Point(1, 1), Point(12, 1)],
        crs="EPSG:28992",
    )
    summary_results = [
        {"timestep": 0, "map": 0},
        {"timestep": 1, "map": 0},
    ]
    detailed_results = [
        {
            "timestep": 0,
            "map": 0,
            "road_state_key": "baseline_key",
            "operational": np.array([True, True]),
            "island_id": np.array([1, 2]),
        },
        {
            "timestep": 1,
            "map": 0,
            "road_state_key": "adapted_key",
            "operational": np.array([True, True]),
            "island_id": np.array([1, 2]),
        },
    ]
    islands_gdf_cache = {
        "baseline_key": islands_baseline,
        "adapted_key": islands_adapted,
    }

    _, updated_cache = postprocess_societal_access_results(
        summary_results=summary_results,
        detailed_results=detailed_results,
        gdf_assets=gdf_assets,
        pop_grid_gdf=pop,
        cell_id_column="cell_id",
        allocation_cache={},
        all_functions=["hospital"],
        islands_gdf_cache=islands_gdf_cache,
        nearest_max_distance=200.0,
    )

    # Two distinct road states must produce two distinct allocation entries.
    assert len(updated_cache) == 2
    keys = list(updated_cache.keys())
    assert keys[0] != keys[1]
    road_state_keys = [df.attrs.get("road_state_key") for df in updated_cache.values()]
    assert "baseline_key" in road_state_keys
    assert "adapted_key" in road_state_keys


def test_postprocess_missing_islands_gdf_in_cache_emits_nan_and_warns():
    """If islands_gdf_cache exists but lacks the road_state_key, emit NaN."""
    pop = _make_population_gdf().iloc[:1].copy()
    gdf_assets = gpd.GeoDataFrame(
        {"type": ["hospital"]},
        geometry=[Point(1, 1)],
        crs="EPSG:28992",
    )
    summary_results = [{"timestep": 0, "map": 0}]
    detailed_results = [{
        "timestep": 0,
        "map": 0,
        "road_state_key": "unknown_state",
        "operational": [True],
        "island_id": [1],
    }]

    with pytest.warns(RuntimeWarning, match="no islands_gdf found"):
        updated_summary, _ = postprocess_societal_access_results(
            summary_results=summary_results,
            detailed_results=detailed_results,
            gdf_assets=gdf_assets,
            pop_grid_gdf=pop,
            cell_id_column="cell_id",
            allocation_cache={},
            all_functions=["hospital"],
            islands_gdf_cache={"some_other_key": _make_islands_gdf()},
        )

    assert math.isnan(updated_summary[0]["societal_access_pct__hospital__total"])


# ---------------------------------------------------------------------------
# Hospital failure-mode test (first required regression test)
# ---------------------------------------------------------------------------

def test_hospital_not_flooded_disrupted_voronoi():
    """First failure-mode regression test: fake hospital Hospital_not_flooded_disrupted_voronoi.

    Scenario
    --------
    - Hospital centroid: (82526.21, 455532.75)
    - Hospital is NOT flooded (hazard value = 0).
    - Road network remains CONNECTED (single island).
    - All population starts on the same road island as the hospital.
    - Supporting MSLS station is initially operational.

    Before MSLS failure
      hospital flooded: False
      roads disconnected: False
      MSLS operational: True
      hospital operational: True
      hospital access: 100 %

    After MSLS failure (dependency-graph edge blocks the hospital)
      hospital flooded: False
      roads disconnected: False   (island_id unchanged)
      MSLS operational: False
      hospital operational: False (blocked by dependency)
      hospital access: 0 %
    """
    from src.dependency_knowledge_graph import DependencyKnowledgeGraph
    from src.dependency_topology import expand_dependency_edges
    from src.dependency_evaluator import evaluate_dependency_availability

    # Assets: index 0 = supporting MSLS station, index 1 = fake hospital
    asset_types = np.array(["msls", "hospital"])
    hazard_values = np.array([0.0, 0.0])       # neither asset is flooded
    island_ids = np.array([1, 1])              # both on the same road island

    # Synthetic road island covering the fake hospital centroid
    islands = gpd.GeoDataFrame(
        {"island_id": [1]},
        geometry=[box(80000, 453000, 86000, 458000)],
        crs="EPSG:28992",
    )

    # Population on the same island
    pop = gpd.GeoDataFrame(
        {
            "cell_id": ["pop_cell"],
            "aantal_inwoners": [1000],
            "aantal_inwoners_65_jaar_en_ouder": [200],
            "aantal_inwoners_0_tot_15_jaar": [150],
            "aantal_inwoners_25_tot_45_jaar": [300],
        },
        geometry=[box(80500, 454500, 82000, 455500)],
        crs="EPSG:28992",
    )

    gdf_assets = gpd.GeoDataFrame(
        {"type": ["msls", "hospital"]},
        geometry=[
            Point(82000.0, 455000.0),      # MSLS station
            Point(82526.21, 455532.75),    # fake hospital centroid
        ],
        crs="EPSG:28992",
    )

    # Pre-build the population->island allocation (road state key stays constant
    # throughout the test because roads do not disconnect)
    allocation_cache: dict = {}
    get_or_build_allocation(
        allocation_cache, pop, "cell_id", islands, road_state_key="roads_connected"
    )

    # MSLS -> hospital dependency rule (exclusive: exactly one msls governs
    # the hospital, direct topology works deterministically here because
    # there is exactly one msls asset). Expanded into a concrete runtime
    # edge over gdf_assets, then evaluated hazard-agnostically from the
    # current operational baseline -- this replaces the removed legacy
    # pairwise_dependencies/evaluate_dependencies flat-schema path.
    knowledge_graph = DependencyKnowledgeGraph.from_config([
        {
            "relation": "dependency",
            "source_type": "msls",
            "target_type": "hospital",
            "topology": "direct",
            "availability_policy": "exclusive",
        }
    ])
    dependency_edges = expand_dependency_edges(gdf_assets, knowledge_graph)

    # --- BEFORE MSLS failure ---
    op_initial = np.array([True, True])
    dependency_available_before, _ = evaluate_dependency_availability(
        dependency_edges, op_initial, num_assets=len(asset_types)
    )
    op_before = op_initial & dependency_available_before
    hospital_operational_before = bool(op_before[1])

    roads_remain_connected = bool(island_ids[0] == island_ids[1])

    updated_before, _ = postprocess_societal_access_results(
        summary_results=[{"timestep": 0, "map": 0}],
        detailed_results=[{
            "timestep": 0,
            "map": 0,
            "road_state_key": "roads_connected",
            "operational": op_before.astype(int),
            "island_id": island_ids.copy(),
        }],
        gdf_assets=gdf_assets,
        pop_grid_gdf=pop,
        cell_id_column="cell_id",
        allocation_cache=allocation_cache,
        taxonomy={"hospital": "hospital"},
        all_functions=["hospital"],
    )
    hospital_access_before = updated_before[0]["societal_access_pct__hospital__total"]

    # --- AFTER MSLS failure (hospital physically intact, roads intact) ---
    op_msls_failed = np.array([False, True])   # only MSLS fails; hospital not flooded
    dependency_available_after, _ = evaluate_dependency_availability(
        dependency_edges, op_msls_failed, num_assets=len(asset_types)
    )
    op_after = op_msls_failed & dependency_available_after
    hospital_operational_after = bool(op_after[1])

    updated_after, _ = postprocess_societal_access_results(
        summary_results=[{"timestep": 1, "map": 0}],
        detailed_results=[{
            "timestep": 1,
            "map": 0,
            "road_state_key": "roads_connected",  # roads still connected
            "operational": op_after.astype(int),
            "island_id": island_ids.copy(),        # island unchanged (no road disruption)
        }],
        gdf_assets=gdf_assets,
        pop_grid_gdf=pop,
        cell_id_column="cell_id",
        allocation_cache=allocation_cache,
        taxonomy={"hospital": "hospital"},
        all_functions=["hospital"],
    )
    hospital_access_after = updated_after[0]["societal_access_pct__hospital__total"]

    # Verify scenario preconditions
    assert hospital_operational_before is True, "Hospital must be operational before MSLS failure"
    assert hospital_operational_after is False, "Hospital must be non-operational after MSLS failure"
    assert roads_remain_connected is True, "Roads must stay connected throughout"

    # Core assertions: access drops from 100 % to 0 % due to dependency alone
    assert hospital_access_before == pytest.approx(100.0), (
        "All population should have hospital access before MSLS failure"
    )
    assert hospital_access_after == pytest.approx(0.0), (
        "No population should have hospital access after MSLS failure"
    )


def test_simulation_smoke_builds_allocation_cache_and_finite_hospital_ema(monkeypatch, tmp_path, capsys):
    hazard_dir = tmp_path / "hazard_case"
    hazard_dir.mkdir(parents=True, exist_ok=True)
    config = get_config(root_dir=tmp_path, hazard_dir_override=hazard_dir)
    config["simulation_config"]["verbose"] = False
    config["simulation_config"]["accessibility_model"] = None
    config["dependency_parameters"]["knowledge_graph"] = [
        {
            "relation": "hazard",
            "hazard_type": "flooding",
            "source_type": "msls",
            "hazard_blocks_operation": False,
            "return_to_operational": {"trigger": "repair_complete"},
        },
        {
            "relation": "hazard",
            "hazard_type": "flooding",
            "source_type": "hospital",
            "hazard_blocks_operation": False,
            "return_to_operational": {"trigger": "repair_complete"},
        },
        {
            "relation": "dependency",
            "source_type": "msls",
            "target_type": "hospital",
            "topology": "direct",
            "availability_policy": "exclusive",
        },
    ]

    gdf_assets = gpd.GeoDataFrame(
        {"type": ["msls", "hospital"]},
        geometry=[Point(0, 0), Point(5, 0)],
        crs="EPSG:28992",
    )
    pop = gpd.GeoDataFrame(
        {
            "cell_id": ["pop_cell"],
            "aantal_inwoners": [100],
            "aantal_inwoners_65_jaar_en_ouder": [20],
            "aantal_inwoners_0_tot_15_jaar": [15],
            "aantal_inwoners_25_tot_45_jaar": [40],
        },
        geometry=[box(-2, -2, 8, 2)],
        crs="EPSG:28992",
    )

    monkeypatch.setattr(
        simulation_module,
        "find_hazard_value_at_points_optimized",
        lambda hazard_map, temp_gdf, map_counter, **kwargs: temp_gdf.assign(
            **{f"EV{map_counter}_ma": 0.0}
        ),
    )
    monkeypatch.setattr(
        simulation_module,
        "match_assets_access",
        lambda *args, **kwargs: (
            np.array([10, 10]),
            [],
            [],
            {10: 100.0},
        ),
    )
    monkeypatch.setattr(
        island_analysis,
        "compute_island_geodataframe_from_graph",
        lambda *args, **kwargs: gpd.GeoDataFrame(
            {
                "rfid": [10],
                "island_id": [1],
                "length_m": [100.0],
            },
            geometry=[LineString([(0, 0), (10, 0)])],
            crs="EPSG:28992",
        ),
    )

    societal_access_config = {
        "pop_grid_gdf": pop,
        "cell_id_column": "cell_id",
        "taxonomy": {"hospital": "hospital", "msls": "electricity"},
        "all_functions": ["hospital"],
        "allocation_cache": {},
        "fail_on_missing_allocation": True,
    }
    hazard_maps = [hazard_dir / "hazard_0.tif"]

    all_results, _, cache_updated = simulate_asset_damage_recovery_access_breakdown(
        gdf_assets=gdf_assets.copy(),
        hazard_maps=hazard_maps,
        number_repair_crews=1,
        repair_crew_assignment_method="island",
        flood_threshold=0.2,
        root_dir=tmp_path,
        config=config,
        major_timestep=1,
        timestep_output=True,
        societal_access_config=societal_access_config,
        verbose=False,
    )
    first_output = capsys.readouterr().out

    summary_row = all_results[0][1][0]
    detail_row = all_results[0][2][0]
    assert summary_row["allocation_road_state_key"] == detail_row["road_state_key"]
    assert summary_row["allocation_cache_key"] in cache_updated["societal_allocation_cache"]
    assert math.isfinite(summary_row["societal_access_pct__hospital__total"])
    assert summary_row["societal_access_pct__hospital__total"] == pytest.approx(100.0)
    assert all("islands_gdf" not in entry for entry in cache_updated["island_cache"].values())

    ema_result = simulate_asset_damage_recovery_access_breakdown_ema(
        gdf_assets=gdf_assets.copy(),
        hazard_maps=hazard_maps,
        number_repair_crews=1,
        repair_crew_assignment_method="island",
        flood_threshold=0.2,
        root_dir=tmp_path,
        config=config,
        major_timestep=1,
        timestep_output=True,
        societal_access_config={
            **societal_access_config,
            "allocation_cache": cache_updated["societal_allocation_cache"],
        },
        verbose=False,
    )
    second_output = capsys.readouterr().out

    assert math.isfinite(float(ema_result["societal_access_pct__hospital__total"][0]))
    assert float(ema_result["societal_access_pct__hospital__total"][0]) == pytest.approx(100.0)
    combined_output = first_output + second_output
    assert "Successfully resolved islands" not in combined_output
    assert "Loading hazard graph from" not in combined_output
    assert "Saved island cache:" not in combined_output


def _build_hospital_msls_scenario(monkeypatch, tmp_path):
    """Shared scaffolding for a minimal msls+hospital island scenario.

    Mirrors the setup in
    ``test_simulation_smoke_builds_allocation_cache_and_finite_hospital_ema``
    so both the direct simulation path and the EMA wrapper exercise the same
    runtime context (hazard/island mocks, knowledge graph, societal config).
    """
    hazard_dir = tmp_path / "hazard_case"
    hazard_dir.mkdir(parents=True, exist_ok=True)
    config = get_config(root_dir=tmp_path, hazard_dir_override=hazard_dir)
    config["simulation_config"]["verbose"] = False
    config["simulation_config"]["accessibility_model"] = None
    config["dependency_parameters"]["knowledge_graph"] = [
        {
            "relation": "hazard",
            "hazard_type": "flooding",
            "source_type": "msls",
            "hazard_blocks_operation": False,
            "return_to_operational": {"trigger": "repair_complete"},
        },
        {
            "relation": "hazard",
            "hazard_type": "flooding",
            "source_type": "hospital",
            "hazard_blocks_operation": False,
            "return_to_operational": {"trigger": "repair_complete"},
        },
        {
            "relation": "dependency",
            "source_type": "msls",
            "target_type": "hospital",
            "topology": "direct",
            "availability_policy": "exclusive",
        },
    ]

    gdf_assets = gpd.GeoDataFrame(
        {"type": ["msls", "hospital"]},
        geometry=[Point(0, 0), Point(5, 0)],
        crs="EPSG:28992",
    )
    pop = gpd.GeoDataFrame(
        {
            "cell_id": ["pop_cell"],
            "aantal_inwoners": [100],
            "aantal_inwoners_65_jaar_en_ouder": [20],
            "aantal_inwoners_0_tot_15_jaar": [15],
            "aantal_inwoners_25_tot_45_jaar": [40],
        },
        geometry=[box(-2, -2, 8, 2)],
        crs="EPSG:28992",
    )

    monkeypatch.setattr(
        simulation_module,
        "find_hazard_value_at_points_optimized",
        lambda hazard_map, temp_gdf, map_counter, **kwargs: temp_gdf.assign(
            **{f"EV{map_counter}_ma": 0.0}
        ),
    )
    monkeypatch.setattr(
        simulation_module,
        "match_assets_access",
        lambda *args, **kwargs: (
            np.array([10, 10]),
            [],
            [],
            {10: 100.0},
        ),
    )
    monkeypatch.setattr(
        island_analysis,
        "compute_island_geodataframe_from_graph",
        lambda *args, **kwargs: gpd.GeoDataFrame(
            {
                "rfid": [10],
                "island_id": [1],
                "length_m": [100.0],
            },
            geometry=[LineString([(0, 0), (10, 0)])],
            crs="EPSG:28992",
        ),
    )

    societal_access_config = {
        "pop_grid_gdf": pop,
        "cell_id_column": "cell_id",
        # Included (unlike the smoke-test fixture above) because the real
        # notebook configuration always sets this, and it drives EMA outcome
        # *declaration* independently of the postprocessed DataFrame columns
        # (see `_configured_societal_metric_names`).
        "pop_group_columns": {
            "total": "aantal_inwoners",
            "elderly": "aantal_inwoners_65_jaar_en_ouder",
        },
        "taxonomy": {"hospital": "hospital", "msls": "electricity"},
        "all_functions": ["hospital"],
        "allocation_cache": {},
        "fail_on_missing_allocation": True,
    }
    hazard_maps = [hazard_dir / "hazard_0.tif"]

    return config, gdf_assets, societal_access_config, hazard_maps


def test_ema_wrapper_preserves_societal_metrics_with_population_impacts(
    monkeypatch, tmp_path, capsys
):
    """Regression test for the EMA-vs-direct-simulation mismatch.

    Previously, ``_add_impact_metrics`` in
    ``simulate_asset_damage_recovery_access_breakdown_ema`` replaced the
    wrapper's ``timestep_results`` DataFrame (which carries the
    ``societal_*`` columns merged in by the direct simulation's societal
    postprocessing step) with a brand-new DataFrame built solely from
    per-asset ``detailed_results`` whenever ``asset_population_map`` was
    supplied. That silently discarded the societal metrics, producing
    all-NaN ``societal_*`` EMA outcome arrays even though the direct
    simulation path (and the intermediate ``timestep_results``) held finite
    values. This test locks in the fix: population impacts and societal
    access outcomes must both be finite when both inputs are configured.
    """
    config, gdf_assets, societal_access_config, hazard_maps = _build_hospital_msls_scenario(
        monkeypatch, tmp_path
    )

    # Seed the allocation cache using the known-good direct simulation path,
    # matching how book/Use_Case_sample_societal_access.ipynb primes the cache.
    _, _, cache_updated = simulate_asset_damage_recovery_access_breakdown(
        gdf_assets=gdf_assets.copy(),
        hazard_maps=hazard_maps,
        number_repair_crews=1,
        repair_crew_assignment_method="island",
        flood_threshold=0.2,
        root_dir=tmp_path,
        config=config,
        major_timestep=1,
        timestep_output=True,
        societal_access_config=societal_access_config,
        verbose=False,
    )
    capsys.readouterr()

    # Population impacts keyed by asset position (msls=0, hospital=1), as
    # produced by prepare_population_impact_data in the real notebook.
    asset_population_map = {0: 60, 1: 40}

    ema_result = simulate_asset_damage_recovery_access_breakdown_ema(
        gdf_assets=gdf_assets.copy(),
        hazard_maps=hazard_maps,
        number_repair_crews=1,
        repair_crew_assignment_method="island",
        flood_threshold=0.2,
        root_dir=tmp_path,
        config=config,
        major_timestep=1,
        timestep_output=True,
        societal_access_config={
            **societal_access_config,
            "allocation_cache": cache_updated["societal_allocation_cache"],
        },
        asset_population_map=asset_population_map,
        verbose=False,
    )

    # Population impact postprocessing ran...
    assert math.isfinite(float(ema_result["affected_population"][0]))
    assert math.isfinite(float(ema_result["served_population"][0]))
    # ...without wiping out the societal metrics computed by the direct
    # simulation's postprocessing step.
    assert "societal_access_pct__hospital__total" in ema_result
    assert math.isfinite(float(ema_result["societal_access_pct__hospital__total"][0]))
    assert float(ema_result["societal_access_pct__hospital__total"][0]) == pytest.approx(100.0)


def test_ema_wrapper_without_impact_inputs_returns_core_outcomes(monkeypatch, tmp_path):
    """Backward-compatibility test matching book/Use_Case_sample.ipynb.

    When ``asset_population_map``, ``asset_to_lu``, and
    ``societal_access_config`` are all absent, the EMA wrapper must still
    run and return the core infrastructure outcomes, and must not declare
    any ``societal_*`` outcomes (since no societal configuration was
    provided).
    """
    config, gdf_assets, _societal_access_config, hazard_maps = _build_hospital_msls_scenario(
        monkeypatch, tmp_path
    )

    ema_result = simulate_asset_damage_recovery_access_breakdown_ema(
        gdf_assets=gdf_assets.copy(),
        hazard_maps=hazard_maps,
        number_repair_crews=1,
        repair_crew_assignment_method="island",
        flood_threshold=0.2,
        root_dir=tmp_path,
        config=config,
        major_timestep=1,
        timestep_output=True,
        keep_2d_vars=["flooded", "operational", "damage_ratio", "repair_time"],
        verbose=False,
    )

    for key in ("timesteps", "flooded", "operational", "damage_ratio", "repair_time"):
        assert key in ema_result
        assert len(ema_result[key]) > 0

    assert not any(key.startswith("societal_") for key in ema_result)
    assert "affected_population" not in ema_result
    assert "monetary_impact_total" in ema_result
    assert np.all(ema_result["monetary_impact_total"] == 0.0)


def _old_path_island_pop_total_pop(allocation_df, pop, cell_id_column, pop_group_columns):
    """Reference implementation: the pre-Work-item-A merge + groupby path."""
    merged = apply_population_to_allocations(allocation_df, pop, cell_id_column, pop_group_columns)
    group_cols = {label: f"{label}_weighted" for label in pop_group_columns}
    available_group_cols = {label: col for label, col in group_cols.items() if col in merged.columns}
    weighted_col_list = list(available_group_cols.values())
    island_pop = (
        merged.groupby("island_id")[weighted_col_list].sum() if weighted_col_list else pd.DataFrame()
    )
    total_pop = {}
    if not island_pop.empty:
        for label, col in available_group_cols.items():
            total_pop[label] = float(island_pop[col].sum())
    else:
        for label, col in available_group_cols.items():
            total_pop[label] = float(merged[col].sum())
    return island_pop, total_pop, available_group_cols


def test_aggregate_population_by_island_matches_merge_groupby_small_fixture():
    """Work item A: bincount-based aggregation vs the original merge/groupby path.

    Not required to be bit-identical (np.bincount and pandas' groupby-sum
    kernel differ by ~1e-9 absolute due to summation-order/compensation
    differences) but must agree to a tight tolerance.
    """
    islands = _make_islands_gdf()
    pop = _make_population_gdf()
    allocation_df = build_origin_island_allocations(
        pop, cell_id_column="cell_id", islands_gdf=islands, nearest_max_distance=2.0,
        road_state_key="roads_a",
    )

    old_island_pop, old_total_pop, old_agc = _old_path_island_pop_total_pop(
        allocation_df, pop, "cell_id", POPULATION_GROUP_COLUMNS
    )

    cell_id_index, value_arrays = _build_population_value_arrays(pop, "cell_id", POPULATION_GROUP_COLUMNS)
    new_island_pop, new_total_pop, new_agc = _aggregate_population_by_island(
        allocation_df, "cell_id", cell_id_index, value_arrays
    )

    assert new_agc == old_agc
    assert set(new_total_pop) == set(old_total_pop)
    for label in old_total_pop:
        assert new_total_pop[label] == pytest.approx(old_total_pop[label], abs=1e-6)

    old_sorted = old_island_pop.sort_index()
    new_sorted = new_island_pop.sort_index()
    assert list(old_sorted.index) == list(new_sorted.index)
    for col in old_agc.values():
        np.testing.assert_allclose(
            new_sorted[col].to_numpy(), old_sorted[col].to_numpy(), atol=1e-6, rtol=0
        )


def test_aggregate_population_by_island_matches_merge_groupby_large_random_fixture():
    """Same equivalence check at a larger, randomised scale (multiple islands,
    duplicate cell_ids fanning out across islands with fractional weights)."""
    rng = np.random.default_rng(12345)
    n_cells = 800
    n_islands = 12

    cell_ids = [f"cell_{i}" for i in range(n_cells)]
    pop = gpd.GeoDataFrame(
        {
            "cell_id": cell_ids,
            "aantal_inwoners": rng.integers(0, 500, size=n_cells).astype(float),
            "aantal_inwoners_65_jaar_en_ouder": rng.integers(0, 100, size=n_cells).astype(float),
            "aantal_inwoners_0_tot_15_jaar": rng.integers(0, 120, size=n_cells).astype(float),
            "aantal_inwoners_25_tot_45_jaar": rng.integers(0, 200, size=n_cells).astype(float),
        },
        geometry=[Point(i, 0) for i in range(n_cells)],
        crs="EPSG:28992",
    )
    # Introduce some CBS-suppressed / negative values to exercise sanitisation.
    pop["aantal_inwoners"] = pop["aantal_inwoners"].astype(object)
    pop.loc[3, "aantal_inwoners"] = "suppressed"
    pop.loc[7, "aantal_inwoners_65_jaar_en_ouder"] = -12

    # Build an allocation_df where most cells map 1:1 to a random island, but
    # ~15% fan out across two islands with fractional weights (mirrors the
    # "intersection" allocation method's multi-row-per-cell behaviour).
    rows = []
    for i, cid in enumerate(cell_ids):
        primary_island = int(rng.integers(0, n_islands))
        if rng.random() < 0.15:
            other_island = (primary_island + 1) % n_islands
            frac = float(rng.uniform(0.1, 0.9))
            rows.append((cid, primary_island, frac, "intersection"))
            rows.append((cid, other_island, 1.0 - frac, "intersection"))
        else:
            rows.append((cid, primary_island, 1.0, "nearest_island"))
    allocation_df = pd.DataFrame(rows, columns=["cell_id", "island_id", "allocation_fraction", "allocation_method"])

    old_island_pop, old_total_pop, old_agc = _old_path_island_pop_total_pop(
        allocation_df, pop, "cell_id", POPULATION_GROUP_COLUMNS
    )

    cell_id_index, value_arrays = _build_population_value_arrays(pop, "cell_id", POPULATION_GROUP_COLUMNS)
    new_island_pop, new_total_pop, new_agc = _aggregate_population_by_island(
        allocation_df, "cell_id", cell_id_index, value_arrays
    )

    assert new_agc == old_agc
    for label in old_total_pop:
        assert new_total_pop[label] == pytest.approx(old_total_pop[label], abs=1e-6)

    old_sorted = old_island_pop.sort_index()
    new_sorted = new_island_pop.sort_index()
    assert list(old_sorted.index) == list(new_sorted.index)
    for col in old_agc.values():
        np.testing.assert_allclose(
            new_sorted[col].to_numpy(), old_sorted[col].to_numpy(), atol=1e-6, rtol=0
        )


def test_aggregate_population_by_island_handles_empty_allocation():
    pop = _make_population_gdf()
    cell_id_index, value_arrays = _build_population_value_arrays(pop, "cell_id", POPULATION_GROUP_COLUMNS)
    empty_allocation = pd.DataFrame(columns=["cell_id", "island_id", "allocation_fraction"])
    island_pop, total_pop, available_group_cols = _aggregate_population_by_island(
        empty_allocation, "cell_id", cell_id_index, value_arrays
    )
    assert island_pop.empty
    assert total_pop == {}
    assert set(available_group_cols) == set(POPULATION_GROUP_COLUMNS)


def test_clip_population_to_service_area_drops_distant_cells():
    assets = gpd.GeoDataFrame(
        {"type": ["msls"]},
        geometry=[Point(5, 5)],
        crs="EPSG:28992",
    )
    pop = gpd.GeoDataFrame(
        {"cell_id": ["near", "far"], "aantal_inwoners": [10, 20]},
        geometry=[box(4, 4, 6, 6), box(10000, 10000, 10001, 10001)],
        crs="EPSG:28992",
    )
    clipped = clip_population_to_service_area(pop, assets, buffer_m=50.0)
    assert set(clipped["cell_id"]) == {"near"}
    assert "far" not in set(clipped["cell_id"])


def test_clip_population_to_service_area_empty_inputs_are_noop():
    assets = gpd.GeoDataFrame({"type": []}, geometry=[], crs="EPSG:28992")
    pop = _make_population_gdf()
    assert clip_population_to_service_area(pop, assets, buffer_m=50.0) is pop
    empty_pop = gpd.GeoDataFrame({"cell_id": []}, geometry=[], crs="EPSG:28992")
    assert clip_population_to_service_area(empty_pop, _make_islands_gdf(), buffer_m=50.0) is empty_pop


def test_postprocess_warns_on_disproportionate_population_grid():
    """Work item B: an unclipped/oversized population grid should trigger a
    non-fatal warning, but must not change any computed societal metric."""
    islands = _make_islands_gdf()
    # Population grid: one small cell near the assets, plus a very distant
    # cell that inflates the grid's bounding-box area far beyond the assets'
    # buffered hull.
    pop = gpd.GeoDataFrame(
        {
            "cell_id": ["near", "far"],
            "aantal_inwoners": [100, 50],
            "aantal_inwoners_65_jaar_en_ouder": [20, 10],
            "aantal_inwoners_0_tot_15_jaar": [25, 10],
            "aantal_inwoners_25_tot_45_jaar": [40, 20],
        },
        geometry=[box(1, 1, 3, 3), box(500000, 500000, 500010, 500010)],
        crs="EPSG:28992",
    )
    allocation_cache = {}
    get_or_build_allocation(allocation_cache, pop, "cell_id", islands, road_state_key="roads_warn")

    assets = gpd.GeoDataFrame(
        {"type": ["msls"]},
        geometry=[Point(2, 2)],
        crs="EPSG:28992",
    )

    with pytest.warns(RuntimeWarning, match="Population grid bounding-box area"):
        updated, _ = postprocess_societal_access_results(
            summary_results=[{"timestep": 0, "map": 0}],
            detailed_results=[{
                "timestep": 0,
                "map": 0,
                "road_state_key": "roads_warn",
                "operational": np.array([True]),
                "island_id": np.array([1]),
            }],
            gdf_assets=assets,
            pop_grid_gdf=pop,
            cell_id_column="cell_id",
            allocation_cache=allocation_cache,
            taxonomy={"msls": "electricity"},
            all_functions=["electricity"],
        )
    assert "societal_access_pct__electricity__total" in updated[0]


def test_postprocess_does_not_warn_on_proportionate_population_grid(recwarn):
    islands = _make_islands_gdf()
    pop = _make_population_gdf().iloc[:2].copy()
    allocation_cache = {}
    get_or_build_allocation(allocation_cache, pop, "cell_id", islands, road_state_key="roads_no_warn")

    assets = gpd.GeoDataFrame(
        {"type": ["msls"]},
        geometry=[Point(2, 2)],
        crs="EPSG:28992",
    )
    postprocess_societal_access_results(
        summary_results=[{"timestep": 0, "map": 0}],
        detailed_results=[{
            "timestep": 0,
            "map": 0,
            "road_state_key": "roads_no_warn",
            "operational": np.array([True]),
            "island_id": np.array([1]),
        }],
        gdf_assets=assets,
        pop_grid_gdf=pop,
        cell_id_column="cell_id",
        allocation_cache=allocation_cache,
        taxonomy={"msls": "electricity"},
        all_functions=["electricity"],
    )
    assert not any(
        issubclass(w.category, RuntimeWarning) and "Population grid bounding-box area" in str(w.message)
        for w in recwarn.list
    )


def test_shared_cache_setup_error_raises_when_fail_hard_enabled(monkeypatch, tmp_path):
    config, gdf_assets, societal_access_config, hazard_maps = _build_hospital_msls_scenario(
        monkeypatch, tmp_path
    )
    societal_access_config = dict(societal_access_config)
    societal_access_config["shared_realized_state_cache_config"] = {
        "enabled": True,
        "backend": "sqlite",
    }
    societal_access_config["shared_cache_fail_hard"] = True

    monkeypatch.setattr(
        simulation_module,
        "_get_worker_shared_realized_state_cache_backend",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("setup failed")),
    )

    with pytest.raises(RuntimeError, match="setup failed"):
        simulate_asset_damage_recovery_access_breakdown(
            gdf_assets=gdf_assets.copy(),
            hazard_maps=hazard_maps,
            number_repair_crews=1,
            repair_crew_assignment_method="island",
            flood_threshold=0.2,
            root_dir=tmp_path,
            config=config,
            major_timestep=1,
            timestep_output=True,
            societal_access_config=societal_access_config,
            verbose=False,
        )


def test_shared_cache_setup_error_warns_and_falls_back_when_fail_hard_disabled(
    monkeypatch, tmp_path
):
    config, gdf_assets, societal_access_config, hazard_maps = _build_hospital_msls_scenario(
        monkeypatch, tmp_path
    )
    societal_access_config = dict(societal_access_config)
    societal_access_config["shared_realized_state_cache_config"] = {
        "enabled": True,
        "backend": "sqlite",
    }
    societal_access_config["shared_cache_fail_hard"] = False

    monkeypatch.setattr(
        simulation_module,
        "_get_worker_shared_realized_state_cache_backend",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("setup failed")),
    )

    with pytest.warns(
        RuntimeWarning,
        match="Shared realized-state cache setup failed; continuing without shared cache",
    ):
        results, _, _ = simulate_asset_damage_recovery_access_breakdown(
            gdf_assets=gdf_assets.copy(),
            hazard_maps=hazard_maps,
            number_repair_crews=1,
            repair_crew_assignment_method="island",
            flood_threshold=0.2,
            root_dir=tmp_path,
            config=config,
            major_timestep=1,
            timestep_output=True,
            societal_access_config=societal_access_config,
            verbose=False,
        )
    assert isinstance(results, list) and results


def test_worker_shared_backend_cache_key_normalizes_schema_defaults_and_namespace(tmp_path):
    default_db = tmp_path / "shared.sqlite"
    cfg_missing_schema = {
        "enabled": True,
        "backend": "sqlite",
        "path": str(default_db),
        "namespace": 123,
    }
    cfg_explicit_schema = {
        "enabled": True,
        "backend": "sqlite",
        "path": str(default_db),
        "namespace": "123",
        "schema_version": REALIZED_STATE_CACHE_SCHEMA_VERSION,
    }
    key_missing = simulation_module._worker_shared_realized_state_cache_key(
        cfg_missing_schema, default_db_path=default_db
    )
    key_explicit = simulation_module._worker_shared_realized_state_cache_key(
        cfg_explicit_schema, default_db_path=default_db
    )
    assert key_missing == key_explicit


def test_worker_shared_backend_reuses_backend_for_equivalent_configs(tmp_path):
    default_db = tmp_path / "shared.sqlite"
    cfg_missing_schema = {
        "enabled": True,
        "backend": "sqlite",
        "path": str(default_db),
        "namespace": 123,
    }
    cfg_explicit_schema = {
        "enabled": True,
        "backend": "sqlite",
        "path": str(default_db),
        "namespace": "123",
        "schema_version": REALIZED_STATE_CACHE_SCHEMA_VERSION,
    }

    with simulation_module._WORKER_SHARED_REALIZED_STATE_CACHE_LOCK:
        for backend in simulation_module._WORKER_SHARED_REALIZED_STATE_CACHE_BACKENDS.values():
            close = getattr(backend, "close", None)
            if callable(close):
                close()
        simulation_module._WORKER_SHARED_REALIZED_STATE_CACHE_BACKENDS.clear()

    backend_a = simulation_module._get_worker_shared_realized_state_cache_backend(
        cfg_missing_schema, default_db_path=default_db
    )
    backend_b = simulation_module._get_worker_shared_realized_state_cache_backend(
        cfg_explicit_schema, default_db_path=default_db
    )
    assert backend_a is backend_b

    with simulation_module._WORKER_SHARED_REALIZED_STATE_CACHE_LOCK:
        assert len(simulation_module._WORKER_SHARED_REALIZED_STATE_CACHE_BACKENDS) == 1


def _capacity_inputs():
    """Island 1: 3 hospitals, 5 elderly of 50; island 2: 2 hospitals, 6 elderly of 30."""
    pop = _make_population_gdf().iloc[1:3].copy()
    pop["aantal_inwoners_65_jaar_en_ouder"] = [5, 6]
    allocation_df = build_origin_island_allocations(
        pop, cell_id_column="cell_id", islands_gdf=_make_islands_gdf(),
        nearest_max_distance=2.0, road_state_key="0",
    )
    assets = gpd.GeoDataFrame(
        {"type": ["hospital"] * 5}, geometry=[Point(1, 1)] * 5, crs="EPSG:28992"
    )
    kwargs = dict(
        gdf_assets=assets, pop_grid_gdf=pop, cell_id_column="cell_id",
        allocation_cache={"k": allocation_df}, all_functions=["hospital", "education"],
        nearest_max_distance=2.0, capacity_groups=["total", "elderly"],
    )
    islands = np.array([1, 1, 1, 2, 2])

    def detail(ts, operational):
        return {"timestep": ts, "map": ts, "road_state_key": "0",
                "operational": np.array(operational), "island_id": islands}

    return kwargs, detail


def test_capacity_metrics_count_operational_providers_per_person():
    kwargs, detail = _capacity_inputs()
    rows, _ = postprocess_societal_access_results(
        summary_results=[{"timestep": 0}, {"timestep": 1}],
        detailed_results=[detail(0, [True] * 5), detail(1, [True, True, False, False, False])],
        **kwargs,
    )
    first, second = rows
    assert first["societal_capacity_retained_pct__hospital__total"] == pytest.approx(100.0)
    assert first["societal_mean_providers__hospital__total"] == pytest.approx((50 * 3 + 30 * 2) / 80)
    assert second["societal_mean_providers_reference__hospital__total"] == pytest.approx(210 / 80)
    assert second["societal_mean_providers__hospital__total"] == pytest.approx(100 / 80)
    assert second["societal_capacity_retained_pct__hospital__total"] == pytest.approx(47.62, abs=0.01)
    # groups sit on different islands: elderly weights island 2 more heavily
    assert second["societal_mean_providers_reference__hospital__elderly"] == pytest.approx(27 / 11)
    assert second["societal_mean_providers__hospital__elderly"] == pytest.approx(10 / 11)
    # island 2 lost all hospitals, so the binary access share equals island 1's population share
    assert second["societal_access_pct__hospital__total"] == pytest.approx(62.5)
    # a function without providers has no reference, so no retained %
    assert math.isnan(second["societal_capacity_retained_pct__education__total"])
    assert "societal_mean_providers__hospital__children" not in second


def test_capacity_reference_timestep_sets_undisrupted_counts_and_emits_nothing():
    kwargs, detail = _capacity_inputs()
    reference = {**detail(-1, [True] * 5), "capacity_reference": True}
    rows, _ = postprocess_societal_access_results(
        summary_results=[{"timestep": -1}, {"timestep": 0}],
        detailed_results=[reference, detail(0, [True, False, False, False, False])],
        **kwargs,
    )
    assert "societal_mean_providers__hospital__total" not in rows[0]
    assert rows[1]["societal_capacity_retained_pct__hospital__total"] == pytest.approx(
        100 * (50 * 1) / (50 * 3 + 30 * 2), abs=0.01
    )


def test_capacity_metric_names_follow_groups_and_skip_service_area_functions():
    names = list_societal_metric_names(
        all_functions=["hospital", "electricity"], pop_group_columns={"total": "a", "elderly": "b"},
        capacity_groups=["elderly"],
        service_area_function_provider_types={"electricity": {"method": "simple_voronoi"}},
    )
    assert "societal_capacity_retained_pct__hospital__elderly" in names
    assert not any("electricity" in n and "providers" in n for n in names)
    assert not any(n.endswith("__hospital__total") and "providers" in n for n in names)


def test_capacity_groups_must_be_population_groups():
    kwargs, detail = _capacity_inputs()
    kwargs["capacity_groups"] = ["nonsense"]
    with pytest.raises(ValueError):
        postprocess_societal_access_results(
            summary_results=[{"timestep": 0}], detailed_results=[detail(0, [True] * 5)], **kwargs
        )


def test_capacity_reference_stays_fixed_when_one_island_splits():
    kwargs, _ = _capacity_inputs()
    kwargs["gdf_assets"] = gpd.GeoDataFrame(
        {"type": ["hospital"] * 10}, geometry=[Point(1, 1)] * 10, crs="EPSG:28992"
    )
    reference_roads = gpd.GeoDataFrame(
        {"island_id": [0]}, geometry=[box(0, 0, 20, 10)], crs="EPSG:28992"
    )
    kwargs["allocation_cache"]["reference"] = build_origin_island_allocations(
        kwargs["pop_grid_gdf"], "cell_id", reference_roads,
        nearest_max_distance=2.0, road_state_key="reference",
    )
    reference = {
        "timestep": -1, "road_state_key": "reference", "capacity_reference": True,
        "operational": np.ones(10, dtype=bool), "island_id": np.zeros(10, dtype=int),
    }
    current = {
        "timestep": 0, "road_state_key": "0", "island_id": np.array([1] * 4 + [2] * 6),
        "operational": np.array([True] * 3 + [False] + [True] * 4 + [False] * 2),
    }
    rows, _ = postprocess_societal_access_results(
        summary_results=[{"timestep": -1}, {"timestep": 0}],
        detailed_results=[reference, current], **kwargs,
    )
    row = rows[-1]
    assert row["societal_mean_providers_reference__hospital__total"] == 10
    assert row["societal_mean_providers_reference__hospital__elderly"] == 10
    assert row["societal_mean_providers__hospital__total"] == pytest.approx(270 / 80)
    assert row["societal_mean_providers__hospital__elderly"] == pytest.approx(39 / 11)
    assert row["societal_capacity_retained_pct__hospital__total"] == 33.75
    assert row["societal_access_pct__hospital__total"] == 100


@pytest.mark.parametrize("missing", ["detail", "allocation"])
def test_capacity_missing_initial_state_does_not_select_later_reference(missing):
    kwargs, detail = _capacity_inputs()
    first = detail(0, [True] * 5)
    if missing == "allocation":
        first["road_state_key"] = "absent"
    details = [detail(1, [True] * 5)]
    if missing != "detail":
        details.insert(0, first)
    rows, _ = postprocess_societal_access_results(
        summary_results=[{"timestep": 0}, {"timestep": 1}],
        detailed_results=details, **kwargs,
    )
    assert math.isnan(rows[0]["societal_mean_providers__hospital__total"])
    assert rows[1]["societal_mean_providers__hospital__total"] == pytest.approx(210 / 80)
    assert math.isnan(rows[1]["societal_mean_providers_reference__hospital__total"])
    assert math.isnan(rows[1]["societal_capacity_retained_pct__hospital__total"])


def test_capacity_disrupted_initial_state_keeps_initial_reference_without_warning():
    kwargs, detail = _capacity_inputs()
    first = detail(0, [True, False, True, True, True])
    first["flooded"] = np.array([0, 1, 0, 0, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        rows, _ = postprocess_societal_access_results(
            summary_results=[{"timestep": 0}], detailed_results=[first], **kwargs,
        )
    assert rows[0]["societal_mean_providers_reference__hospital__total"] == pytest.approx(210 / 80)
    assert rows[0]["societal_mean_providers__hospital__total"] == pytest.approx(160 / 80)


def test_capacity_group_expansion_and_electricity_exclusion_are_config_driven():
    kwargs, detail = _capacity_inputs()
    kwargs["capacity_groups"] = ["children"]
    kwargs["all_functions"] = ["hospital", "electricity"]
    kwargs["service_area_function_provider_types"] = {}
    rows, _ = postprocess_societal_access_results(
        summary_results=[{"timestep": 0}], detailed_results=[detail(0, [True] * 5)], **kwargs,
    )
    row = rows[0]
    assert row["societal_mean_providers__hospital__children"] == pytest.approx(40 / 15)
    assert not any("providers" in name and "electricity" in name for name in row)
    for service_area in (None, {}):
        names = list_societal_metric_names(
            kwargs["all_functions"], POPULATION_GROUP_COLUMNS,
            capacity_groups=["children"], service_area_function_provider_types=service_area,
        )
        assert "societal_mean_providers__hospital__children" in names
        assert not any("capacity_retained" in name and "electricity" in name for name in names)
        assert not any("providers" in name and "electricity" in name for name in names)


def test_capacity_fields_are_computed_on_warm_cache_hits_without_changing_cached_fields():
    class Cache:
        def __init__(self):
            self.data = {}

        def get(self, key):
            return self.data.get(key)

        def set_if_absent(self, key, value):
            if key in self.data:
                return False
            self.data[key] = value
            return True

    kwargs, detail = _capacity_inputs()
    cache = Cache()
    kwargs["shared_realized_state_cache"] = cache
    current = detail(0, [True, True, False, False, False])
    kwargs["capacity_groups"] = []
    baseline, _ = postprocess_societal_access_results(
        summary_results=[{"timestep": 0}], detailed_results=[current], **kwargs,
    )
    cached_before = {key: dict(value) for key, value in cache.data.items()}
    assert cached_before
    kwargs["capacity_groups"] = ["total", "elderly"]
    telemetry = {}
    rows, _ = postprocess_societal_access_results(
        summary_results=[{"timestep": 0}, {"timestep": 1}],
        detailed_results=[current, {**current, "timestep": 1}],
        cache_telemetry=telemetry, **kwargs,
    )
    assert telemetry["shared_hits"] == 1
    assert telemetry["local_hits"] == 1
    assert cache.data == cached_before
    for key, value in baseline[0].items():
        assert rows[0][key] == value or (isinstance(value, float) and math.isnan(value) and math.isnan(rows[0][key]))
    assert rows[0]["societal_mean_providers__hospital__total"] == pytest.approx(100 / 80)
    assert rows[1]["societal_mean_providers__hospital__total"] == pytest.approx(100 / 80)
