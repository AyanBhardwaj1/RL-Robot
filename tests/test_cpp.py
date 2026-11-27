"""The C++ capture-point controller (cpp/) must agree with breakpoint/humanoid.py."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from breakpoint.humanoid import Conditions, envelope, recover

CPP = Path(__file__).resolve().parent.parent / "cpp"


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.fail("a C++17 compiler (g++ or clang++) is required for the C++ port tests")
    out = tmp_path_factory.mktemp("cpp") / "breakpoint_cp"
    subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror", "-o", str(out),
                    str(CPP / "main.cpp")], check=True, capture_output=True, text=True, timeout=120)
    return out


def run(binary, *args):
    return json.loads(subprocess.run([str(binary), *map(str, args)], check=True, capture_output=True,
                                     text=True, timeout=120).stdout)


@pytest.mark.parametrize("imp,deg,lat,payload,mu", [
    (0, 0, 0, 0, 0.8), (40, 0, 0, 0, 0.8), (60, -90, 0, 0, 0.8), (95, 0, 0, 0, 0.8),
    (50, -90, 0.15, 0, 0.8), (30, 45, 0, 20, 0.8), (70, 0, 0, 0, 0.15),
    (60, 180, 0.025, 0, 0.8), (40, -135, 0.1, 10, 0.8), (45, 90, 0, 0, 0.8), (30, -90, 0, 0, 0.8), (60, 180, 0, 0, 0.1), (40, 180, 0, 0, 0.35), (55, 0, 0.05, 15, 0.45),
])
def test_cpp_recover_matches_python(binary, imp, deg, lat, payload, mu):
    got = run(binary, "recover", imp, deg, lat, payload, mu)
    py = recover(imp, deg, cond=Conditions(latency_s=lat, payload_kg=payload, friction=mu))
    assert got["recovered"] == py.recovered and got["steps"] == py.steps
    assert got["time_s"] == pytest.approx(py.time_s, abs=0.003)


def test_cpp_envelope_matches_python(binary):
    for lat in (0.0, 0.2):
        got = run(binary, "envelope", lat)
        py = envelope(cond=Conditions(latency_s=lat))
        assert got.keys() == py.keys()
        for k in py:
            assert got[k] == pytest.approx(py[k], abs=0.02), k


@pytest.mark.parametrize("body", ["biped", "wheeled", "wheel-legged"])
def test_cpp_realtime_step_is_fast(binary, body):
    b = run(binary, "bench", 0.3, body)
    assert b["ticks"] > 50
    assert b["step_us_p99"] < 200  # the control step itself, not the OS wake-up jitter


def test_cpp_negative_latency_is_treated_as_none(binary):
    got = run(binary, "recover", 40, 0, -0.5, 0, 0.8)
    py = recover(40, 0, cond=Conditions())
    assert got["recovered"] == py.recovered and got["steps"] == py.steps


@pytest.mark.parametrize("body", ["wheeled", "wheel-legged"])
@pytest.mark.parametrize("imp,deg,lat,payload,mu", [
    (0, 0, 0, 0, 0.8), (100, -90, 0, 0, 0.8), (130, 180, 0, 0, 0.8), (90, 45, 0.15, 10, 0.8),
    (70, 0, 0.3, 20, 0.4), (60, 135, 0, 0, 0.15), (150, -135, 0.05, 5, 0.9),
])
def test_cpp_wheeled_bodies_match_python(binary, body, imp, deg, lat, payload, mu):
    from breakpoint.humanoid import BODIES, recover_wheeled

    got = run(binary, "recover-wheeled", imp, deg, lat, payload, mu, body)
    py = recover_wheeled(imp, deg, BODIES[body], Conditions(latency_s=lat, payload_kg=payload, friction=mu))
    assert got["recovered"] == py.recovered, (got, py.reason)
    assert got["reason"].split()[0].rstrip(":") == py.reason.split()[0].rstrip(":")  # came / tipped / slipped / still: same outcome
    assert got["time_s"] == pytest.approx(py.time_s, abs=0.003)


def test_cpp_cli_rejects_bad_bench_and_body_arguments(binary):
    for args in (["bench", "0"], ["bench", "wheeled"], ["bench", "1", "bogus"], ["recover-wheeled", "10", "0", "0", "0", "0.8", "bogus"]):
        assert subprocess.run([str(binary), *args], capture_output=True, text=True, timeout=30, check=False).returncode == 2, args
    got = run(binary, "recover-wheeled", 0, 0, 0, 0, 0.0, "wheeled")  # zero friction: no division by zero
    assert got["recovered"] is True


@pytest.mark.parametrize("imp,deg,lat,payload,mu", [
    (47, -90, 0, 0, 0.8), (95, 180, 0, 0, 0.8), (60, 135, 0.05, 10, 0.8), (30, 0, 0, 0, 0.8), (70, 45, 0.1, 0, 0.5),
])
def test_cpp_hip_strategy_matches_python(binary, imp, deg, lat, payload, mu):
    from dataclasses import replace

    from breakpoint.humanoid import Humanoid

    got = run(binary, "recover", imp, deg, lat, payload, mu, 120)
    py = recover(imp, deg, replace(Humanoid(), hip_torque=120.0), Conditions(latency_s=lat, payload_kg=payload, friction=mu))
    assert got["recovered"] == py.recovered and got["steps"] == py.steps
    assert got["time_s"] == pytest.approx(py.time_s, abs=0.003)


@pytest.mark.parametrize("mode", ["residual", "scratch"])
def test_cpp_learned_policy_matches_python(binary, tmp_path, mode):
    import importlib.util

    import numpy as np

    from breakpoint.humanoid_rl import StepPolicy

    pol = StepPolicy(seed=9, hidden=16, mode=mode)
    rng = np.random.default_rng(3)
    pol.obs_norm.update(rng.standard_normal((40, 10)))
    pol.actor.W[-1] *= 30  # exercise the output clipping too
    pol.save(tmp_path / "p.npz")
    spec = importlib.util.spec_from_file_location("export_policy", CPP.parent / "scripts" / "export_policy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.export(tmp_path / "p.npz", tmp_path / "p.txt")
    for obs in rng.standard_normal((4, 10)):
        got = run(binary, "policy", tmp_path / "p.txt", *obs.tolist())
        assert np.allclose(got, pol.deterministic()(obs), atol=1e-12)
    b = run(binary, "bench-policy", tmp_path / "p.txt", 500)
    assert b["mode"] == mode and b["forward_us_p99"] < 500


def test_cpp_shield_matches_python(binary, tmp_path):
    import importlib.util

    import numpy as np

    from breakpoint.humanoid_rl import StepPolicy, shielded

    pol = StepPolicy(seed=2, hidden=16, mode="scratch")  # outputs near zero: a step close to the stance foot
    pol.save(tmp_path / "p.npz")
    spec = importlib.util.spec_from_file_location("export_policy", CPP.parent / "scripts" / "export_policy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.export(tmp_path / "p.npz", tmp_path / "p.txt")
    seen = set()
    for obs in np.random.default_rng(6).standard_normal((16, 10)) * 0.1:  # analytic steps of ~0-30 cm
        log = []
        want = shielded(pol.deterministic(), 0.1, log)(obs)
        got = run(binary, "shield", tmp_path / "p.txt", 0.1, *obs.tolist())
        assert np.allclose(got["correction"], want, atol=1e-12) and got["learned"] == log[0]
        seen.add(log[0])
    assert seen == {True, False}  # both branches exercised
