"""
FastAPI backend — HMM TP (Part 1 & Part 2)
Run:  uvicorn backend.main:app --reload --port 8000
"""
from __future__ import annotations

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
from typing import Any

from backend.algorithms import (
    forward_algo,
    backward_algo,
    viterbi,
    run_brise_algorithms,
    forward_algorithm_p2,
    backward_algorithm_p2,
    viterbi_algorithm_p2,
    gamma_posterior,
    baum_welch_discrete,
)

app = FastAPI(title="HMM TP API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
#  Schemas
# ─────────────────────────────────────────────

class Part1Request(BaseModel):
    pi: list[float]
    A: list[list[float]]
    B: list[list[float]]
    algorithm: str  # "forward" | "backward" | "viterbi" | "all"

    @field_validator("algorithm")
    @classmethod
    def check_algo(cls, v):
        allowed = {"forward", "backward", "viterbi", "all"}
        if v not in allowed:
            raise ValueError(f"algorithm must be one of {allowed}")
        return v


class Part2Request(BaseModel):
    pi: list[float]
    A: list[list[float]]
    B: list[list[float]]
    observation_sequence: list[int]
    state_names: list[str]
    algorithm: str  # "forward" | "backward" | "viterbi" | "gamma" | "all"

    @field_validator("algorithm")
    @classmethod
    def check_algo(cls, v):
        allowed = {"forward", "backward", "viterbi", "gamma", "all"}
        if v not in allowed:
            raise ValueError(f"algorithm must be one of {allowed}")
        return v


class BaumWelchRequest(BaseModel):
    pi: list[list[float]]          # shape (1, N)
    A: list[list[float]]           # shape (N, N)
    B_obs_keys: list[str]          # observation symbols e.g. ["s","Ed","off"]
    B_diag_values: list[list[float]]  # diagonal of each emission matrix (N per symbol)
    observation_sequence: list[str]   # e.g. ["s","Ed","off"]


# ─────────────────────────────────────────────
#  Health
# ─────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


# ─────────────────────────────────────────────
#  Part 1 — "La petite brise la glace"
# ─────────────────────────────────────────────

@app.get("/part1/brise")
def get_brise_results():
    """Run all algorithms on the fixed 'petite brise' corpus."""
    try:
        result = run_brise_algorithms()
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ─────────────────────────────────────────────
#  Part 1 — Custom matrices
# ─────────────────────────────────────────────

@app.post("/part1/run")
def run_part1(req: Part1Request):
    """Run Part-1 algorithms with user-supplied pi, A, B."""
    try:
        pi = np.array(req.pi)
        A = np.array(req.A)
        B = np.array(req.B)
        N, T = B.shape
        result: dict[str, Any] = {}

        if req.algorithm in ("forward", "all"):
            p, alpha = forward_algo(pi, A, B, N, T)
            result["forward"] = {"proba": p, "alpha": alpha}

        if req.algorithm in ("backward", "all"):
            p, beta = backward_algo(pi, A, B, N, T)
            result["backward"] = {"proba": p, "beta": beta}

        if req.algorithm in ("viterbi", "all"):
            path, best_prob, V = viterbi(pi, A, B, N, T)
            result["viterbi"] = {"path": path, "best_prob": best_prob, "V": V}

        return result
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ─────────────────────────────────────────────
#  Part 2 — Forward / Backward / Viterbi / Gamma
# ─────────────────────────────────────────────

@app.post("/part2/run")
def run_part2(req: Part2Request):
    """Run Part-2 pure-Python algorithms with user input."""
    try:
        pi = req.pi
        A = req.A
        B = req.B
        O = req.observation_sequence
        states = req.state_names

        # Validate indices
        n_obs = len(B[0]) if B else 0
        if any(o >= n_obs or o < 0 for o in O):
            raise ValueError(f"Observation indices must be in [0, {n_obs - 1}]")

        result: dict[str, Any] = {}

        fwd_p, alpha = forward_algorithm_p2(O, pi, A, B)
        bwd_p, beta = backward_algorithm_p2(O, pi, A, B)

        if req.algorithm in ("forward", "all"):
            result["forward"] = {"proba": fwd_p, "alpha": alpha}

        if req.algorithm in ("backward", "all"):
            result["backward"] = {"proba": bwd_p, "beta": beta}

        if req.algorithm in ("viterbi", "all"):
            path, prob, delta = viterbi_algorithm_p2(O, pi, A, B, states)
            result["viterbi"] = {"path": path, "best_prob": prob, "delta": delta}

        if req.algorithm in ("gamma", "all"):
            gam = gamma_posterior(alpha, beta, fwd_p, states)
            result["gamma"] = gam

        return result
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ─────────────────────────────────────────────
#  Part 2 — Baum-Welch
# ─────────────────────────────────────────────

@app.post("/part2/baum-welch")
def run_baum_welch(req: BaumWelchRequest):
    """Run one iteration of Baum-Welch with diagonal emission matrices."""
    try:
        pi_np = np.array(req.pi)
        A_np = np.array(req.A)
        N = A_np.shape[0]

        if len(req.B_obs_keys) != len(req.B_diag_values):
            raise ValueError("B_obs_keys and B_diag_values must have same length")

        B_matrices = {}
        for key, diag in zip(req.B_obs_keys, req.B_diag_values):
            if len(diag) != N:
                raise ValueError(f"Diagonal for '{key}' must have {N} values")
            B_matrices[key] = np.diag(diag)

        new_pi, new_A, new_B, likelihood, alphas, betas, gammas, xis = baum_welch_discrete(
            pi_np, A_np, B_matrices, req.observation_sequence
        )

        # Convert all intermediate data to JSON-serialisable types
        def np_to_list(arr):
            if isinstance(arr, np.ndarray):
                return arr.tolist()
            return arr

        # alphas: list of (1,N) arrays → list of lists
        alphas_list = [alpha.ravel().tolist() for alpha in alphas]
        betas_list  = [beta.ravel().tolist() for beta in betas]
        gammas_list = [gamma.ravel().tolist() for gamma in gammas]
        xis_list    = [xi.tolist() for xi in xis]   # each xi is (N,N)

        # M-step computed values
        m_step = {
            "xi_sum": np.sum(xis, axis=0).tolist(),
            "gamma_sum_no_last": np.sum(gammas[:-1], axis=0).ravel().tolist(),
            "gamma_sum_all": np.sum(gammas, axis=0).ravel().tolist(),
        }

        return {
            "likelihood": likelihood,
            "new_pi": new_pi.tolist(),
            "new_A": new_A.tolist(),
            "new_B": {k: np.diag(v).tolist() for k, v in new_B.items()},
            "steps": {
                "observations": req.observation_sequence,
                "alphas": alphas_list,
                "betas": betas_list,
                "gammas": gammas_list,
                "xis": xis_list,
                "m_step": m_step,
            }
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))