#!/usr/bin/env python3
"""BTC seed-0, validation-only check of phase-18 log-OLS retransformation.

For Gaussian errors, E[log(error**2)] = log(v) - gamma - log(2),
because error**2/v is chi-square with one degree of freedom. Add
gamma + log(2) BEFORE the original clamps and exponentiation. This is
an analytical Gaussian correction, not an empirical smearing estimate.
No test predictions, saved test arrays, or test metrics are read; the
training API's final evaluation slot is replaced with validation.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import scripts.phase18_conditional_variance as phase18  # noqa: E402


def main() -> None:
    rig = phase18.phase13.AssetRig("btc", phase18.phase15.ASSET_SPECS["btc"])
    config = rig.arm_config(phase18.RESIDUAL_ARM, 0)
    assert config.to_dict() == phase18.phase15.arm_config(phase18.ARM, 0).to_dict()
    data = rig.arm_data(phase18.RESIDUAL_ARM)
    validation_only = replace(data, test=data.validation)
    result = phase18.train_model(config, validation_only, close=rig.market.close)
    splits = ("train", "validation")
    arrays = {
        split: phase18.arrays_from_prediction(
            rig.prediction_arrays(result.model, phase18.RESIDUAL_ARM, split)
        )
        for split in splits
    }
    rv6 = {split: phase18.rv6_columns(rig, split) for split in splits}
    fits = phase18.fit_variants(arrays, rv6)
    correction = float(np.log(2.0) + np.euler_gamma)
    validation = arrays["validation"]
    error = validation["target"] - validation["mu"]
    corrected_variances = {
        "V0_no_cal": validation["variance"],
        "V1_multiplicative_ols": np.exp(
            np.clip(
                phase18.ols_log_predict(fits["coefficients_v1"], rv6["validation"])
                + correction,
                *phase18.LOG_CLAMP_V1,
            )
        )
        * validation["variance"],
        "V2_logvar_ols": np.exp(
            np.clip(
                phase18.ols_log_predict(fits["coefficients_v2"], rv6["validation"])
                + correction,
                phase18.LOG_FLOOR_V2,
                phase18.LOG_CEIL_V2,
            )
        ),
    }
    corrected = {
        name: phase18.phase11.gaussian_nll(error, variance)
        for name, variance in corrected_variances.items()
    }
    artifact = {
        "asset": "btc",
        "seed": 0,
        "scored_split": "validation",
        "test_predictions_or_metrics_read": False,
        "training_evaluation_slot": "validation substituted for test",
        "correction_derivation": "E[log(chi-square_1)] = -gamma - log(2)",
        "log_retransformation_correction": correction,
        "correction_before_original_clamps": True,
        "validation_nll_uncorrected": {
            name: fits["validation_nll"][name] for name in corrected
        },
        "validation_nll_corrected": corrected,
        "both_corrected_conditional_forms_lose_to_v0": all(
            corrected[name] > corrected["V0_no_cal"]
            for name in ("V1_multiplicative_ols", "V2_logvar_ols")
        ),
        "scope": "Single-cell diagnostic, not a new selection or promotion run",
    }
    output = phase18.DEFAULT_OUT / "retransformation_check.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2) + "\n")
    print(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    main()
