import torch

from bayesian_neural.model import BayesianReturnModel
from bayesian_neural.probability import StaticPosterior
from bayesian_neural.rich import fit_rich_transform


def _model():
    return BayesianReturnModel(
        window_size=6,
        num_features=5,
        encoder_channels=4,
        encoder_blocks=3,
        kernel_size=3,
        activation="silu",
        prior_precision=5.0,
        variance_shape_prior=2.5,
        variance_scale_prior=1.5,
        process_std_init=0.05,
        minimum_process_std=1e-5,
        maximum_process_std=0.5,
        variance_discount_init=0.98,
        minimum_variance_discount=0.75,
        maximum_variance_discount=0.995,
        relative_noise_log_range=2.0,
    )


def _condition_for_rich(model: BayesianReturnModel) -> None:
    dimension = model.posterior_dimension
    posterior = StaticPosterior(
        mean=torch.linspace(-0.5, 0.5, dimension, dtype=torch.float64),
        precision_cholesky=torch.eye(dimension, dtype=torch.float64),
        variance_shape=torch.tensor(8.0, dtype=torch.float64),
        variance_scale=torch.tensor(2.0, dtype=torch.float64),
        negative_log_evidence=torch.tensor(0.0, dtype=torch.float64),
    )
    model.set_static_posterior(posterior)


def _fit(model: BayesianReturnModel, inputs: torch.Tensor, max_condition=1e6):
    return fit_rich_transform(
        model,
        inputs,
        anchors=16,
        anchor_pool_multiplier=4,
        ridge=1e-3,
        strength=1.0,
        jitter=1e-9,
        max_condition_number=max_condition,
    )


def test_rich_metric_is_psd_inflation_of_bll_kernel():
    torch.manual_seed(3)
    model = _model()
    _condition_for_rich(model)
    inputs = torch.randn(30, 6, 5)
    diagnostics = _fit(model, inputs)
    dimension = model.posterior_dimension
    metric = model.rich_transform.double() @ model.rich_transform.double().T
    eigenvalues = torch.linalg.eigvalsh(
        metric - torch.eye(dimension, dtype=torch.float64)
    )
    assert eigenvalues.min() >= -2e-6
    vector = torch.randn(20, dimension, dtype=torch.float64)
    base = vector.square().sum(dim=1)
    rich = torch.einsum("bi,ij,bj->b", vector, metric, vector)
    assert torch.all(rich >= base - 1e-6)
    assert diagnostics.anchors == 16
    assert diagnostics.chronological_anchors >= 2
    assert diagnostics.candidate_pool == 30
    assert diagnostics.encoder_parameters > 0
    assert 0.0 <= diagnostics.projection_residual_ratio <= 1.000001


def test_rich_posterior_leverage_dominates_standard_bll():
    torch.manual_seed(11)
    model = _model()
    _condition_for_rich(model)
    train_inputs = torch.randn(40, 6, 5)
    _fit(model, train_inputs)

    with torch.no_grad():
        raw_train, _, _, _ = model.raw_design_and_noise(train_inputs)
        raw_train = raw_train.double()
        transform = model.rich_transform.double()
        dimension = model.posterior_dimension
        prior = 5.0 * torch.eye(dimension, dtype=torch.float64)
        standard_covariance = torch.linalg.inv(prior + raw_train.T @ raw_train)
        rich_train = raw_train @ transform
        rich_covariance = torch.linalg.inv(prior + rich_train.T @ rich_train)

        raw_test, _, _, _ = model.raw_design_and_noise(torch.randn(80, 6, 5))
        raw_test = raw_test.double()
        standard = torch.einsum(
            "bi,ij,bj->b", raw_test, standard_covariance, raw_test
        )
        rich_test = raw_test @ transform
        rich = torch.einsum(
            "bi,ij,bj->b", rich_test, rich_covariance, rich_test
        )
    assert torch.all(rich >= standard - 1e-10)


def test_rich_metric_condition_number_is_capped():
    torch.manual_seed(17)
    model = _model()
    _condition_for_rich(model)
    diagnostics = _fit(model, torch.randn(30, 6, 5), max_condition=3.0)
    metric = model.rich_transform.double() @ model.rich_transform.double().T
    eigenvalues = torch.linalg.eigvalsh(metric)
    assert float(eigenvalues.max() / eigenvalues.min()) <= 3.000001
    assert diagnostics.metric_condition_number <= 3.000001


def test_extrapolation_coordinates_increase_bayesian_leverage():
    torch.manual_seed(23)
    model = _model()
    _condition_for_rich(model)
    ordinary = model.predict_static(torch.zeros(1, 6, 5))
    far = model.predict_static(torch.full((1, 6, 5), 1000.0))
    assert far.leverage.item() > ordinary.leverage.item() + 10.0
    assert far.epistemic_variance.item() > ordinary.epistemic_variance.item()
