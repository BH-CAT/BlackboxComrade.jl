# Metropolis–Hastings moves by kind (see `MoveSpec`), as Comrade moves and stacks of moves.

_sky_metadata(post) = post.skymodel.metadata

# Log of the per-wavenumber factor `A_k(ρ) · rtnrm(ρ)` by which `genfield` multiplies the
# white coefficients of a field with spectral parameters `ρs`: `A_k` is the amplitude
# spectrum (`_log_raw_amplitude`) and `rtnrm = (Σ_k A_k² · dk)^(-1/2)`, with `k2` the squared
# wavenumbers of the plan and `dk` its cell area over 2π.
function _log_amplitude(base, ρs::Tuple, k2, dk)
    la = _log_raw_amplitude(base, ρs, k2)
    return la .- log(sum(exp.(2 .* la)) * dk) / 2
end

# `A_k = (1 + Σₙ (ρₙ² k²)ⁿ)^(-1/2)`
function _log_raw_amplitude(::MarkovRF, ρs, k2)
    q = one.(k2)
    for n in eachindex(ρs)
        q = q .+ (ρs[n]^2 .* k2) .^ n
    end
    return log.(q) ./ -2
end

# `A_k = (1 + ℓ² k²)^(-α/4)`
_log_raw_amplitude(::Matern, (ℓ, α), k2) = log1p.(ℓ^2 .* k2) .* (-α / 4)

# The Hartley transform `genfield` applies, `real(F v) + imag(F v)` with `F` the forward
# DFT; applying it twice multiplies by `length(v)`.
function _hartley(v)
    F = Comrade.VLBISkyModels.FFTW.fft(complex.(v))
    return real.(F) .+ imag.(F)
end

# Squared wavenumbers of the random-field plan and its cell area over 2π.
function _plan_wavenumbers(plan)
    return plan.kx .^ 2 .+ (plan.ky .^ 2)', step(plan.kx) * step(plan.ky) / (2π)
end

function _srf_base(post, kind)
    md = _sky_metadata(post)
    (hasproperty(md, :base) && md.base isa SRF) ||
        error("move \"$kind\" needs a stationary random-field sky model (Markov RF, order < 0, or Matérn, order = 0)")
    return md.base
end

# Non-centered sky fields: arrays `X` with a scalar scale `σX` (the rule `rescale_fields`
# uses).
_scaled_fields(sky) = [
    k for k in keys(sky)
        if sky[k] isa AbstractArray && get(sky, Symbol(:σ, k), nothing) isa Real
]

# The optic of sky field `field`, whose latent coordinates must be its white coefficients:
# the field moves rescale or shift them with Jacobians written for that case.
function _white_field(view, field)
    o = _sky_param(field)
    r = Comrade.coords(view, o)
    y = randn(Random.Xoshiro(1), dimension(view.tbase))
    vec(Comrade.value(view, y, o)) == y[r] || error(
        "sky field $field is not an identity leaf of the $(_space_label(view)) space; " *
            "the moves need its latent coordinates to be the white coefficients themselves"
    )
    return o
end

_space_label(view) = isnothing(Comrade.space(view)) ? "flat" : "StdNormal"

# Wavenumber magnitude of each white coefficient of a stationary random sky field (its
# Fourier mode), in units of the longest baseline of the data.
function _field_wavenumbers(post)
    md = _sky_metadata(post)
    plan = md.base.plan
    # `plan.kx` is π × the DFT frequency in cycles per pixel
    pix = abs(step(md.grid.X))
    umax = maximum(d -> maximum(hypot.(Comrade.datatable(d).baseline.U, Comrade.datatable(d).baseline.V)), post.data)
    return hypot.(plan.kx, plan.ky') ./ (π * pix * umax)
end

# 1.0 at the white coefficients of field `f` that a field move compensates, 0.0 elsewhere:
# every coefficient for `band = Inf`, else those with wavenumber at most `band` times the
# longest baseline.
function _band_mask(post, θ, f, band, kind)
    isinf(band) && return ones(size(θ.sky[f]))
    _srf_base(post, kind)
    kb = _field_wavenumbers(post)
    size(kb) == size(θ.sky[f]) ||
        error("move \"$kind\": field $f is not on the random-field plan grid $(size(kb))")
    m = Float64.(kb .<= band)
    any(isone, m) || error("move \"$kind\": band_limit = $band keeps no coefficient of field $f")
    return m
end

function _selected(spec::MoveSpec, available, what)
    isnothing(spec.params) && return available
    bad = setdiff(spec.params, String.(available))
    isempty(bad) || error(
        "move \"$(spec.kind)\": params $(bad) are not among the $what $(String.(available))"
    )
    return [a for a in available if String(a) in spec.params]
end

_reshaped(v, w) = reshape(vec(w), size(v))

function _field_scale_fields(θ, spec)
    fields = _selected(spec, _scaled_fields(θ.sky), "non-centered sky fields")
    isempty(fields) && error(
        "move \"field_scale\" found no non-centered field (an array `X` with a scalar " *
            "scale `σX`) among the sky parameters $(keys(θ.sky))"
    )
    return fields
end

function _rho_field_fields(θ, spec)
    withrho = [f for f in _scaled_fields(θ.sky) if get(θ.sky, Symbol(:ρ, f), nothing) isa Tuple]
    fields = _selected(spec, withrho, "stationary random fields")
    isempty(fields) && error(
        "move \"rho_field\" found no field `X` with a scale `σX` and spectral parameters " *
            "`ρX` among the sky parameters $(keys(θ.sky))"
    )
    return fields
end

function _mean_field_params(post, θ, spec)
    post.skymodel.f === _polexp_srf_sky || error(
        "move \"mean_field\" needs the PolExp stationary random-field sky model " *
            "(polrep = \"PolExp\", order ≤ 0)"
    )
    means = keys(get(θ.sky, :mean, NamedTuple()))
    isempty(means) && error("move \"mean_field\" needs a mean model with free parameters")
    return _selected(spec, collect(means), "mean-model parameters")
end

# The gain log-amplitudes that `"flux_gain"` shifts against `sky.flux.ftot`.
function _flux_gain_gains(θ, spec)
    isnothing(spec.params) ||
        error("move \"flux_gain\" takes no params; it trades sky.flux.ftot against the gain log-amplitudes")
    (haskey(θ.sky, :flux) && haskey(θ.sky.flux, :ftot)) || error(
        "move \"flux_gain\" needs a sampled total flux (a two-value [flux] ftot in the sky " *
            "config); the sky parameters are $(keys(θ.sky))"
    )
    # A per-station constant lg1μ carries a common shift for the cost of its own prior; the
    # lg1 chain would have to shift every integration of every site.
    haskey(θ.instrument, :lg1μ) && return @optic(_.instrument.lg1μ)
    haskey(θ.instrument, :lg1) || error(
        "move \"flux_gain\" needs a gain log-amplitude `lg1μ` or `lg1`; the instrument " *
            "parameters are $(keys(θ.instrument))"
    )
    _is_chain(θ.instrument.lg1) || error(
        "move \"flux_gain\" needs `lg1` to be a Gauss–Markov chain with fitted hyperparameters"
    )
    return @optic(_.instrument.lg1)
end

_sky_param(name) = PropertyLens{name}() ∘ @optic(_.sky)
_instrument_param(name) = PropertyLens{name}() ∘ @optic(_.instrument)

_param_name(o) = last(Comrade.fieldpath(o))

function _scalar_coordinate(view, o)
    r = Comrade.coords(view, o)
    length(r) == 1 || error("the parameter $(repr(o)) has $(length(r)) latent coordinates, not one")
    return first(r)
end

# `x` with `u` added to the latent coordinate `i`.
_shifted(x, i, u) = Comrade._with_coordinate(x, i, Comrade._rget(x, i) + u)

# The squared wavenumbers, cell area over 2π and spectrum type of the stationary random-field
# sky of the posterior `view` reads.
function _spectrum_grid(view)
    base = _sky_metadata(view.tbase.lpost).base
    k2, dk = _plan_wavenumbers(base.plan)
    return k2, dk, base.ps
end

"""
    FieldScaleMove(scale, field, mask, invariant) <: Comrade.AbstractMove

The `"field_scale"` move of the non-centered sky field `field` with scale `scale` (optics):
the latent coordinate of the scale moves by the step `u`, and each white coefficient of the
field where the 0/1 vector `mask` is 1 is multiplied by `σ / σ′`, with
`log|det ∂x′/∂x| = n_c log(σ / σ′)` for `n_c` such coefficients. The image depends on
`σ · X` only, so with every coefficient compensated (`invariant`) the likelihood is
unchanged; otherwise the image changes at the coefficients the mask leaves out.
"""
struct FieldScaleMove{S, F, M <: AbstractVector} <: Comrade.AbstractMove
    scale::S
    field::F
    mask::M
    invariant::Bool
end

Comrade.step_distribution(::FieldScaleMove) = Comrade.NormalStep()
Comrade.likelihood_invariant(m::FieldScaleMove) = m.invariant
Comrade.move_name(m::FieldScaleMove) = "field_scale[$(_param_name(m.field))]"

function Comrade.propose(m::FieldScaleMove, view::Comrade.CoordinateView, x, u)
    x′ = _shifted(x, first(Comrade.coords(view, m.scale)), u)
    logratio = log(Comrade.value(view, x, m.scale) / Comrade.value(view, x′, m.scale))
    r = Comrade.coords(view, m.field)
    x′[r] = x[r] .* exp.(m.mask .* logratio)
    return x′, sum(m.mask) * logratio
end

"""
    RhoFieldMove(spectrum, field, index, mask, invariant) <: Comrade.AbstractMove

The `"rho_field"` move of the spectral parameter `ρₙ`, `n = index`, of the stationary random
field `field` with spectral parameters `spectrum` (optics): a Markov RF correlation length,
or the Matérn outer scale `ℓ = ρ₁` or slope `α = ρ₂`. The latent coordinate of `ρₙ` moves by
the step `u`, and each white coefficient where the 0/1 vector `mask` is 1 is multiplied by
`A_k(ρ) rtnrm(ρ) / (A_k(ρ′) rtnrm(ρ′))`, the ratio of the factors `genfield` applies to it;
`log|det ∂x′/∂x|` is the sum of the logs of these ratios. With every coefficient compensated
(`invariant`) the field, and so the likelihood, is unchanged.
"""
struct RhoFieldMove{R, F, I, M <: AbstractVector} <: Comrade.AbstractMove
    spectrum::R
    field::F
    index::I
    mask::M
    invariant::Bool
end

Comrade.step_distribution(::RhoFieldMove) = Comrade.NormalStep()
Comrade.likelihood_invariant(m::RhoFieldMove) = m.invariant
Comrade.move_name(m::RhoFieldMove) = "rho_field[$(_param_name(m.field)),$(m.index)]"

function Comrade.propose(m::RhoFieldMove, view::Comrade.CoordinateView, x, u)
    x′ = _shifted(x, first(Comrade.coords(view, m.spectrum)) + m.index - 1, u)
    k2, dk, ps = _spectrum_grid(view)
    la(y) = vec(_log_amplitude(ps, Tuple(Comrade.value(view, y, m.spectrum)), k2, dk))
    dla = m.mask .* (la(x) .- la(x′))
    r = Comrade.coords(view, m.field)
    x′[r] = x[r] .* exp.(dla)
    return x′, sum(dla)
end

"""
    MeanFieldMove(index) <: Comrade.AbstractMove

The `"mean_field"` move of the mean-model parameter at latent coordinate `index` of the
PolExp stationary random-field sky: the coordinate moves by the step `u`, changing the mean
image `m → m′`, and the white coefficients of the log-intensity field `a` move by the inverse
of the linear map from coefficients to `σa · δa`, applied to `log m − log m′`. Then
`m′ exp(σa δa′) = m exp(σa δa)` pixel by pixel, so Stokes I, Q, U and V, and with them the
likelihood, are unchanged. The coefficient shift does not depend on the coefficients, so
`log|det ∂x′/∂x| = 0`.
"""
struct MeanFieldMove{I} <: Comrade.AbstractMove
    index::I
end

Comrade.step_distribution(::MeanFieldMove) = Comrade.NormalStep()
Comrade.likelihood_invariant(::MeanFieldMove) = true
Comrade.move_name(::MeanFieldMove) = "mean_field"

function Comrade.propose(m::MeanFieldMove, view::Comrade.CoordinateView, x, u)
    x′ = _shifted(x, m.index, u)
    md = _sky_metadata(view.tbase.lpost)
    logmean(y) = log.(baseimage(make_mean(md.meanmodel, md.grid, Comrade.value(view, y, @optic(_.sky.mean)))))
    k2, dk, ps = _spectrum_grid(view)
    σ = Comrade.value(view, x, @optic(_.sky.σa))
    la = _log_amplitude(ps, Tuple(Comrade.value(view, x, @optic(_.sky.ρa))), k2, dk)
    Δ = _hartley((logmean(x) .- logmean(x′)) ./ σ) .* exp.(.-la) ./ sqrt(length(la))
    r = Comrade.coords(view, @optic(_.sky.a))
    x′[r] = x[r] .+ vec(Δ)
    return x′, zero(eltype(x))
end

# --- builders by kind ---------------------------------------------------------------------
# Each returns `(move, initial_scale)` pairs, one per `MoveSet` entry; a move is an
# `AbstractMove` or a `Comrade.StackedMove`, and `initial_scale` is `nothing` for a sign step.

function _flux_gain_moves(post, view, θ, spec)
    move = Comrade.flux_gain_move(view; flux = @optic(_.sky.flux.ftot), gains = _flux_gain_gains(θ, spec))
    return [(move, something(spec.initial_scale, 0.05))]
end

# One move per field. The default initial scale is `2.4 / √(2n_c)`: with `n_c` compensated
# coefficients the scale's conditional width given the coefficients is near `1/√(2n_c)`.
function _field_scale_moves(post, view, θ, spec)
    return map(_field_scale_fields(θ, spec)) do f
        scale = _sky_param(Symbol(:σ, f))
        _scalar_coordinate(view, scale)
        mask = vec(_band_mask(post, θ, f, spec.band_limit, spec.kind))
        move = FieldScaleMove(scale, _white_field(view, f), mask, isinf(spec.band_limit))
        (move, something(spec.initial_scale, 2.4 / sqrt(2 * sum(mask))))
    end
end

# One stack per field, with one member per spectral parameter.
function _rho_field_moves(post, view, θ, spec)
    _srf_base(post, spec.kind)
    return map(_rho_field_fields(θ, spec)) do f
        spectrum = _sky_param(Symbol(:ρ, f))
        nterms = length(θ.sky[Symbol(:ρ, f)])
        length(Comrade.coords(view, spectrum)) == nterms ||
            error("the spectral parameters ρ$f do not have one latent coordinate each")
        field = _white_field(view, f)
        mask = vec(_band_mask(post, θ, f, spec.band_limit, spec.kind))
        moves = [RhoFieldMove(spectrum, field, n, mask, isinf(spec.band_limit)) for n in 1:nterms]
        (Comrade.StackedMove(moves; name = "rho_field[$f]"), something(spec.initial_scale, 0.05))
    end
end

# One stack, with one member per mean-model parameter.
function _mean_field_moves(post, view, θ, spec)
    isinf(spec.band_limit) ||
        error("move \"mean_field\" compensates the whole field `a`; remove band_limit")
    params = _mean_field_params(post, θ, spec)
    _srf_base(post, spec.kind)
    _white_field(view, :a)
    moves = [MeanFieldMove(_scalar_coordinate(view, PropertyLens{p}() ∘ _sky_param(:mean))) for p in params]
    return [(Comrade.StackedMove(moves; name = "mean_field[$(join(params, ","))]"), something(spec.initial_scale, 0.01))]
end

function _phase_sheet_moves(post, view, θ, spec)
    isnothing(spec.initial_scale) ||
        error("move \"phase_sheet\" takes discrete ±2π steps; remove initial_scale")
    terms = _selected(spec, collect(phase_chain_terms(θ)), "real-line phase chains")
    isempty(terms) && error(
        "move \"phase_sheet\" needs a real-line Gauss–Markov phase chain among $(PHASE_CHAIN_TERMS); the model has none"
    )
    return [(Comrade.phase_sheet_moves(view, _instrument_param(t)), nothing) for t in terms]
end

function _chain_hyper_terms(θ, spec)
    available = [t for t in keys(θ.instrument) if _is_chain(θ.instrument[t]) && !isempty(θ.instrument[t].hyperparams)]
    terms = _selected(spec, available, "Gauss–Markov chains with fitted hyperparameters")
    isempty(terms) && error(
        "move \"chain_hyper\" needs an instrument Gauss–Markov chain with fitted " *
            "hyperparameters; the instrument parameters are $(keys(θ.instrument))"
    )
    return terms
end

function _chain_hyper_moves(post, view, θ, spec)
    return [
        (Comrade.chain_hyper_moves(view, _instrument_param(t)), something(spec.initial_scale, 0.1))
            for t in _chain_hyper_terms(θ, spec)
    ]
end

const _MOVE_BUILDERS = Dict(
    "flux_gain" => _flux_gain_moves,
    "field_scale" => _field_scale_moves,
    "rho_field" => _rho_field_moves,
    "mean_field" => _mean_field_moves,
    "phase_sheet" => _phase_sheet_moves,
    "chain_hyper" => _chain_hyper_moves,
)

"""
    build_moves(post::VLBIPosterior, specs, θ0; space = nothing, output = nothing) -> Comrade.MoveSet

The moves the [`MoveSpec`](@ref)s `specs` describe for `post` in the latent space `space`
(`nothing` for flat, or `ProbabilityTransports.StdNormal()`), as a `Comrade.MoveSet`, the
`between_chunks` hook of the Reactant NUTS sampler. Its entries, in the order of `specs`:

  - `"flux_gain"`: `Comrade.flux_gain_move` on `sky.flux.ftot` and `instrument.lg1μ` (or
    the `instrument.lg1` chain);
  - `"field_scale"`: a [`FieldScaleMove`](@ref) per non-centered sky field;
  - `"rho_field"`: a stack of [`RhoFieldMove`](@ref)s per field, one per spectral parameter;
  - `"mean_field"`: a stack of [`MeanFieldMove`](@ref)s, one per mean-model parameter;
  - `"phase_sheet"`: `Comrade.phase_sheet_moves` per real-line phase chain
    (`$(PHASE_CHAIN_TERMS)`);
  - `"chain_hyper"`: `Comrade.chain_hyper_moves` per instrument chain term.

Each entry takes its spec's `rounds` (sweeps per call), `target_accept` and
`initial_scale` (default per kind: 0.05 for the flux and a spectral parameter,
`2.4 / √(2n_c)` for a field scale with `n_c` compensated coefficients, 0.01 for a mean-model
parameter, 0.1 for a chain hyperparameter). The `MoveSet` records its statistics with a
`Comrade.MoveCounts` that writes them to `output`.

Errors if a move does not apply to the model, or if at `θ0` (a constrained parameter point
of `post`) a move that should leave the likelihood unchanged does not.
"""
function build_moves(post::VLBIPosterior, specs, θ0; space = nothing, output = nothing)
    θ0 = Comrade.Adapt.adapt(Array, θ0)
    view = Comrade.CoordinateView(post, space)
    moves, rounds, target_accept, initial_scale = Any[], Int[], Float64[], Any[]
    for spec in specs
        haskey(_MOVE_BUILDERS, spec.kind) ||
            error("unknown move kind \"$(spec.kind)\". Allowed: $(collect(MOVE_KINDS))")
        for (m, τ) in _MOVE_BUILDERS[spec.kind](post, view, θ0, spec)
            push!(moves, m)
            push!(initial_scale, τ)
            push!(rounds, spec.rounds)
            push!(target_accept, spec.target_accept)
        end
    end
    return Comrade.MoveSet(
        post, moves; space, θ0, rounds, initial_scale, target_accept,
        recorder = Comrade.MoveCounts(; output)
    )
end

"""
    family_summary(mps) -> Vector{NamedTuple}

The statistics of each member of the move families of the `Comrade.move_params` `mps`: its
`name`, step scale `τ`, and the `proposed` and `accepted` counts in `warmup` and `sampling`.
"""
family_summary(mps) = [
    (;
        name = Comrade.member_name(mp.family, k), τ = mp.τ[k],
        warmup = (proposed = mp.counts.warmup.proposed[k], accepted = mp.counts.warmup.accepted[k]),
        sampling = (proposed = mp.counts.sampling.proposed[k], accepted = mp.counts.sampling.accepted[k]),
    )
        for mp in mps for k in 1:Comrade.nmembers(mp.family)
]

_family_names(mps) = [Comrade.member_name(mp.family, k) for mp in mps for k in 1:Comrade.nmembers(mp.family)]

"""
    move_state(mps)

The state that the runs of the move families of the `Comrade.move_params` `mps` change: the
names of their members, and the step scales and counts of each. [`restore_moves!`](@ref)
sets it back.
"""
move_state(mps::Tuple) = (;
    names = _family_names(mps), τ = [copy(mp.τ) for mp in mps], counts = [deepcopy(mp.counts) for mp in mps],
)

"""
    check_move_state(mps, state)

Throws unless [`restore_moves!`](@ref) can set the move families `mps` to the
[`move_state`](@ref) `state`: both are `nothing`, or `state` holds families with members of
the same names.
"""
function check_move_state(::Nothing, state)
    isnothing(state) || error("the warmup checkpoint holds the state of moves; this run has none")
    return nothing
end

function check_move_state(mps::Tuple, state)
    isnothing(state) && error("the warmup checkpoint holds no moves; this run has moves")
    names = _family_names(mps)
    saved = hasproperty(state, :names) ? state.names : "of another version of BlackboxComrade"
    isequal(saved, names) || error("the warmup checkpoint holds the moves $saved; this run has $names")
    return nothing
end

"""
    restore_moves!(mps, state)

The move families `mps` with the step scales and counts of the [`move_state`](@ref) `state`:
nothing for no moves, which must have no state. It throws before changing `mps` unless
`check_move_state(mps, state)` passes.
"""
function restore_moves!(::Nothing, state)
    check_move_state(nothing, state)
    return nothing
end

function restore_moves!(mps::Tuple, state)
    check_move_state(mps, state)
    for (mp, τ, counts) in zip(mps, state.τ, state.counts)
        copyto!(mp.τ, τ)
        for phase in (:warmup, :sampling), c in (:proposed, :accepted)
            copyto!(mp.counts[phase][c], counts[phase][c])
        end
    end
    return mps
end
