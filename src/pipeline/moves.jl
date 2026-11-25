# Metropolis–Hastings moves by kind (see `MoveSpec`): Comrade `AbstractMove`s for the
# `between_chunks` hook of the Reactant NUTS sampler, and Comrade move families for the
# compiled blocks of the KineticSamplers chains.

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

# The path of sky field `field`, whose latent coordinates must be its white coefficients:
# the field moves rescale or shift them with Jacobians written for that case.
function _white_field(view, field)
    path = (:sky, field)
    r = Comrade.coords(view, path)
    y = randn(Random.Xoshiro(1), dimension(view.tbase))
    vec(Comrade.value(view, y, path)) == y[r] || error(
        "sky field $field is not an identity leaf of the $(_space_label(view)) space; " *
            "the moves need its latent coordinates to be the white coefficients themselves"
    )
    return path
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

# --- builders by kind ---------------------------------------------------------------------
# Each returns the moves and their initial step scales (`nothing` for a move without one).

# The gain log-amplitudes that `"flux_gain"` shifts against `sky.flux.ftot`.
function _flux_gain_path(θ, spec)
    isnothing(spec.params) ||
        error("move \"flux_gain\" takes no params; it trades sky.flux.ftot against the gain log-amplitudes")
    (haskey(θ.sky, :flux) && haskey(θ.sky.flux, :ftot)) || error(
        "move \"flux_gain\" needs a sampled total flux (a two-value [flux] ftot in the sky " *
            "config); the sky parameters are $(keys(θ.sky))"
    )
    # A per-station constant lg1μ carries a common shift for the cost of its own prior; the
    # lg1 chain would have to shift every integration of every site.
    haskey(θ.instrument, :lg1μ) && return (:instrument, :lg1μ)
    haskey(θ.instrument, :lg1) || error(
        "move \"flux_gain\" needs a gain log-amplitude `lg1μ` or `lg1`; the instrument " *
            "parameters are $(keys(θ.instrument))"
    )
    _is_chain(θ.instrument.lg1) || error(
        "move \"flux_gain\" needs `lg1` to be a Gauss–Markov chain with fitted hyperparameters"
    )
    return (:instrument, :lg1)
end

function _flux_gain_moves(post, view, θ, spec)
    gains = _flux_gain_path(θ, spec)
    return [Comrade.flux_gain_move(view; flux = (:sky, :flux, :ftot), gains)],
        [something(spec.initial_scale, 0.05)]
end

"""
    _field_scale_moves(post, view, θ, spec)

`"field_scale"` moves: trade each non-centered sky field `X` against its scale `σX`: the
latent coordinate of `σX` moves by `u` and each compensated coefficient `X_k → X_k · σX / σX′`,
with `log|det ∂x′/∂x| = n_c log(σX / σX′)` for `n_c` compensated coefficients.

With `spec.band_limit = Inf` every coefficient is compensated; the image depends on `σX .* X`
only, so the likelihood is unchanged and the move is accepted on the prior alone. A finite
`band_limit` (stationary random fields only) compensates only the coefficients with
wavenumber up to `band_limit` times the longest baseline. The rest keep their values, so the
image changes at those wavenumbers and the move is accepted on the full posterior; in exchange
the scale's conditional width given the coefficients is near `1/√(2n_c)` instead of
`1/√(2n)`. The default initial scale is `2.4 / √(2n_c)`.
"""
function _field_scale_moves(post, view, θ, spec)
    fields = _field_scale_fields(θ, spec)
    moves_scales = map(fields) do f
        path = _white_field(view, f)
        spath = (:sky, Symbol(:σ, f))
        logratio(x, x′, ctx) = log(Comrade.value(ctx.view, x, spath) / Comrade.value(ctx.view, x′, spath))
        mask = _band_mask(post, θ, f, spec.band_limit, "field_scale")
        key = Symbol(:field_scale_mask_, f)
        nc = sum(mask)
        move = Comrade.CompensatedMove(
            "field_scale[$f]", view, spath, path,
            (vX, x, x′, ctx) -> vX .* exp.(_reshaped(vX, getfield(ctx, key)) .* logratio(x, x′, ctx));
            logdet = (vX, x, x′, ctx) -> nc * logratio(x, x′, ctx),
            likelihood_invariant = isinf(spec.band_limit), context = NamedTuple{(key,)}((mask,)),
            traceable = true
        )
        move, something(spec.initial_scale, 2.4 / sqrt(2nc))
    end
    return first.(moves_scales), last.(moves_scales)
end

"""
    _rho_field_moves(post, view, θ, spec)

`"rho_field"` moves: trade one spectral parameter `ρₙ` of a stationary random field `X` (a
Markov RF correlation length, or the Matérn outer scale `ℓ = ρ₁` or slope `α = ρ₂`) against its
white coefficients: the latent coordinate of `ρₙ` moves by `u` and each compensated
coefficient is multiplied by `A_k(ρ) rtnrm(ρ) / (A_k(ρ′) rtnrm(ρ′))`, the ratio of the
factors `genfield` applies to it, with
`log|det ∂x′/∂x| = Σ_k log(A_k(ρ) rtnrm(ρ)) − log(A_k(ρ′) rtnrm(ρ′))` over the compensated
coefficients. Each term of each field is its own move.

With `spec.band_limit = Inf` every coefficient is compensated, so the field and the
likelihood are unchanged and the move is accepted on the prior alone. A finite `band_limit`
compensates only the coefficients with wavenumber up to `band_limit` times the longest
baseline and is accepted on the full posterior, as for `"field_scale"`.
"""
function _rho_field_moves(post, view, θ, spec)
    base = _srf_base(post, "rho_field")
    k2, dk = _plan_wavenumbers(base.plan)
    k2 = collect(k2)
    fields = _rho_field_fields(θ, spec)
    moves = mapreduce(vcat, fields) do f
        path = _white_field(view, f)
        rpath = (:sky, Symbol(:ρ, f))
        nterms = length(θ.sky[rpath[2]])
        length(Comrade.coords(view, rpath)) == nterms ||
            error("the spectral parameters ρ$f do not have one latent coordinate each")
        la(x, ctx) = _log_amplitude(base.ps, Comrade.value(ctx.view, x, rpath), ctx.k2, dk)
        mask = _band_mask(post, θ, f, spec.band_limit, "rho_field")
        key = Symbol(:rho_field_mask_, f)
        dla(x, x′, ctx) = getfield(ctx, key) .* (la(x, ctx) .- la(x′, ctx))
        map(1:nterms) do n
            Comrade.CompensatedMove(
                "rho_field[$f,$n]", view, rpath, path,
                (vX, x, x′, ctx) -> vX .* _reshaped(vX, exp.(dla(x, x′, ctx)));
                index = n, logdet = (vX, x, x′, ctx) -> sum(dla(x, x′, ctx)),
                likelihood_invariant = isinf(spec.band_limit),
                context = merge((; k2), NamedTuple{(key,)}((mask,))), traceable = true
            )
        end
    end
    return moves, fill(something(spec.initial_scale, 0.05), length(moves))
end

"""
    _mean_field_moves(post, view, θ, spec)

`"mean_field"` moves: trade one mean-model parameter against the log-intensity field `a` of the PolExp stationary
random-field sky model: the parameter's latent coordinate moves by `u`, changing the mean image
`m → m′`, and the white coefficients of `a` move by the inverse of the linear map from
coefficients to `σa · δa`, applied to `log m − log m′`. Then `m′ exp(σa δa′) = m exp(σa δa)`
pixelwise and Stokes I, Q, U and V, the flux normalization and the centering are all
unchanged. The coefficient shift depends on the other coordinates only, so
`log|det ∂x′/∂x| = 0`.
"""
function _mean_field_moves(post, view, θ, spec)
    params = _mean_field_params(post, θ, spec)
    base = _srf_base(post, "mean_field")
    k2, dk = _plan_wavenumbers(base.plan)
    k2 = collect(k2)
    path = _white_field(view, :a)
    function logmean(x, ctx)
        md = _sky_metadata(ctx.view.tbase.lpost)
        return log.(baseimage(make_mean(md.meanmodel, md.grid, Comrade.value(ctx.view, x, (:sky, :mean)))))
    end
    compensate = function (va, x, x′, ctx)
        σ = Comrade.value(ctx.view, x, (:sky, :σa))
        la = _log_amplitude(base.ps, Comrade.value(ctx.view, x, (:sky, :ρa)), ctx.k2, dk)
        Δ = _hartley((logmean(x, ctx) .- logmean(x′, ctx)) ./ σ) .* exp.(.-la) ./ sqrt(length(la))
        return va .+ _reshaped(va, Δ)
    end
    moves = map(params) do p
        mpath = (:sky, :mean, p)
        length(Comrade.coords(view, mpath)) == 1 ||
            error("mean-model parameter $p does not have one latent coordinate")
        Comrade.CompensatedMove(
            "mean_field[$p]", view, mpath, path, compensate;
            likelihood_invariant = true, context = (; k2), traceable = true
        )
    end
    return moves, fill(something(spec.initial_scale, 0.01), length(moves))
end

function _phase_sheet_moves(post, view, θ, spec)
    isnothing(spec.initial_scale) ||
        error("move \"phase_sheet\" takes discrete ±2π steps; remove initial_scale")
    terms = _selected(spec, collect(phase_chain_terms(θ)), "real-line phase chains")
    isempty(terms) && error(
        "move \"phase_sheet\" needs a real-line Gauss–Markov phase chain among $(PHASE_CHAIN_TERMS); the model has none"
    )
    return [Comrade.PhaseSheetMove(post, Tuple(terms); space = Comrade.space(view))], [nothing]
end

"""
    _chain_hyper_moves(post, view, θ, spec)

`"chain_hyper"` moves: `Comrade.chain_hyper_moves` for each instrument Gauss–Markov chain
term with fitted hyperparameters, one move per term and hyperparameter field.
"""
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
    terms = _chain_hyper_terms(θ, spec)
    moves = mapreduce(t -> Comrade.chain_hyper_moves(view, (:instrument, t)), vcat, terms)
    return moves, fill(something(spec.initial_scale, 0.1), length(moves))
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
`between_chunks` hook of the Reactant NUTS sampler. A spec expands to one move per field
(`"field_scale"`), per field and spectral parameter (`"rho_field"`), or per mean-model
parameter (`"mean_field"`); `"flux_gain"` is `Comrade.flux_gain_move` on `sky.flux.ftot`
and `instrument.lg1`, `"phase_sheet"` is one `Comrade.PhaseSheetMove` over the
real-line phase chains (`$(PHASE_CHAIN_TERMS)`), and `"chain_hyper"` expands to one
`Comrade.ChainHyperMove` per chain term and hyperparameter field. Each move takes its spec's
`rounds`, `target_accept` and `initial_scale` (default per kind); `output` is where the
`MoveSet` writes its statistics.

Errors if a move does not apply to the model, or if at `θ0` (a constrained parameter point
of `post`) a move that should leave the likelihood unchanged does not.
"""
function build_moves(post::VLBIPosterior, specs, θ0; space = nothing, output = nothing)
    θ0 = Comrade.Adapt.adapt(Array, θ0)
    view = Comrade.CoordinateView(post, space)
    moves, rounds, target_accept, initial_scale = Comrade.AbstractMove[], Int[], Float64[], Any[]
    for spec in specs
        haskey(_MOVE_BUILDERS, spec.kind) ||
            error("unknown move kind \"$(spec.kind)\". Allowed: $(collect(MOVE_KINDS))")
        ms, scales = _MOVE_BUILDERS[spec.kind](post, view, θ0, spec)
        append!(moves, ms)
        append!(initial_scale, scales)
        append!(rounds, fill(spec.rounds, length(ms)))
        append!(target_accept, fill(spec.target_accept, length(ms)))
    end
    return Comrade.MoveSet(post, moves; space, θ0, rounds, initial_scale, target_accept, output)
end

# --- move families --------------------------------------------------------------------------
# A family's array fields are type parameters, so that `Reactant.to_rarray` moves them to the
# device; its member index `k` may then be a traced number, and the proposal selects the data
# of member `k` by indexing those arrays or by `ifelse`, never by branching on `k`.

"""
    FieldScale <: Comrade.AbstractMoveFamily

The `"field_scale"` moves of one [`MoveSpec`](@ref) as a Comrade move family, one member per
non-centered sky field `X`: the latent coordinate of the scale `σX` moves by `u`, and each
compensated white coefficient `X_k → X_k · σX / σX′`, with
`log|det ∂x′/∂x| = n_c log(σX / σX′)` for `n_c` compensated coefficients. With
`band_limit = Inf` every coefficient is compensated and the likelihood is unchanged; otherwise
those with wavenumber up to `band_limit` times the longest baseline. See
[`build_move_families`](@ref).
"""
struct FieldScale{N, S <: Tuple, I <: AbstractVector, V <: AbstractVector} <: Comrade.AbstractMoveFamily
    fields::NTuple{N, Symbol}
    scales::S
    scale_coords::NTuple{N, Int}
    shift::I
    start::I
    len::Int
    masks::V
    ncomp::V
    invariant::Bool
end

"""
    RhoField <: Comrade.AbstractMoveFamily

The `"rho_field"` moves of one [`MoveSpec`](@ref) as a Comrade move family, one member per
stationary random field `X` and spectral parameter `ρₙ`: the latent coordinate of `ρₙ` moves by
`u`, and each compensated white coefficient is multiplied by
`A_k(ρ) rtnrm(ρ) / (A_k(ρ′) rtnrm(ρ′))`, the ratio of the factors `genfield` applies to it, with
`log|det ∂x′/∂x|` the sum of the logs of these ratios. The coefficients compensated follow
`band_limit` as for [`FieldScale`](@ref).
"""
struct RhoField{N, R <: Tuple, I <: AbstractVector, V <: AbstractVector, K <: AbstractMatrix, P} <: Comrade.AbstractMoveFamily
    fields::NTuple{N, Symbol}
    terms::NTuple{N, Int}
    spectra::R
    spectrum_coords::NTuple{N, Int}
    nterms::Int
    shift::I
    start::I
    len::Int
    masks::V
    k2::K
    ps::P
    dk::Float64
    invariant::Bool
end

"""
    MeanField <: Comrade.AbstractMoveFamily

The `"mean_field"` moves of one [`MoveSpec`](@ref) as a Comrade move family, one member per
mean-model parameter of the PolExp stationary random-field sky: the parameter's latent
coordinate moves by `u`, changing the mean image `m → m′`, and the white coefficients of the
log-intensity field `a` move by the inverse of the linear map from coefficients to `σa · δa`,
applied to `log m − log m′`. The image is unchanged pixel by pixel, so the likelihood is too,
and `log|det ∂x′/∂x| = 0`.
"""
struct MeanField{N, I <: AbstractVector, T, S, R, M, G, K <: AbstractMatrix, P} <: Comrade.AbstractMoveFamily
    params::NTuple{N, Symbol}
    shift::I
    mean::T
    mean_coords::Int
    mean_len::Int
    scale::S
    scale_coord::Int
    spectrum::R
    spectrum_coords::Int
    nterms::Int
    start::Int
    len::Int
    meanmodel::M
    grid::G
    k2::K
    ps::P
    dk::Float64
end

Comrade.nmembers(f::Union{FieldScale, RhoField, MeanField}) = length(f.shift)
Comrade.member_name(f::FieldScale, k) = "field_scale[$(f.fields[k])]"
Comrade.member_name(f::RhoField, k) = "rho_field[$(f.fields[k]),$(f.terms[k])]"
Comrade.member_name(f::MeanField, k) = "mean_field[$(f.params[k])]"
Comrade.move_name(f::FieldScale) = "field_scale[$(join(f.fields, ","))]"
Comrade.move_name(f::RhoField) = "rho_field[$(join(unique(f.fields), ","))]"
Comrade.move_name(f::MeanField) = "mean_field[$(join(f.params, ","))]"
Comrade.likelihood_invariant(f::Union{FieldScale, RhoField}) = f.invariant
Comrade.likelihood_invariant(::MeanField) = true

# The value of the parameter with transform `node` and latent coordinates `len` from `start` on.
_leaf_value(node, start, len, x) = Comrade._block_value(node, x[start:(start + len - 1)])

# `values[k]`, chosen with `ifelse` so that `k` may be a traced number.
function _select_member(values::Tuple, k)
    v = first(values)
    for i in 2:length(values)
        v = _pick(k == i, values[i], v)
    end
    return v
end
_pick(c, a::Tuple, b::Tuple) = map((p, q) -> ifelse(c, p, q), a, b)
_pick(c, a, b) = ifelse(c, a, b)

# `x` with `u` added to the latent coordinate `shift[k]`.
function _shifted(shift, k, x, u)
    i = Comrade._rget(shift, k)
    return Comrade._with_coordinate(x, i, Comrade._rget(x, i) + u)
end

_member_mask(masks, k, len) = Comrade._block(masks, (k - 1) * len + 1, len)

function Comrade.propose(f::FieldScale, k, x, u)
    x′ = _shifted(f.shift, k, x, u)
    σ(y) = _select_member(map((t, c) -> _leaf_value(t, c, 1, y), f.scales, f.scale_coords), k)
    logratio = log(σ(x) / σ(x′))
    b = Comrade._rget(f.start, k)
    compensated = Comrade._block(x, b, f.len) .* exp.(_member_mask(f.masks, k, f.len) .* logratio)
    return Comrade._with_block(x′, b, compensated), Comrade._rget(f.ncomp, k) * logratio
end

function Comrade.propose(f::RhoField, k, x, u)
    x′ = _shifted(f.shift, k, x, u)
    ρ(y) = _select_member(map((t, c) -> Tuple(_leaf_value(t, c, f.nterms, y)), f.spectra, f.spectrum_coords), k)
    la(y) = vec(_log_amplitude(f.ps, ρ(y), f.k2, f.dk))
    dla = _member_mask(f.masks, k, f.len) .* (la(x) .- la(x′))
    b = Comrade._rget(f.start, k)
    return Comrade._with_block(x′, b, Comrade._block(x, b, f.len) .* exp.(dla)), sum(dla)
end

_log_mean(f::MeanField, x) = log.(
    baseimage(make_mean(f.meanmodel, f.grid, _leaf_value(f.mean, f.mean_coords, f.mean_len, x)))
)

function Comrade.propose(f::MeanField, k, x, u)
    x′ = _shifted(f.shift, k, x, u)
    σ = _leaf_value(f.scale, f.scale_coord, 1, x)
    la = _log_amplitude(f.ps, Tuple(_leaf_value(f.spectrum, f.spectrum_coords, f.nterms, x)), f.k2, f.dk)
    Δ = _hartley((_log_mean(f, x) .- _log_mean(f, x′)) ./ σ) .* exp.(.-la) ./ sqrt(length(la))
    return Comrade._with_block(x′, f.start, Comrade._block(x, f.start, f.len) .+ vec(Δ)), 0.0
end

"""
    FluxGain <: Comrade.AbstractMoveFamily

The `"flux_gain"` move as a Comrade move family of one member: the latent coordinate of the
total flux `F` moves by `u`, and every gain log-amplitude `g` moves by `-log(F′/F) / 2`, so
each visibility, which depends on these through `F · exp(2g)`, is unchanged. The gains' latent
coordinates are recomputed from the shifted values with their hyperparameters (if any)
unchanged, a shift that does not depend on the gains themselves, so
`log|det ∂x′/∂x| = 0`.
"""
struct FluxGain{T, G} <: Comrade.AbstractMoveFamily
    flux::T
    flux_coord::Int
    gains::G
    start::Int
    len::Int
    power::Float64
end

Comrade.nmembers(::FluxGain) = 1
Comrade.member_name(::FluxGain, k) = "flux_gain"
Comrade.move_name(::FluxGain) = "flux_gain"
Comrade.likelihood_invariant(::FluxGain) = true

function Comrade.propose(f::FluxGain, k, x, u)
    i = f.flux_coord
    x′ = Comrade._with_coordinate(x, i, Comrade._rget(x, i) + u)
    c = log(_leaf_value(f.flux, i, 1, x′) / _leaf_value(f.flux, i, 1, x)) / f.power
    v = _leaf_value(f.gains, f.start, f.len, x)
    shifted = Comrade._with_chain_params(v, _offset_values(Comrade._chain_params(v), c))
    return Comrade._with_block(x′, f.start, Comrade._block_latent_like(f.gains, shifted, x)), 0.0
end

_offset_values(p::Comrade.SiteArray, c) = ConstructionBase.setproperties(p, (; data = parent(p) .- c))
_offset_values(p::AbstractArray, c) = p .- c

"""
    ChainHyper <: Comrade.AbstractMoveFamily

The `"chain_hyper"` moves of one instrument Gauss–Markov chain term as a Comrade move family,
one member per fitted hyperparameter field and site: the latent coordinate of the site's
hyperparameter `h` moves by `u`, and the term's whitened coordinates `z` are recomputed so
that the chain values `g`, and with them the likelihood, stay the same. With
`log|det ∂x′/∂x| = log p(g | h′) − log p(g | h) + (‖z′‖² − ‖z‖²)/2`, the step is accepted as
one of the hyperparameter given the chain values.
"""
struct ChainHyper{N, T, S <: Tuple, V <: AbstractVector, M <: AbstractVector} <: Comrade.AbstractMoveFamily
    term::Symbol
    labels::NTuple{N, Tuple{Symbol, Symbol}}
    node::T
    start::Int
    len::Int
    shift::V
    whitened::M
    specs::S
end

Comrade.nmembers(f::ChainHyper) = length(f.shift)
Comrade.member_name(f::ChainHyper, k) = "chain_hyper[$(f.term).$(f.labels[k][1]),$(f.labels[k][2])]"
Comrade.move_name(f::ChainHyper) = "chain_hyper[$(f.term)]"
Comrade.likelihood_invariant(::ChainHyper) = true

# `f` with the arrays its proposal indexes by the member moved to the device. The transform
# nodes and chain specs stay on the host, as in the device posterior, whose compiled programs
# hold them as constants.
_device_family(f) = Reactant.to_rarray(f)
_device_family(f::FluxGain) = f
_device_family(f::ChainHyper) = ChainHyper(
    f.term, f.labels, f.node, f.start, f.len, Reactant.to_rarray(f.shift),
    Reactant.to_rarray(f.whitened), f.specs
)

_chain_logpdf(specs, g, hp) = sum(spec -> Comrade.chain_term(spec, g, hp), specs)

function Comrade.propose(f::ChainHyper, k, x, u)
    x′ = _shifted(f.shift, k, x, u)
    r = f.start:(f.start + f.len - 1)
    y = x[r]
    v = Comrade._block_value(f.node, y)
    h′ = Comrade._block_value(f.node, x′[r]).hyperparams
    z′ = Comrade._block_latent_like(f.node, (; params = v.params, hyperparams = h′), x)
    g = parent(v.params)
    logdet = _chain_logpdf(f.specs, g, h′) - _chain_logpdf(f.specs, g, v.hyperparams) +
        (sum(f.whitened .* z′ .^ 2) - sum(f.whitened .* y .^ 2)) / 2
    return Comrade._with_block(x′, f.start, z′), logdet
end

# The latent coordinates of the white coefficients of each of `fields`, which must have the
# same number.
function _field_blocks(view, fields, kind)
    blocks = [Comrade.coords(view, _white_field(view, f)) for f in fields]
    allequal(length.(blocks)) || error(
        "move \"$kind\": the fields $fields have different numbers of white coefficients $(length.(blocks))"
    )
    return blocks
end

function _scalar_coordinate(view, path)
    r = Comrade.coords(view, path)
    length(r) == 1 || error("the parameter $path has $(length(r)) latent coordinates, not one")
    return first(r)
end

function _band_masks(post, θ, fields, spec, len)
    masks = [vec(_band_mask(post, θ, f, spec.band_limit, spec.kind)) for f in fields]
    all(m -> length(m) == len, masks) ||
        error("move \"$(spec.kind)\": the band masks do not match the $len white coefficients of a field")
    return masks
end

function _field_scale_family(post, view, θ, spec)
    fields = _field_scale_fields(θ, spec)
    blocks = _field_blocks(view, fields, spec.kind)
    len = length(first(blocks))
    masks = _band_masks(post, θ, fields, spec, len)
    scales = [(:sky, Symbol(:σ, f)) for f in fields]
    coords = Tuple(_scalar_coordinate(view, p) for p in scales)
    ncomp = sum.(masks)
    family = FieldScale(
        Tuple(fields), Tuple(Comrade.node(view, p) for p in scales), coords, collect(coords),
        first.(blocks), len, reduce(vcat, masks), ncomp, isinf(spec.band_limit)
    )
    return [(family, [something(spec.initial_scale, 2.4 / sqrt(2n)) for n in ncomp])]
end

function _rho_field_family(post, view, θ, spec)
    base = _srf_base(post, spec.kind)
    k2, dk = _plan_wavenumbers(base.plan)
    fields = _rho_field_fields(θ, spec)
    paths = [(:sky, Symbol(:ρ, f)) for f in fields]
    nterms = only(unique(length(θ.sky[p[2]]) for p in paths))
    ranges = [Comrade.coords(view, p) for p in paths]
    all(r -> length(r) == nterms, ranges) ||
        error("the spectral parameters of the fields $fields do not have one latent coordinate each")
    blocks = _field_blocks(view, fields, spec.kind)
    len = length(first(blocks))
    masks = _band_masks(post, θ, fields, spec, len)
    member(v) = [x for x in v for _ in 1:nterms]
    terms = Tuple(n for _ in fields for n in 1:nterms)
    family = RhoField(
        Tuple(member(fields)), terms, Tuple(member([Comrade.node(view, p) for p in paths])),
        Tuple(member(first.(ranges))), nterms, [first(r) + n - 1 for r in ranges for n in 1:nterms],
        member(first.(blocks)), len, reduce(vcat, member(masks)), collect(k2), base.ps, dk,
        isinf(spec.band_limit)
    )
    return [(family, fill(something(spec.initial_scale, 0.05), length(terms)))]
end

function _mean_field_family(post, view, θ, spec)
    isinf(spec.band_limit) ||
        error("move \"mean_field\" compensates the whole field `a`; remove band_limit")
    params = _mean_field_params(post, θ, spec)
    base = _srf_base(post, spec.kind)
    k2, dk = _plan_wavenumbers(base.plan)
    md = _sky_metadata(post)
    block = Comrade.coords(view, _white_field(view, :a))
    mean = Comrade.coords(view, (:sky, :mean))
    spectrum = Comrade.coords(view, (:sky, :ρa))
    family = MeanField(
        Tuple(params), [_scalar_coordinate(view, (:sky, :mean, p)) for p in params],
        Comrade.node(view, (:sky, :mean)), first(mean), length(mean),
        Comrade.node(view, (:sky, :σa)), _scalar_coordinate(view, (:sky, :σa)),
        Comrade.node(view, (:sky, :ρa)), first(spectrum), length(spectrum), first(block),
        length(block), md.meanmodel, md.grid, collect(k2), base.ps, dk
    )
    return [(family, fill(something(spec.initial_scale, 0.01), length(params)))]
end

function _flux_gain_family(post, view, θ, spec)
    gains = _flux_gain_path(θ, spec)
    flux = (:sky, :flux, :ftot)
    r = Comrade.coords(view, gains)
    family = FluxGain(
        Comrade.node(view, flux), _scalar_coordinate(view, flux), Comrade.node(view, gains),
        first(r), length(r), 2.0
    )
    return [(family, [something(spec.initial_scale, 0.05)])]
end

function _chain_hyper_families(post, view, θ, spec)
    return map(_chain_hyper_terms(θ, spec)) do t
        path = (:instrument, t)
        moves = Comrade.chain_hyper_moves(view, path)
        r = Comrade.coords(view, path)
        labels = Tuple((Symbol(chop(last(split(m.name, '.')))), site) for m in moves for site in m.sites)
        shift = [h for m in moves for h in m.hcoords]
        whitened = zeros(length(r))
        for m in moves, inn in m.innovations
            whitened[inn .- (first(r) - 1)] .= 1
        end
        specs = Tuple(unique(sp for m in moves for spsite in m.specs for sp in spsite))
        family = ChainHyper(t, labels, Comrade.node(view, path), first(r), length(r), shift, whitened, specs)
        (family, fill(something(spec.initial_scale, 0.1), length(shift)))
    end
end

const _FAMILY_BUILDERS = Dict(
    "flux_gain" => _flux_gain_family,
    "chain_hyper" => _chain_hyper_families,
    "field_scale" => _field_scale_family,
    "rho_field" => _rho_field_family,
    "mean_field" => _mean_field_family,
)

"""
    FAMILY_KINDS

The move kinds that [`build_move_families`](@ref) builds as Comrade move families, which run
inside the compiled blocks of the KineticSamplers chains.
"""
const FAMILY_KINDS = Tuple(keys(_FAMILY_BUILDERS))

"""
    build_move_families(post::VLBIPosterior, specs, θ0; space = nothing) -> Tuple

The moves of the [`MoveSpec`](@ref)s `specs`, each of a kind in `FAMILY_KINDS`, for `post` in
the latent space `space` (`nothing` for flat, or `ProbabilityTransports.StdNormal()`), as
Comrade move families: a [`FieldScale`](@ref), [`RhoField`](@ref), [`MeanField`](@ref) or
[`FluxGain`](@ref) per spec, and a [`ChainHyper`](@ref) per chain term of a `"chain_hyper"`
spec, each as the `Comrade.move_params` that `Comrade.mh_steps` runs it with. Each member's
step scale starts at the spec's `initial_scale`, or the kind's default (`2.4 / √(2 n_c)` for a
field scale with `n_c` compensated coefficients, 0.05 for a spectral parameter and for the
flux, 0.01 for a mean-model parameter, 0.1 for a chain hyperparameter); a call takes
`spec.rounds` steps per member and the scales adapt toward `spec.target_accept`.
`"phase_sheet"`, whose steps are discrete, is not a family.

Errors if a move does not apply to the model, if a member fails `Comrade.check_family` at
`θ0` (a constrained parameter point of `post`), or if a family that should leave the
likelihood unchanged changes it there.
"""
function build_move_families(post::VLBIPosterior, specs, θ0; space = nothing)
    θ0 = Comrade.Adapt.adapt(Array, θ0)
    view = Comrade.CoordinateView(post, space)
    x0 = Comrade.inverse(view.tbase, θ0)
    built = mapreduce(vcat, specs; init = NamedTuple[]) do spec
        haskey(_FAMILY_BUILDERS, spec.kind) || error(
            "move \"$(spec.kind)\" is not a move family; the families are $(collect(FAMILY_KINDS))"
        )
        map(_FAMILY_BUILDERS[spec.kind](post, view, θ0, spec)) do (family, τ)
            Comrade.check_family(family, x0)
            Comrade.move_params(
                family; τ, n = spec.rounds * Comrade.nmembers(family), spec.target_accept
            )
        end
    end
    isempty(built) && return ()
    # Checks at θ0 that each family that should leave the likelihood unchanged does.
    Comrade.MoveSet(
        post, [mp.family for mp in built]; space, θ0, initial_scale = [first(mp.τ) for mp in built]
    )
    return Tuple(built)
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
