"""
    GaussianSuperposition(states, coefficients; n_reference=50)

A trial state whose amplitude is a fixed linear combination of the amplitudes of several Gaussian states,
```
    Φ(S) = Σₖ coefficients[k] * signs[k] * Gₖ(S).
```
It is meant for the symmetry-broken states of `get_optimal_gaussian_state` (`return_all_symmetry_broken_states=true`).
If the mean field breaks a symmetry of the Hamiltonian, each of these states is only one part of the symmetric ground
state, and their superposition is a much better trial state. To find the coefficients, use
`GaussianSuperposition(states, H, Lx, Ly)`.

The variational parameters are the mean-field parameters `η` of all states, one after the other. The coefficients
are fixed. They are not optimized.

# Sign of a state
The overall sign of the amplitudes of a Gaussian state, as `get_amplitude` returns them, is arbitrary, and it can flip
under a tiny change of `η`. For one state this does not matter, in a sum it does. So every state keeps a few reference
configurations and its amplitudes on them. After `write!`, `signs[k]` is chosen such that the new amplitudes on the
reference configurations point in the same direction as the stored ones (positive dot product). This keeps every
state continuous when its parameters change a little, also when one of these amplitudes crosses zero.
At construction all signs are 1, so `coefficients` refer to the amplitudes that `get_amplitude` returns then.

# Real amplitudes only
The states must have real mean-field parameters, so that their amplitudes are real. Only then is a sign (±1) enough to
fix a state, and only then is the log-derivative of `get_Ok` right: it weights the real log-derivative of each state
with the real number `cₖ sₖ Gₖ / Φ`. Complex amplitudes would need a phase for both.

# Arguments
- `states::Vector{GaussianState}`: the Gaussian states, with real mean-field parameters, one mode per site
  (`n_flavours = 1`), the same number of sites and the same parity sector. `write!` changes them.
- `coefficients::AbstractVector{<:Real}`: the fixed coefficient of each state.

# Keyword arguments
- `n_reference=50`: the number of reference configurations per state, drawn from the state at construction. With more
  configurations the sign fix is safer, because their dot product is less likely to be zero after a large change of
  `η`; `write!` then costs `n_reference` amplitudes more per state.

# Fields
- `states::Vector{GaussianState}`: the Gaussian states.
- `coefficients::Vector{Float64}`: the fixed coefficient of each state.
- `signs::Vector{Int}`: the sign (±1) of each state in the sum, updated by `write!`.
- `reference_configurations::Vector{Vector{Vector{Int}}}`: the reference configurations of each state.
- `reference_amplitudes::Vector{Vector{Float64}}`: the amplitudes `signs[k] * Gₖ` of each state on them.
"""
mutable struct GaussianSuperposition <: AbstractTrialState
    states::Vector{GaussianState}
    coefficients::Vector{Float64}
    signs::Vector{Int}
    reference_configurations::Vector{Vector{Vector{Int}}}
    reference_amplitudes::Vector{Vector{Float64}}

    function GaussianSuperposition(
        states::Vector{GaussianState},
        coefficients::AbstractVector{<:Real};
        n_reference::Int=50,
    )
        isempty(states) && throw(ArgumentError("at least one Gaussian state is needed"))
        length(coefficients) == length(states) || throw(DimensionMismatch(
            "$(length(states)) states but $(length(coefficients)) coefficients",
        ))
        n_reference >= 1 || throw(ArgumentError("n_reference must be at least 1, got $n_reference"))
        for GS in states
            eltype(GS.η) <: Real || throw(ArgumentError(
                "GaussianSuperposition needs real mean-field parameters, got $(eltype(GS.η)). The sign fix and the log-derivative are only right for real amplitudes.",
            ))
            GS.n_flavours == 1 || throw(ArgumentError(
                "GaussianSuperposition needs one mode per site, got n_flavours=$(GS.n_flavours)",
            ))
            (GS.N, GS.parity_sector) == (states[1].N, states[1].parity_sector) || throw(ArgumentError(
                "all states must have the same number of sites and the same parity sector, got N=$(GS.N), parity_sector=$(GS.parity_sector) and N=$(states[1].N), parity_sector=$(states[1].parity_sector)",
            ))
        end
        reference_configurations = [[sample_occupations(GS) for _ in 1:n_reference] for GS in states]
        reference_amplitudes = [
            [real(get_amplitude(GS, occ_string)) for occ_string in configurations]
            for (GS, configurations) in zip(states, reference_configurations)
        ]
        return new(states, collect(Float64, coefficients), ones(Int, length(states)),
                   reference_configurations, reference_amplitudes)
    end
end

"""
    GaussianSuperposition(states, H, Lx, Ly; nsamples=50_000, min_overlap=0.01, n_reference=50)

The superposition of `states` with the coefficients of lowest energy for the Hamiltonian `H`.

The coefficients `c` are the lowest solution of `H c = E S c`, where `S` and `H` are the overlaps `⟨Gₐ|G_b⟩` and the
matrix elements `⟨Gₐ|H|G_b⟩` of the states:
- The diagonal is exact: overlap 1 and the mean-field energy of each state (Wick's theorem). So states related by a
  symmetry have exactly the same energy.
- The size of an overlap is exact as well, from the covariance matrices. If it is below `min_overlap`, the two states
  are uncoupled: both entries are set to zero and nothing is sampled.
- For two coupled states, `nsamples` configurations are drawn from each of them. They give the sign of the overlap and
  the matrix element. If the sign cannot be told from zero (less than 3 standard errors), the states are uncoupled.
The coupled states form groups, and `H c = E S c` is solved on each group. Its lowest eigenvector is scaled such that
its largest entry is +1. A state coupled to no other state gets the coefficient 1.

For two states related by a symmetry this gives `(1, 1)` or `(1, -1)` (or `(-1, 1)`, which is the same state). For two
uncoupled states it gives `(1, 1)`:
their relative sign changes the energy by less than can be measured.

# Arguments
- `states::Vector{GaussianState}`: the Gaussian states, as for `GaussianSuperposition(states, coefficients)`. With one
  state its coefficient is 1 and nothing is computed.
- `H::ITensors.OpSum`: the Hamiltonian, with the sites `(i, j)`.
- `Lx`, `Ly`: the lattice size.

# Keyword arguments
- `nsamples=50_000`: the number of configurations drawn from each state of a coupled pair.
- `min_overlap=0.01`: the smallest overlap `|⟨Gₐ|G_b⟩|` for which two states are coupled. The energy difference between
  the combinations `Gₐ + G_b` and `Gₐ - G_b` is roughly proportional to their overlap. So `min_overlap` should be about
  the statistical error of the energy in the later optimization, `sqrt(var(E) / sample_nr)`: below it the choice of
  the combination cannot be seen in the energy.
- `n_reference=50`: as for `GaussianSuperposition(states, coefficients)`.

# Returns
- `GaussianSuperposition`: the superposition with these coefficients. The signs of the states are fixed before the
  overlaps are estimated, so the coefficients refer to the amplitudes of the returned superposition.
"""
function GaussianSuperposition(
    states::Vector{GaussianState},
    H::ITensors.OpSum,
    Lx::Int,
    Ly::Int;
    nsamples::Int=50_000,
    min_overlap::Real=0.01,
    n_reference::Int=50,
)
    # the signs are fixed first, so that all estimates below use the amplitudes of the returned superposition
    superposition = GaussianSuperposition(states, ones(length(states)); n_reference)
    n_states = length(states)
    n_states == 1 && return superposition
    states[1].N == Lx * Ly || throw(DimensionMismatch(
        "the states have $(states[1].N) sites, the lattice $Lx × $Ly",
    ))

    # the diagonal: overlap 1 and the exact mean-field energy of every state
    cost_function = build_cost_function(decouple_Hamiltonian_into_mf_channels(H, Lx, Ly)...)
    overlap = Matrix{Float64}(I, n_states, n_states)
    energy = diagm([cost_function(real(GS.Γ)) for GS in states])

    # Configurations S drawn from |G_from|², with the ratios G_to(S) / G_from(S) and (H G_to)(S) / G_from(S). Their means
    # are ⟨G_from|G_to⟩ and ⟨G_from|H|G_to⟩. (H G_to)(S) = Σ_S' ⟨S|H|S'⟩ G_to(S') is summed over the configurations S'
    # of the local energy of the drivers, without logarithms, so it is also right where G_to vanishes.
    ham_op = TensorOperatorSum(H, siteinds("Fermion", Lx, Ly))
    function sampled_ratios(from::Int, to::Int)
        ratios = zeros(nsamples)
        local_energies = zeros(nsamples)
        for n in 1:nsamples
            S = reshape(sample_occupations(states[from]), Lx, Ly)
            amplitudes_to = trial_amplitude_cache(states[to], S)
            H_amplitude = zero(ComplexF64)
            for (flip_term, coefficient) in QuantumNaturalGradient.get_precomp_sOψ_elems(ham_op, S; get_flip_sites=true)
                S_flipped = flip_term == () ? S : QuantumNaturalGradient.apply_flip_site(S, flip_term)
                H_amplitude += coefficient * get_amplitude(amplitudes_to, collect(vec(S_flipped)))
            end
            G_from = superposition.signs[from] * real(get_amplitude(states[from], collect(vec(S))))
            G_to = superposition.signs[to] * real(get_amplitude(amplitudes_to, collect(vec(S))))
            ratios[n] = G_to / G_from
            local_energies[n] = superposition.signs[to] * real(H_amplitude) / G_from
        end
        return ratios, local_energies
    end

    for a in 1:n_states, b in a+1:n_states
        # |⟨Gₐ|G_b⟩| = det((I - 4 Γₐ Γ_b) / 2)^(1/4), as a log-determinant so that it does not underflow on large lattices
        Γ_a, Γ_b = real(states[a].Γ), real(states[b].Γ)
        overlap_size = exp(logabsdet((I - 4 * Γ_a * Γ_b) / 2)[1] / 4)
        overlap_size < min_overlap && continue

        # Both directions estimate the same numbers, because the amplitudes are real and the matrices symmetric.
        ratios_ab, local_energies_ab = sampled_ratios(a, b)
        ratios_ba, local_energies_ba = sampled_ratios(b, a)
        ratios = [ratios_ab; ratios_ba]
        local_energies = [local_energies_ab; local_energies_ba]

        # the sign of the overlap is not determined if its sampled mean is less than 3 standard errors from zero
        abs(mean(ratios)) >= 3 * std(ratios) / sqrt(length(ratios)) || continue
        overlap[a, b] = overlap[b, a] = sign(mean(ratios)) * overlap_size
        # ⟨Gₐ|H|G_b⟩ = (⟨Gₐ|H|G_b⟩ / ⟨Gₐ|G_b⟩) ⟨Gₐ|G_b⟩. The errors of the two means are correlated, so their ratio is
        # more accurate than each of them.
        energy[a, b] = energy[b, a] = mean(local_energies) / mean(ratios) * overlap[a, b]
    end

    # the groups of coupled states: every state starts in its own group, and a coupled pair joins two groups
    group = collect(1:n_states)
    for a in 1:n_states, b in a+1:n_states
        iszero(overlap[a, b]) || replace!(group, group[b] => group[a])
    end
    coefficients = ones(n_states)
    for label in unique(group)
        members = findall(==(label), group)
        length(members) == 1 && continue
        eigenvalues, eigenvectors = eigen(Symmetric(energy[members, members]), Symmetric(overlap[members, members]))
        c = eigenvectors[:, argmin(eigenvalues)]
        coefficients[members] = c ./ c[argmax(abs.(c))]
    end
    superposition.coefficients = coefficients
    return superposition
end

# A configuration drawn from |G(S)|², with the occupations in the order of the modes (as `collect(vec(S))`).
function sample_occupations(GS::GaussianState)
    cache = GaussianSchurSamplingCache(GS)
    occ_string = zeros(Int, GS.N)
    for mode in 1:GS.N
        occ_string[mode] = sample_p(gaussian_conditional_probabilities(cache); normalize=true) - 1
        condition_gaussian!(cache, occ_string[mode])
    end
    return occ_string
end

Base.eltype(::GaussianSuperposition) = ComplexF64
Parameters(state::GaussianSuperposition) = reduce(vcat, [GS.η for GS in state.states])

# the factor cₖ sₖ of every state in the sum
amplitude_weights(state::GaussianSuperposition) = state.coefficients .* state.signs

"""
    write!(state::GaussianSuperposition, θ::AbstractVector{<:Number})

Writes the parameters `θ` (those of all states, one after the other, as `Parameters`) to the states and updates their
signs (see `GaussianSuperposition`).
"""
function write!(state::GaussianSuperposition, θ::AbstractVector{<:Number})
    length(θ) == sum(length(GS.η) for GS in state.states) || throw(DimensionMismatch(
        "got $(length(θ)) parameters, the states have $(sum(length(GS.η) for GS in state.states))",
    ))
    offset = 0
    for (k, GS) in enumerate(state.states)
        n = length(GS.η)
        write!(GS, θ[offset+1:offset+n]) # a copy: the Gaussian state keeps the vector it is given
        offset += n

        # the new sign: the one for which the amplitudes on the reference configurations point in the same direction
        amplitudes = [real(get_amplitude(GS, occ_string)) for occ_string in state.reference_configurations[k]]
        alignment = dot(state.reference_amplitudes[k], amplitudes)
        isfinite(alignment) && !iszero(alignment) || throw(ArgumentError(
            "The sign of state $k cannot be fixed: the dot product of its old and new amplitudes on the reference configurations is $alignment. The change of the parameters is too large, or n_reference is too small.",
        ))
        state.signs[k] = alignment > 0 ? 1 : -1
        state.reference_amplitudes[k] = state.signs[k] .* amplitudes
    end
    return nothing
end

get_amplitude(state::GaussianSuperposition, occ_string::Vector{Int}) =
    sum(w * get_amplitude(GS, occ_string) for (w, GS) in zip(amplitude_weights(state), state.states))

# The weight that the joint sampler uses for a part of the lattice (the get_prob branch of `sample_ρr`): Σₖ cₖ² Pₖ.
# It is not the square of the summed amplitude, which has no cheap formula for a part of the lattice, and it need not
# be: the sampler only needs a positive weight, and the importance weights correct the rest.
get_prob(state::GaussianSuperposition, occ_dict::Dict{Int,Int}) =
    sum(c^2 * get_prob(GS, occ_dict) for (c, GS) in zip(state.coefficients, state.states))

"""
    GaussianSuperpositionAmplitudeCache

Amplitudes of a `GaussianSuperposition` for the configurations close to one sample (the flipped configurations of a
local energy): one `trial_amplitude_cache` per state, and the factor `cₖ sₖ` of every state.
"""
struct GaussianSuperpositionAmplitudeCache
    caches::Vector{Any}
    weights::Vector{Float64}
end

trial_amplitude_cache(state::GaussianSuperposition, sample) = GaussianSuperpositionAmplitudeCache(
    Any[trial_amplitude_cache(GS, sample) for GS in state.states],
    amplitude_weights(state),
)

get_amplitude(cache::GaussianSuperpositionAmplitudeCache, occ_string::Vector{Int}) =
    sum(w * get_amplitude(c, occ_string) for (w, c) in zip(cache.weights, cache.caches))

"""
    get_Ok(state::GaussianSuperposition, S::Matrix{Int64}, Ok)

The log-derivative of the amplitude of the sum. For the parameters `ηₖ` of the state `k`
```
    ∂ ln Φ / ∂ηₖ = (cₖ sₖ Gₖ / Φ) ∂ ln Gₖ / ∂ηₖ,
```
with `∂ ln Gₖ / ∂ηₖ` from `get_Ok` of the Gaussian state (including its factor). The blocks of all states are written
to the end of `Ok`, in the order of `Parameters`.
"""
function get_Ok(state::GaussianSuperposition, S::Matrix{Int64}, Ok)
    occ_string = collect(vec(S))
    weighted_amplitudes = [w * get_amplitude(GS, occ_string) for (w, GS) in zip(amplitude_weights(state), state.states)]
    total = sum(weighted_amplitudes)
    offset = size(Ok, 1) - sum(length(GS.η) for GS in state.states)
    for (k, GS) in enumerate(state.states)
        n = length(GS.η)
        block = @view Ok[offset+1:offset+n]
        # A state without weight on S contributes nothing, and its own log-derivative is singular there. A share below
        # sqrt(eps) of |Φ(S)| counts as no weight: such an amplitude can be a rounded zero, and the log-derivative of
        # the state is then dominated by rounding errors.
        if abs(weighted_amplitudes[k]) <= sqrt(eps()) * abs(total)
            block .= 0
        else
            # get_Ok of a Gaussian state writes to the end of the vector it is given
            block .= real(weighted_amplitudes[k] / total) .* get_Ok(GS, S, zeros(n))
        end
        offset += n
    end
    return Ok
end
