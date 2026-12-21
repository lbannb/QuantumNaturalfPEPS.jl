"""
    SlaterParent

The parent state of a [`GutzwillerProjectedState`](@ref) without pairing: the Slater determinant of `N` partons in the
filled orbitals of a hopping matrix. A parent from bare orbitals has only the occupied orbitals; its other fields are
empty.

# Fields
- `occupied_orbitals::Matrix{ComplexF64}`: The filled orbitals as columns (`2N × N`).
- `unoccupied_orbitals::Matrix{ComplexF64}`: The empty orbitals as columns.
- `occupied_energies::Vector{Float64}`, `unoccupied_energies::Vector{Float64}`: The energies of these orbitals.

"""
struct SlaterParent
    occupied_orbitals::Matrix{ComplexF64}
    unoccupied_orbitals::Matrix{ComplexF64}
    occupied_energies::Vector{Float64}
    unoccupied_energies::Vector{Float64}
end

"""
    PairedParent

The parent state of a [`GutzwillerProjectedState`](@ref) with pairing: the ground state of a BdG Hamiltonian
`H = 1/2 Ψ† H_BdG Ψ` with `Ψ = (f_1, ..., f_2N, f†_1, ..., f†_2N)`. An eigenvector `(u, v)` of `H_BdG` with the energy
`E > 0` gives the operator `Σ_m (u[m] f†_m + v[m] f_m)`, which creates a quasiparticle with this energy. The parent has
no quasiparticle and no fixed number of partons.

# Fields
- `quasiparticles::Matrix{ComplexF64}`: The eigenvectors `(u, v)` with `E > 0` as columns (`4N × 2N`).
- `energies::Vector{Float64}`: Their energies.
- `amplitude_cache::GaussianAmplitudeCache`: The matrices for the amplitudes of the parent, as for a `GaussianState`.

"""
struct PairedParent
    quasiparticles::Matrix{ComplexF64}
    energies::Vector{Float64}
    amplitude_cache::GaussianAmplitudeCache
end

"""
    GutzwillerProjectedState

A struct representing a Gutzwiller-projected parton state of spins 1/2.

Every spin is written with two fermions (partons) on its site, in the interleaved basis `(1↑, 1↓, 2↑, 2↓, ...)`: the
mode `2l-1` is the up and the mode `2l` the down parton of the site `l`. The parent state is a Gaussian state of the
partons. The projection keeps the configurations with exactly one parton on every site: an up parton is the spin `0`,
a down parton the spin `1`. The state is not normalized.

The parent is the ground state of a parton Hamiltonian `H_BdG_func(η, 2N)`, or it is given by occupied orbitals alone.
If the Hamiltonian has no pairing, the parent is a Slater determinant and the amplitudes are determinants
([`SlaterParent`](@ref)). With pairing they are Pfaffians ([`PairedParent`](@ref)). A state from bare orbitals has no
parameters: `H_BdG_func` is `nothing` and `η` is empty. Use `FrozenTrialState` to keep the parameters of a state fixed
in an optimization.

# Fields
- `H_BdG_func::Union{Nothing,Function}`: The function to construct the Hamiltonian of the partons as BdG matrix in the Dirac basis (qp-ordered), as for a `GaussianState`.
- `η::AbstractVector{<:Number}`: The vector of variational parameters used to construct the Hamiltonian of the partons.
- `N::Int`: The number of sites. The partons have `2N` modes.
- `Nup::Union{Nothing,Int}`: The number of up spins. The amplitude of every other configuration is zero. `nothing` for no restriction.
- `gap_tolerance::Float64`: The smallest gap of the partons, in units of the width of their spectrum. A pairing below this size, in units of the largest entry of the Hamiltonian, counts as no pairing.
- `hamiltonian_derivatives::Vector{Vector{Tuple{Int,Int,ComplexF64}}}`: For every parameter `ηᵢ` the nonzero entries `(row, column, value)` of `∂H_BdG/∂ηᵢ`, for the gradient.
- `parent::Union{SlaterParent,PairedParent}`: The parent state.
- `covariance_matrix::Matrix{Float64}`: The covariance matrix of the tilted parent in the Majorana basis (see [`static_tilt`](@ref)), from which the samples are drawn.
- `pairs::Vector{Tuple{Int,Int}}`: The pairs of sites used by the direct sampling (see [`ProjectedGaussianSchurCache`](@ref)).

"""
mutable struct GutzwillerProjectedState <: AbstractTrialState
    H_BdG_func::Union{Nothing,Function} # Hamiltonian of the partons as BdG matrix (qp-ordered), nothing for bare orbitals
    η::AbstractVector{<:Number} # its parameters
    N::Int # number of sites
    Nup::Union{Nothing,Int} # fixed number of up spins, or nothing
    gap_tolerance::Float64 # smallest relative gap of the partons, and largest relative pairing that counts as none
    hamiltonian_derivatives::Vector{Vector{Tuple{Int,Int,ComplexF64}}} # nonzero entries of ∂H_BdG/∂ηᵢ
    parent::Union{SlaterParent,PairedParent} # the parent state, not tilted
    covariance_matrix::Matrix{Float64} # of the tilted parent in the Majorana basis, for the direct sampling
    pairs::Vector{Tuple{Int,Int}} # pairs of sites for the direct sampling
end

"""
    GutzwillerProjectedState(gaussian_state::GaussianState; Nup=nothing, gap_tolerance=1e-8)

Gutzwiller projection of a Gaussian state of `2N` parton modes in the interleaved basis `(1↑, 1↓, 2↑, 2↓, ...)`.
The state takes over the Hamiltonian of the Gaussian state and a copy of its parameters, which stay variational.

The Gaussian state must be the ground state of its Hamiltonian, with or without pairing. Without pairing the lowest
`N` levels of the partons are filled, and they must be separated from the others by more than `gap_tolerance` (in
units of the width of the spectrum). With pairing the smallest energy of a quasiparticle must exceed `gap_tolerance`
in the same units, and the ground state must have the parity of `N` partons.
"""
function GutzwillerProjectedState(
    gaussian_state::GaussianState;
    Nup::Union{Nothing,Integer}=nothing,
    gap_tolerance::Real=1e-8,
)
    gap_tolerance >= 0 || throw(ArgumentError("gap_tolerance must not be negative, got $gap_tolerance"))
    iseven(gaussian_state.N) || throw(DimensionMismatch(
        "the Gaussian state needs an up and a down mode per site, got $(gaussian_state.N) modes",
    ))
    all(iszero, gaussian_state.occ_ref) || throw(ArgumentError(
        "the Gaussian state must be the ground state of its Hamiltonian (occ_ref == 0)",
    ))
    N = gaussian_state.N ÷ 2
    isnothing(Nup) || 0 <= Nup <= N || throw(ArgumentError("Nup must lie between 0 and N=$N, got $Nup"))

    η = copy(Parameters(gaussian_state))
    parent = _parent(gaussian_state.H_BdG_func, η, N, gap_tolerance)
    return GutzwillerProjectedState(
        gaussian_state.H_BdG_func,
        η,
        N,
        Nup,
        gap_tolerance,
        _hamiltonian_derivatives(gaussian_state.H_BdG_func, η, N),
        parent,
        _direct_sampling_data(_annihilators(parent))...,
    )
end

"""
    GutzwillerProjectedState(occupied_orbitals::AbstractMatrix{<:Number}; Nup=nothing)

Gutzwiller projection of the Slater determinant of the columns of `occupied_orbitals`, a `2N × N` matrix in the
interleaved basis `(1↑, 1↓, 2↑, 2↓, ...)`. The orbitals are kept as they are, so the state has no parameters.
"""
function GutzwillerProjectedState(occupied_orbitals::AbstractMatrix{<:Number}; Nup::Union{Nothing,Integer}=nothing)
    N = size(occupied_orbitals, 2)
    N > 0 && size(occupied_orbitals, 1) == 2N || throw(DimensionMismatch(
        "one parton per site needs a 2N × N matrix of occupied orbitals, got size $(size(occupied_orbitals))",
    ))
    isnothing(Nup) || 0 <= Nup <= N || throw(ArgumentError("Nup must lie between 0 and N=$N, got $Nup"))
    singular_values = svdvals(occupied_orbitals)
    minimum(singular_values) > 2N * eps(Float64) * maximum(singular_values) || throw(ArgumentError(
        "occupied_orbitals must have full column rank",
    ))

    parent = SlaterParent(Matrix{ComplexF64}(occupied_orbitals), zeros(ComplexF64, 2N, 0), Float64[], Float64[])
    return GutzwillerProjectedState(
        nothing,
        Float64[],
        N,
        Nup,
        0.0,
        Vector{Tuple{Int,Int,ComplexF64}}[],
        parent,
        _direct_sampling_data(_annihilators(parent))...,
    )
end

"""
    gutzwiller_project(gaussian_state::GaussianState; Nup=nothing, gap_tolerance=1e-8)
    gutzwiller_project(occupied_orbitals::AbstractMatrix{<:Number}; Nup=nothing)

Returns the [`GutzwillerProjectedState`](@ref) of a Gaussian state or of occupied orbitals.
"""
gutzwiller_project(parent; kwargs...) = GutzwillerProjectedState(parent; kwargs...)

###########################################################################################################

Parameters(state::GutzwillerProjectedState) = state.η

# a determinant or a Pfaffian of complex matrices is complex in general
Base.eltype(::GutzwillerProjectedState) = ComplexF64

"""
    write!(state::GutzwillerProjectedState, η::AbstractVector{<:Number})

Updates the variational parameters `η` of the state and recomputes its parent and the data of the direct sampling
accordingly. The parent is a Slater determinant if the Hamiltonian has no pairing at the new parameters, and a state
with pairing otherwise. A state from bare orbitals has no parameters and stays as it is.
"""
function write!(state::GutzwillerProjectedState, η::AbstractVector{<:Number})
    length(η) == length(state.η) || throw(DimensionMismatch(
        "the state has $(length(state.η)) parameters, got $(length(η))",
    ))
    isempty(η) && return state
    if eltype(state.η) <: Real # real parameters stay real, also if the optimizer hands in complex numbers
        tolerance = 1e-12 * max(1.0, norm(η))
        maximum(abs, imag.(η)) <= tolerance || throw(ArgumentError("real parameters received an imaginary part"))
        state.η = Float64.(real.(η))
    else
        state.η = copy(η)
    end
    state.parent = _parent(state.H_BdG_func, state.η, state.N, state.gap_tolerance)
    state.covariance_matrix, state.pairs = _direct_sampling_data(_annihilators(state.parent))
    return state
end

# The parent state of the parton Hamiltonian: a Slater determinant if its pairing block is zero, a state with pairing
# otherwise.
function _parent(H_BdG_func::Function, η::AbstractVector{<:Number}, N::Int, gap_tolerance::Real)
    n_modes = 2N
    H_BdG = Matrix(H_BdG_func(η, n_modes))
    size(H_BdG) == (2n_modes, 2n_modes) || throw(DimensionMismatch(
        "the BdG Hamiltonian of $n_modes parton modes must have size $(2n_modes) × $(2n_modes), got $(size(H_BdG))",
    ))
    pairing = @view H_BdG[1:n_modes, n_modes+1:end]
    has_pairing = maximum(abs, pairing) > gap_tolerance * max(maximum(abs, H_BdG), 1.0)
    return has_pairing ? _paired_parent(H_BdG, N, gap_tolerance) : _slater_parent(H_BdG[1:n_modes, 1:n_modes], N, gap_tolerance)
end

# The Slater determinant of the hopping matrix of the partons: its lowest N levels are filled.
function _slater_parent(hopping_matrix::AbstractMatrix{<:Number}, N::Int, gap_tolerance::Real)
    spectrum = eigen(Hermitian(hopping_matrix))
    energies = spectrum.values
    spectral_width = last(energies) - first(energies)
    spectral_width > 0 || throw(ArgumentError("all levels of the parton Hamiltonian have the same energy"))
    relative_fermi_gap = (energies[N+1] - energies[N]) / spectral_width
    relative_fermi_gap > gap_tolerance || throw(ArgumentError(
        "the relative gap $relative_fermi_gap between the filled and the empty levels of the partons does not " *
        "exceed gap_tolerance=$gap_tolerance",
    ))
    return SlaterParent(
        Matrix{ComplexF64}(spectrum.vectors[:, 1:N]),
        Matrix{ComplexF64}(spectrum.vectors[:, N+1:end]),
        Float64.(energies[1:N]),
        Float64.(energies[N+1:end]),
    )
end

# The ground state of the BdG Hamiltonian of the partons: no quasiparticle is there.
function _paired_parent(H_BdG::AbstractMatrix{<:Number}, N::Int, gap_tolerance::Real)
    n_modes = 2N
    spectrum = eigen(Hermitian(H_BdG))
    energies = spectrum.values[n_modes+1:end] # the levels come in pairs ±E
    quasiparticles = Matrix{ComplexF64}(spectrum.vectors[:, n_modes+1:end])
    relative_gap = first(energies) / last(energies)
    relative_gap > gap_tolerance || throw(ArgumentError(
        "the relative energy $relative_gap of the lowest quasiparticle of the partons does not exceed " *
        "gap_tolerance=$gap_tolerance",
    ))
    # Only configurations with N partons survive the projection, so the parent needs their parity.
    parity = getParity(_covariance_matrix(conj(quasiparticles)))
    parity == mod(N, 2) || throw(ArgumentError(
        "the ground state of the parton Hamiltonian has the parity $parity, but $N partons have the parity $(mod(N, 2)): " *
        "its Gutzwiller projection is zero",
    ))
    amplitude_cache = build_amplitude_cache(Hermitian(H_BdG), parity, zeros(Int, n_modes))
    return PairedParent(quasiparticles, Float64.(energies), amplitude_cache)
end

# For every parameter ηᵢ the nonzero entries (row, column, value) of the derivative ∂H_BdG/∂ηᵢ of the parton
# Hamiltonian. The Hamiltonian is affine in η (see `build_H_BdG_derivatives`), so the derivatives do not depend on η:
# they are built once for a state, one parameter at a time, and only their few nonzero entries are kept.
function _hamiltonian_derivatives(H_BdG_func::Function, η::AbstractVector{<:Number}, N::Int)
    n_modes = 2N
    return map(eachindex(η)) do i
        # the Hamiltonian as function of the parameter ηᵢ alone, with all other parameters at zero
        function H_BdG_of_ηᵢ(ηᵢ, _)
            parameters = zeros(eltype(η), length(η))
            parameters[i] = only(ηᵢ)
            return H_BdG_func(parameters, n_modes)
        end
        dH = only(build_H_BdG_derivatives(H_BdG_of_ηᵢ, zeros(eltype(η), 1), n_modes))
        return [(index[1], index[2], ComplexF64(dH[index])) for index in findall(!iszero, dH)]
    end
end

#=
    The operators that give zero on the parent, as columns of a 4N × 2N matrix with orthonormal columns: the column
    (a, b) stands for the operator Σ_m (a[m] f_m + b[m] f†_m). They fix the parent, and the direct sampling starts
    from them.
=#

# A Slater determinant has no parton in an empty orbital χ and no room for another one in a filled orbital φ:
# Σ_m conj(χ[m]) f_m and Σ_m φ[m] f†_m give zero. The orbitals need not be orthonormal.
function _annihilators(parent::SlaterParent)
    N = size(parent.occupied_orbitals, 2)
    basis = svd(parent.occupied_orbitals; full=true).U # the first N columns span the filled orbitals
    filled, empty = basis[:, 1:N], basis[:, N+1:end]
    return [conj(empty) zero(filled); zero(empty) filled]
end

# The parent with pairing has no quasiparticle: the adjoint Σ_m (conj(u[m]) f_m + conj(v[m]) f†_m) of every operator
# that creates one gives zero.
_annihilators(parent::PairedParent) = conj(parent.quasiparticles)

# The data of the direct sampling for the operators that give zero on the parent: the covariance matrix of the tilted
# parent and the pairs of sites.
function _direct_sampling_data(annihilators::AbstractMatrix{<:Number})
    covariance_matrix = _covariance_matrix(static_tilt(annihilators))
    return covariance_matrix, _strongest_pairs(covariance_matrix)
end

"""
    _covariance_matrix(annihilators)

The covariance matrix in the Majorana basis of the Gaussian state on which the operators `annihilators` give zero
(columns `(a, b)` for `Σ_m (a[m] f_m + b[m] f†_m)`, orthonormal).

The mode `m` has the two Majorana modes `γ_{2m-1} = f_m + f†_m` and `γ_{2m} = -i (f_m - f†_m)`, and
`Γ[j, k] = -(i/2) ⟨γ_j γ_k⟩` for `j ≠ k`. This matrix is real and antisymmetric, and `Γ[2m-1, 2m] = 1/2 - ⟨n_m⟩`.
With `Ψ = (f_1, ..., f†_1, ...)` and the matrix `R` of the operators, `⟨Ψ Ψ†⟩ = conj(R R†)`. So with the rows
`q_j` of the Majorana modes in the basis of these operators, `⟨γ_j γ_k⟩ = q_j · conj(q_k)`.
"""
function _covariance_matrix(annihilators::AbstractMatrix{<:Number})
    n_modes = size(annihilators, 2)
    majorana_rows = Matrix{ComplexF64}(undef, 2n_modes, n_modes)
    for m in 1:n_modes
        f, f_dagger = view(annihilators, m, :), view(annihilators, n_modes + m, :)
        majorana_rows[2m-1, :] .= conj.(f) .+ conj.(f_dagger)
        majorana_rows[2m, :] .= im .* (conj.(f_dagger) .- conj.(f))
    end
    covariance_matrix = imag.(majorana_rows * adjoint(majorana_rows)) ./ 2
    return (covariance_matrix .- transpose(covariance_matrix)) ./ 2 # exactly antisymmetric
end

###########################################################################################################

# The modes that hold a parton in a spin configuration: the up parton of a site for the spin 0 and its down parton for
# the spin 1. A configuration given as matrix is read in column-major order.
function _parton_modes(state::GutzwillerProjectedState, configuration::AbstractArray{<:Integer})
    length(configuration) == state.N || throw(DimensionMismatch(
        "the configuration has $(length(configuration)) sites, the state $(state.N)",
    ))
    all(spin -> spin == 0 || spin == 1, configuration) || throw(DomainError(
        configuration,
        "the spins must be 0 (up) or 1 (down)",
    ))
    return [2site - 1 + spin for (site, spin) in enumerate(vec(configuration))]
end

"""
    get_amplitude(state::GutzwillerProjectedState, configuration::AbstractVector{<:Integer})

Returns the amplitude of the spin configuration `configuration` (one entry per site, `0` for up and `1` for down).
It is not normalized.

With the ordering `|σ_1 ... σ_N⟩ = f†_{1σ_1} f†_{2σ_2} ... f†_{Nσ_N} |0⟩` of the partons, the amplitude of a parent
without pairing is the determinant of the rows of its occupied orbitals that belong to the partons of the
configuration. With pairing it is the Pfaffian amplitude of the parent, as for a `GaussianState`.
"""
function get_amplitude(state::GutzwillerProjectedState, configuration::AbstractVector{<:Integer})
    modes = _parton_modes(state, configuration)
    isnothing(state.Nup) || count(iszero, configuration) == state.Nup || return zero(ComplexF64)
    return _amplitude(state.parent, modes)
end

# amplitude of the parent on the configuration of its 2N modes in which exactly `modes` hold a parton
_amplitude(parent::SlaterParent, modes::Vector{Int}) = ComplexF64(det(view(parent.occupied_orbitals, modes, :)))
function _amplitude(parent::PairedParent, modes::Vector{Int})
    occupations = zeros(Int, size(parent.quasiparticles, 2))
    occupations[modes] .= 1
    return ComplexF64(get_amplitude(parent.amplitude_cache, occupations))
end

"""
    get_prob(state::GutzwillerProjectedState, configuration::AbstractVector{<:Integer})

Returns the weight `|amplitude|^2` of the spin configuration `configuration` of all sites. It is not normalized.

A part of the sites has no closed form for its probability. The direct sampling uses an estimate of it, see
[`ProjectedGaussianSchurCache`](@ref).
"""
get_prob(state::GutzwillerProjectedState, configuration::AbstractVector{<:Integer}) =
    abs2(get_amplitude(state, configuration))

###########################################################################################################

"""
    gutzwiller_log_gradient(state::GutzwillerProjectedState, configuration::AbstractArray{<:Integer})

Returns the log-derivatives `∂ log(amplitude) / ∂ηᵢ` of the amplitude of the spin configuration `configuration` with
respect to the parameters of the state.

A change `dH_BdG` of the parton Hamiltonian changes the log of the amplitude by `tr(Y dH_BdG)` in first order, with
a matrix `Y` that depends on the parent and on the configuration (see `_gradient_weights`). The trace is taken over
the nonzero entries of `∂H_BdG/∂ηᵢ`. The common phase and the norm of the parent are arbitrary and fixed such that the
change of the parent has no overlap with the parent; differences of log-amplitudes do not depend on this.
"""
function gutzwiller_log_gradient(state::GutzwillerProjectedState, configuration::AbstractArray{<:Integer})
    isempty(state.η) && return ComplexF64[]
    modes = _parton_modes(state, configuration)
    isnothing(state.Nup) || count(iszero, configuration) == state.Nup || throw(ArgumentError(
        "the configuration has $(count(iszero, configuration)) up spins, the state $(state.Nup)",
    ))
    Y = _gradient_weights(state.parent, modes)
    n_rows = size(Y, 1) # without pairing Y has only the hopping block, the other entries of the derivatives do not count
    return ComplexF64[
        sum(Y[column, row] * value for (row, column, value) in dH if max(row, column) <= n_rows; init=zero(ComplexF64))
        for dH in state.hamiltonian_derivatives
    ]
end

# Without pairing only the hopping block `dT` of `dH_BdG` counts. It mixes the empty orbitals `U` into the filled
# orbitals `V` in first order, `dV = U ((U† dT V) ./ (ε_filled' .- ε_empty))`, and
# d log(det(V[modes, :])) = tr(Y dT) with the Y below.
function _gradient_weights(parent::SlaterParent, modes::Vector{Int})
    occupied, unoccupied = parent.occupied_orbitals, parent.unoccupied_orbitals
    response_denominators = reshape(parent.occupied_energies, 1, :) .- reshape(parent.unoccupied_energies, :, 1)
    selected_response = inv(occupied[modes, :]) * unoccupied[modes, :]
    response_weights = Matrix(transpose(selected_response)) ./ response_denominators
    return occupied * transpose(response_weights) * adjoint(unoccupied)
end

#=
    With pairing. Let a†_k be the operator that creates the quasiparticle k with the energy E_k, from the eigenvector
    w_k = (u_k, v_k) of H_BdG, and |ψ⟩ the parent. The change dH = 1/2 Ψ† dH_BdG Ψ of the Hamiltonian creates two
    quasiparticles on the parent, with the weights C[k, l] = w_k† dH_BdG (conj(v_l), conj(u_l)). Such a state lies
    E_k + E_l above the parent, so in first order

        |dψ⟩ = -Σ_{k<l} C[k, l] / (E_k + E_l) a†_k a†_l |ψ⟩,

    and d log(amplitude) = ⟨S|dψ⟩ / ⟨S|ψ⟩ for the configuration S of the partons. This needs

        c[k, l] = ⟨S| a†_k a†_l |ψ⟩ / ⟨S|ψ⟩.

    It follows from three facts about t[i, j] = ⟨S| Ψ_i Ψ_j |ψ⟩ / ⟨S|ψ⟩:
    1. t vanishes on the right for the operators that give zero on |ψ⟩: the columns of R = conj(W), W = (w_1, ...).
    2. t vanishes on the left for the operators that give zero on ⟨S|: f_m for a mode with a parton (the entry m of
       Ψ) and f†_m for a mode without one (the entry 2N + m). These entries are `selected`, the others `others`.
    3. t[i, j] + t[j, i] is the anticommutator of Ψ_i and Ψ_j: 1 for a pair f_m, f†_m and 0 otherwise.
    With X = (v; u) for the operators a†_l this gives c = W[selected, :]ᵀ (X[selected, :] - R[selected, :] R[others, :]⁻¹ X[others, :]).
    Collecting the terms, d log(amplitude) = tr(Y dH_BdG) with the Y below.
=#
function _gradient_weights(parent::PairedParent, modes::Vector{Int})
    W, energies = parent.quasiparticles, parent.energies
    n_modes = length(energies)
    swap_halves(A) = vcat(view(A, n_modes+1:2n_modes, :), view(A, 1:n_modes, :)) # (u; v) -> (v; u)
    has_parton = falses(n_modes)
    has_parton[modes] .= true
    selected = vcat(findall(has_parton), n_modes .+ findall(.!has_parton))
    others = vcat(findall(.!has_parton), n_modes .+ findall(has_parton))

    R, X = conj(W), swap_halves(W)
    c = transpose(W[selected, :]) * (X[selected, :] .- R[selected, :] * (R[others, :] \ X[others, :]))
    weights = transpose(c) ./ (energies .+ energies')
    return swap_halves(conj(W)) * weights * adjoint(W) ./ -2
end

# the parameters of the trial state are the last entries of Ok
function get_Ok(state::GutzwillerProjectedState, S::Matrix{Int64}, Ok)
    gradient = gutzwiller_log_gradient(state, S)
    Ok[end-length(gradient)+1:end] .= gradient
    return Ok
end

###########################################################################################################

# Directions of the fugacities along which the covariance of the site occupations is smaller than this share of its
# largest value do not change the densities and are left out of the Newton step of the static tilt.
const _STATIC_TILT_SINGULAR_DIRECTION = 1e-10

"""
    static_tilt(annihilators; tolerance=1e-10, maxiter=100)

Return the operators that give zero on a parent state with one parton per site on average and the same Gutzwiller
projection as the parent of `annihilators` (a `4N × 2N` matrix with the columns `(a, b)` for the operators
`Σ_m (a[m] f_m + b[m] f†_m)`, interleaved basis `(1↑, 1↓, 2↑, 2↓, ...)`). The returned columns are orthonormal.

The tilted parent is `∏_l z_l^(n_l/2) |parent⟩` with a fugacity `z_l > 0` per site. After the projection `n_l = 1`
on every site, so all projected amplitudes only change by the common factor `∏_l z_l^(1/2)`: the projected state is
the same. Moving the weight `z_l^(n_l/2)` through an operator multiplies `f_m` on the site `l` by `z_l^(-1/2)` and
`f†_m` by `z_l^(1/2)`, so the tilted parent is again a Gaussian state. The `z_l` are chosen such that `⟨n_l⟩ = 1`
on every site. Newton's method finds them: the gradient is `1 - ⟨n_l⟩` and the Hessian is the covariance of the site
occupations.

The tilted parent is only used to draw samples. Without the tilt the parent can have far more or fewer than one
parton on a site (edge charges on open lattices), and the direct sampling, which only enforces single occupancy on
the sites drawn so far, proposes configurations with a wrong weight. Every tilt is exact, also one that did not
converge; it is then only a weaker proposal.
"""
function static_tilt(
    annihilators::AbstractMatrix{<:Number};
    tolerance::Real=1e-10,
    maxiter::Integer=100,
)
    n_modes = size(annihilators, 2)
    number_of_sites = n_modes ÷ 2
    f_rows, f_dagger_rows = annihilators[1:n_modes, :], annihilators[n_modes+1:end, :]
    function tilted_annihilators(log_z)
        scale = exp.(repeat(log_z; inner=2) ./ 2)
        return Matrix(qr([f_rows ./ scale; f_dagger_rows .* scale]).Q)[:, 1:n_modes]
    end
    # the mode m holds Σ |b[m]|^2 partons, summed over the operators
    density_error(tilted) = [sum(abs2, view(tilted, n_modes+2l-1:n_modes+2l, :)) for l in 1:number_of_sites] .- 1

    log_z = zeros(number_of_sites)
    tilted = tilted_annihilators(log_z)
    error = density_error(tilted)
    for _ in 1:maxiter
        maximum(abs, error) < tolerance && break
        # covariance of the occupations of two modes: |⟨f_a f_b⟩|^2 - |⟨f†_a f_b⟩|^2, and ⟨n_a⟩ more for a = b
        f_part, f_dagger_part = view(tilted, 1:n_modes, :), view(tilted, n_modes+1:2n_modes, :)
        mode_covariance = abs2.(f_part * adjoint(f_dagger_part)) .- abs2.(f_dagger_part * adjoint(f_dagger_part))
        covariance = [sum(view(mode_covariance, 2l-1:2l, 2m-1:2m)) for l in 1:number_of_sites, m in 1:number_of_sites]
        covariance[diagind(covariance)] .+= error .+ 1
        # Without pairing the number of partons is fixed and a common factor on all z_l changes nothing. The
        # pseudoinverse leaves this direction out.
        step = -(pinv(covariance; rtol=_STATIC_TILT_SINGULAR_DIRECTION) * error)
        step_size = 1.0
        while true # halve the step until the largest density error decreases
            new_tilted = tilted_annihilators(log_z .+ step_size .* step)
            new_error = density_error(new_tilted)
            if maximum(abs, new_error) < maximum(abs, error) || step_size < 1e-4
                log_z .+= step_size .* step
                tilted, error = new_tilted, new_error
                break
            end
            step_size /= 2
        end
    end
    if maximum(abs, error) > sqrt(tolerance)
        @warn "The static tilt of the parton state did not converge: the density deviates from one parton per site by up to $(maximum(abs, error)). The sampling stays exact but is less efficient."
    end
    return tilted
end

# Number of partners of every site in the pairs of the direct sampling. Measured on the flux state of the triangular
# lattice: 3 partners give the same effective share of the samples as the neighbours of the lattice. More partners
# give less, because pairs that overlap correct the same correlation several times.
const _PROJECTED_SCHUR_PARTNERS_PER_SITE = 3

# The pairs of sites for the direct sampling: every site with the partners it is correlated with most strongly in the
# tilted parent. The strength of the sites l and m is the sum of the squares of the entries of the covariance matrix
# between their Majorana modes.
function _strongest_pairs(covariance_matrix::AbstractMatrix{<:Real})
    number_of_sites = size(covariance_matrix, 1) ÷ 4
    site_pairs = Tuple{Int,Int}[]
    for l in 1:number_of_sites
        partners = filter(!=(l), 1:number_of_sites)
        strengths = [sum(abs2, view(covariance_matrix, 4l-3:4l, 4m-3:4m)) for m in partners]
        strongest = partners[sortperm(strengths; rev=true)[1:min(_PROJECTED_SCHUR_PARTNERS_PER_SITE, end)]]
        append!(site_pairs, minmax.(l, strongest))
    end
    return unique!(site_pairs)
end

"""
    ProjectedGaussianSchurCache(state; order=1:state.N)

Direct-sampling cache for a [`GutzwillerProjectedState`](@ref). It holds the covariance matrix of the tilted parent
in the Majorana basis (see [`static_tilt`](@ref)), conditioned on the physical spins drawn so far, with the sites in
the sampling order. The site at the position `p` has the Majorana modes `4p-3, ..., 4p`: two for its up and two for
its down parton. If `state.Nup` is fixed, branches that cannot reach that sector are assigned zero proposal weight.

The proposal weight of a spin on the next site `k` is

    g_k(s) = w_k(s) · F(s),

where `w_k(s)` is the probability of the parent that the site `k` holds exactly the parton `s`, given single
occupancy on the sites drawn so far. `F(s)` estimates the probability that all sites not drawn yet are singly
occupied, after fixing `s`. The exact conditional probability of the projected state has the exact value of this
probability here; it has no closed form. `F` is built from single sites and from the pairs in `state.pairs`,

    F = ∏_l W_l ∏_⟨l,m⟩ P_lm / (W_l W_m),

with `W_l` (`P_lm`) the probability that the site `l` (the sites `l` and `m`) are singly occupied. Both are
Pfaffians of small blocks of the covariance matrix. The pairs are, for every site, the sites it is correlated with
most strongly in the tilted parent.

`F` only changes how the samples are drawn. The amplitude of the state and the importance weights are exact for
every choice of it.
"""
mutable struct ProjectedGaussianSchurCache
    covariance_matrix::Matrix{Float64}  # only the entries below the diagonal, of the sites not drawn yet, are used
    candidates::Vector{Matrix{Float64}} # the same after fixing the next site to up and to down
    probabilities::Vector{Float64}      # proposal weights of the next site
    candidates_ready::Bool              # candidates and probabilities belong to the next site
    remaining_sites::Vector{Int}
    pairs::Vector{Tuple{Int,Int}}       # as positions in the sampling order
    target_Nup::Union{Nothing,Int}
    measured_up::Int
end

const _PROJECTED_SCHUR_PROBABILITY_TOLERANCE = 10sqrt(eps(Float64))
# Shares of the plain weight of a site (the probability of the parent that the site is singly occupied).
# A spin with a smaller share is not proposed: its conditioned covariance matrix has no accurate digits left.
const _PROJECTED_SCHUR_MINIMAL_SHARE = 1e-14
# Below this share the factor from the sites not drawn yet is not evaluated for a spin.
const _PROJECTED_SCHUR_INACCURATE_SHARE = 1e-10

function ProjectedGaussianSchurCache(
    state::GutzwillerProjectedState;
    order::AbstractVector{<:Integer}=1:state.N,
)
    sites = collect(Int, order)
    sort(sites) == 1:state.N || throw(ArgumentError(
        "the sampling order must be a permutation of 1:$(state.N)",
    ))
    majorana_modes = [4site - 4 + mode for site in sites for mode in 1:4]
    position_of_site = invperm(sites)
    covariance_matrix = state.covariance_matrix[majorana_modes, majorana_modes]
    return ProjectedGaussianSchurCache(
        covariance_matrix,
        [similar(covariance_matrix), similar(covariance_matrix)],
        zeros(2),
        false,
        sites,
        [minmax(position_of_site[k], position_of_site[l]) for (k, l) in state.pairs],
        state.Nup,
        0,
    )
end

# the four Majorana modes of the site at a position of the sampling order
_majorana_modes(position::Int) = (4position - 3, 4position - 2, 4position - 1, 4position)

# Pfaffian of the antisymmetric matrix `A` on the given rows and columns, by expansion along the first of them.
# For the 4 and 8 Majorana modes of one and of two sites, in rising order. Only entries below the diagonal are read:
# the Pfaffian of the transposed matrix is the same for these sizes.
_pfaffian(A::AbstractMatrix, ::Tuple{}) = one(eltype(A))
function _pfaffian(A::AbstractMatrix, indices::NTuple{K,Int}) where {K}
    others = Base.tail(indices)
    pfaffian = zero(eltype(A))
    for j in 1:K-1
        remaining = ntuple(i -> others[i < j ? i : i + 1], Val(K - 2)) # without the partner of the first index
        pfaffian += (isodd(j) ? 1 : -1) * A[others[j], indices[1]] * _pfaffian(A, remaining)
    end
    return pfaffian
end

# The measurement block K = Γ_tt + M_t / 2 of the site t at `position`, given that it holds exactly the parton `spin`
# (0 => up, 1 => down), as its entries above the diagonal. M_t has the entry -1 between the two Majorana modes of the
# parton that is there and +1 between those of the other one. The probability of this outcome is -Pf(K).
function _measurement_block(covariance::Matrix{Float64}, position::Int, spin::Integer)
    a, b, c, d = _majorana_modes(position)
    up_sign = spin == 0 ? -1 : 1
    return -covariance[b, a] + up_sign / 2, -covariance[c, a], -covariance[d, a],
           -covariance[c, b], -covariance[d, b], -covariance[d, c] - up_sign / 2
end

# Write into `conditioned` the covariance matrix of the sites after `position`, given that the site at `position`
# holds exactly the parton `spin`: the Schur complement Γ_RR - Γ_Rt K⁻¹ Γ_tR of the measurement block K of the site.
# The matrix is antisymmetric, so only its entries below the diagonal are read and written.
function _condition_on_site!(
    conditioned::Matrix{Float64},
    covariance::Matrix{Float64},
    position::Int,
    spin::Integer,
)
    a, b, c, d = _majorana_modes(position)
    k12, k13, k14, k23, k24, k34 = _measurement_block(covariance, position, spin)
    pfaffian = k12 * k34 - k13 * k24 + k14 * k23
    @inbounds for column in 4position+1:size(covariance, 1)
        # the four rows of K⁻¹ * covariance[site modes, column]; K⁻¹ has the entries ±k / Pf(K)
        g1, g2, g3, g4 = -covariance[column, a], -covariance[column, b], -covariance[column, c], -covariance[column, d]
        from_1 = (-k34 * g2 + k24 * g3 - k23 * g4) / pfaffian
        from_2 = (k34 * g1 - k14 * g3 + k13 * g4) / pfaffian
        from_3 = (-k24 * g1 + k14 * g2 - k12 * g4) / pfaffian
        from_4 = (k23 * g1 - k13 * g2 + k12 * g3) / pfaffian
        @simd for row in column+1:size(covariance, 1)
            conditioned[row, column] = covariance[row, column] - covariance[row, a] * from_1 -
                covariance[row, b] * from_2 - covariance[row, c] * from_3 - covariance[row, d] * from_4
        end
    end
    # Remove the roundoff of the mode occupations immediately so it cannot accumulate over the remaining sites: the
    # entry between the two Majorana modes of a mode is n - 1/2 with 0 <= n <= 1.
    @inbounds for mode in 4position+1:2:size(covariance, 1)
        conditioned[mode+1, mode] = clamp(conditioned[mode+1, mode], -0.5, 0.5)
    end
    return conditioned
end

# log of the factor F from the sites after `position` (see ProjectedGaussianSchurCache). The parity of a site is
# (-1)^n_l, and the expectation value of a product of parities is the Pfaffian of 2Γ on the Majorana modes of these
# sites. So
#   W_l = (1 - d_l) / 2   and   P_lm = (1 - d_l - d_m + d_lm) / 4.
function _log_unmeasured_factor(
    covariance::Matrix{Float64},
    pairs::Vector{Tuple{Int,Int}},
    position::Int,
)
    number_of_sites = size(covariance, 1) ÷ 4
    parity = zeros(number_of_sites)
    log_single = zeros(number_of_sites)
    log_factor = 0.0
    @inbounds for l in position+1:number_of_sites
        parity[l] = 2^2 * _pfaffian(covariance, _majorana_modes(l))
        log_single[l] = log(max((1 - parity[l]) / 2, floatmin(Float64)))
        log_factor += log_single[l]
    end
    @inbounds for (l, m) in pairs
        l > position || continue
        pair_parity = 2^4 * _pfaffian(covariance, (_majorana_modes(l)..., _majorana_modes(m)...))
        pair = (1 - parity[l] - parity[m] + pair_parity) / 4
        log_factor += log(max(pair, floatmin(Float64))) - log_single[l] - log_single[m]
    end
    return log_factor
end

"""
    projected_conditional_probabilities(cache)

Return the two proposal weights for the next physical spin (see [`ProjectedGaussianSchurCache`](@ref)). With a fixed
`target_Nup`, a spin that cannot reach that sector gets zero weight. The weights are not normalized; the sampler
combines them with the PEPS weights and records the resulting normalized proposal in `logpc`.
"""
function projected_conditional_probabilities(cache::ProjectedGaussianSchurCache)
    isempty(cache.remaining_sites) && throw(ArgumentError("all sites have already been measured"))
    covariance = cache.covariance_matrix
    number_of_sites = size(covariance, 1) ÷ 4
    position = number_of_sites - length(cache.remaining_sites) + 1
    # Physical convention: 0 => up => (n_up,n_down)=(1,0), and 1 => down => (0,1).
    probabilities = cache.probabilities
    tolerance = _PROJECTED_SCHUR_PROBABILITY_TOLERANCE
    for spin in 0:1
        k12, k13, k14, k23, k24, k34 = _measurement_block(covariance, position, spin)
        probabilities[spin + 1] = -(k12 * k34 - k13 * k24 + k14 * k23)
        (-tolerance <= probabilities[spin + 1] <= 1 + tolerance) || throw(DomainError(
            probabilities[spin + 1],
            "the covariance matrix of the parent gives an invalid spin probability",
        ))
        probabilities[spin + 1] = clamp(probabilities[spin + 1], 0.0, 1.0)
    end
    if !isnothing(cache.target_Nup) # tracks how many up spins have already been selected
        sites_after = length(cache.remaining_sites) - 1
        for spin in 0:1 # spin=0 => up, spin=1 => down
            up_after = cache.measured_up + (spin == 0)
            if up_after > cache.target_Nup || up_after + sites_after < cache.target_Nup
                probabilities[spin + 1] = 0.0
            end
        end
    end
    # the factor from the sites not drawn yet, for both spins
    log_factors = zeros(2)
    plain_weight = sum(probabilities)
    for spin in 0:1
        if probabilities[spin + 1] <= _PROJECTED_SCHUR_MINIMAL_SHARE * plain_weight
            probabilities[spin + 1] = 0.0
            continue
        end
        _condition_on_site!(cache.candidates[spin + 1], covariance, position, spin)
        log_factors[spin + 1] = _log_unmeasured_factor(cache.candidates[spin + 1], cache.pairs, position)
    end
    # The conditioned matrix of a spin with a very small plain weight is inaccurate. Its factor is not trusted: the
    # spin gets the factor of the other spin, so that a spin that is possible is never starved by roundoff.
    for spin in 0:1
        if 0 < probabilities[spin + 1] < _PROJECTED_SCHUR_INACCURATE_SHARE * plain_weight
            log_factors[spin + 1] = log_factors[2 - spin]
        end
    end
    # only the ratio of the two factors matters; their common size is divided out so that it cannot underflow
    largest_log_factor = any(>(0), probabilities) ? maximum(log_factors[probabilities .> 0]) : 0.0
    probabilities .*= exp.(log_factors .- largest_log_factor)
    cache.candidates_ready = true
    return copy(probabilities)
end

"""
    condition_projected_gaussian!(cache, spin)

Commit a physical-spin choice to a projected-state direct-sampling cache.
"""
function condition_projected_gaussian!(
    cache::ProjectedGaussianSchurCache,
    spin::Integer,
)
    spin in (0, 1) || throw(ArgumentError("spin must be 0 or 1, got $spin"))
    cache.candidates_ready || projected_conditional_probabilities(cache)
    probability = cache.probabilities[spin + 1]
    probability > 0 || throw(ArgumentError(
        "cannot condition on a zero-probability physical spin",
    ))
    # the conditioned matrix of the chosen spin was already computed for its proposal weight
    cache.covariance_matrix, cache.candidates[spin + 1] = cache.candidates[spin + 1], cache.covariance_matrix
    cache.candidates_ready = false
    cache.measured_up += spin == 0
    popfirst!(cache.remaining_sites)
    return probability
end
