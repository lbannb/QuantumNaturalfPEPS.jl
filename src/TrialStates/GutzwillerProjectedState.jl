#=
    Gutzwiller projected Gaussian states (GWGS) of spins 1/2: amplitudes, log-derivatives and direct sampling.

    Names. Every spin is written with two fermions (partons) on its site. The Gaussian state of the partons is called
    GS in all comments of this file and `parent` in the names of the code (`state.parent`, `SlaterParent`,
    `build_parent`). The GWGS is the GS without every configuration that does not have exactly one parton on every
    site. An up parton is the spin 0, a down parton the spin 1.

    Numbering of the modes. The partons have 2N modes in the interleaved basis (1↑, 1↓, 2↑, 2↓, ...): the mode 2l-1 is
    the up and the mode 2l the down parton of the site l. A configuration given as a matrix is read in column-major
    order, as everywhere in the package. Inside a sweep a site is named by its position: the site at the position k is
    the k-th that is drawn.

    The two pictures. The kind of the GS chooses one of them (`_picture`).
    - Particle-hole picture, for a GS that conserves Sz (`ParticleHoleParent`). The map d_l = f†_{l↓} of the down
      partons turns the GS into a Slater determinant in the 2N modes (l, ↑) and (l, d): the mode 2l-1 is the up parton
      and the mode 2l the hole of the down parton of the site l. Spin up on the site l means that both modes of the
      site are full, spin down that both are empty. A site with exactly one parton has both modes full or both empty.
      A site with no parton or with two has one mode full and one empty. The state is given by its correlation matrix
      C (2N × 2N, a projector: C = Φ Φ† with the occupied orbitals Φ; real and symmetric for a real GS, Hermitian for
      a complex one). All amplitudes and weights are determinants.
    - Majorana picture, for every other GS (`SlaterParent`, `PairedParent`). The state is given by the matrix G = 2Γ
      with the covariance matrix Γ of its 4N Majorana modes (see `_covariance_matrix`). G is real and antisymmetric
      for every GS, also for one with complex parameters, and G² = -1. The site at the position k has the modes 4k-3
      to 4k: two of its up parton and two of its down parton. The weights are Pfaffians, and the probability of a pair
      of sites is a Pfaffian of an 8 × 8 block, so this picture is slower. (The Γ of the project report has no factor
      1/2: it is this G, up to the convention for the signs of its entries.)
    Both pictures take the same steps. The section "Proposal: shared steps" holds what they share, and each of the two
    sections after it supplies the same list of functions for its picture.

    The proposal of the direct sampling. The spins are drawn site by site. At the position k the proposal gives a
    weight to spin up and to spin down:

        weight(spin) = norm of the GS with the spins drawn so far and with one parton on each of these sites
                       × factor F_k from the sites not drawn yet.

    The exact conditional probability of the GWGS would need the probability that all sites not drawn yet hold exactly
    one parton, which has no closed form. Four steps replace it:
    1. The tilt (`tilt_gaussian_state`). Before the sweep the GS is multiplied by an operator on every site that does
       not change the projected state, such that every site holds one parton on average.
    2. The factor F_k (`_strongest_pairs`, `_log_pair_factor!`). It estimates the probability above from single sites
       and from pairs of sites: every site with the partners it is correlated with most strongly.
    3. The tilt update (`_update_tilt!`; in the Majorana picture inside `_evaluate_candidate!`). After a spin is
       fixed, the tilt of the few undrawn sites that are furthest from one parton on average is corrected by one
       Newton step.
    4. The field (`peps_field`, `_with_field`). A PEPS that is sampled together with the GWGS prefers one of the two
       spins on every site. This is put into the GS before the sweep as a field per site. The weight of a spin
       divides the field of its own site out again, because the PEPS already contains this site itself.
    All four change only how the samples are drawn. The amplitudes of the state and the importance weights stay exact.

    The tilt operator. The isospin of a site is τ = ψ† σ ψ with ψ = (f_↑, f†_↓) and the Pauli matrices σ:
    τ_z = n_↑ + n_↓ - 1 counts the partons, τ_x and τ_y create and remove a pair of partons on the site. The isospin is
    zero on a site with exactly one parton. So the operator

        ∏_l exp(-λ_l · τ_l / 2)

    with any real vectors λ_l does not change the projected state: this is the tilt. The code uses this sign
    everywhere. The project report writes exp(+λ·τ/2), so its λ has the opposite sign. For a real GS only τ_z and τ_x
    have a mean, and τ_y decouples from them: the real code of the particle-hole picture uses two components, its
    complex code and the Majorana picture all three. The Majorana picture measures T = -τ and writes the same operator
    as exp(λ·T/2) (see its `_with_tilt`).

    The data of a sweep. `build_sweep_start` builds the GS as it enters a sweep (field, tilt, order of the sites, pairs
    of F_k) as a `GutzwillerSweepStart`. It is never changed afterwards, all threads read it, and the state keeps it
    until the next `write!`, or until a sample asks for another order of the sites or for other settings. Every sample makes its own `GutzwillerSamplingCache` from it, with the work space of its
    picture (`ParticleHoleWork` or `MajoranaWork`).
=#

###########################################################################################################
# Constants
#
# Every number of this file that is not part of a formula stands here, with what it does and why it has this value.
# "Not tuned" is short for: the value was chosen when the method was developed and was not tuned again.

# ---- defaults of the settings of the state: only the two public constructors use them ----

# Partners of every site in the factor F_k (step 2). Measured on the flux state of the triangular lattice: more than
# 3 partners give less, because pairs that overlap correct the same correlation several times.
const DEFAULT_PARTNERS_PER_SITE = 3

# Sites of the tilt update after every drawn spin (step 3). Measured at 12x12 before the sweep was made faster: with
# a PEPS the share of effective samples rises from 30.7 % to 40.1 %, for 8 ms more per sample of 80 to 85 ms. For the
# state alone the sweep is the whole cost, and fewer sites give more effective samples per second: 84 with 0 sites
# and 74 with 1 site against 49 with 3 sites.
const DEFAULT_TILT_UPDATE_SITES = 3

# Smallest gap of the partons in units of the width of their spectrum, and largest pairing that counts as none, in
# units of the largest entry of the Hamiltonian. Not tuned.
const DEFAULT_GAP_TOLERANCE = 1e-8

# ---- the GS of the partons ----

# Largest entry of the parton Hamiltonian that changes Sz, in units of its largest entry (at least 1), up to which the
# Hamiltonian counts as conserving Sz. It decides between the particle-hole and the Majorana picture. The amplitudes
# do not jump at the threshold: measured, a field of 1e-13 that breaks Sz (particle-hole picture) and one of 1e-11
# (Majorana picture) give the same amplitudes to 5e-15.
const SZ_CONSERVATION_TOLERANCE = 1e-12

# A Fermi level below this share of the width of the spectrum counts as zero. A Hamiltonian with particle-hole
# symmetry has its Fermi level at zero, and rounding must not shift it. Measured when the removal of this constant
# was tried (4x4 and 6x6, hopping only): without it the Fermi level is of the order of rounding, the orbitals of the
# degenerate levels come out in another basis, and every amplitude changes by one common phase. The projected state
# is the same, but its numbers are not, so the constant stays.
const _ZERO_FERMI_LEVEL = 1e-12

# `target_Sz` of a Gaussian state must give a whole number of up spins. It is a multiple of 1/2 up to rounding: this
# is the largest distance from a whole number that counts as rounding.
const SECTOR_ROUNDING_TOLERANCE = 1e-8

# ---- parameters and log-derivatives ----

# Largest imaginary part that `write!` drops from parameters that must stay real, in units of the norm of the
# parameters (at least 1). Only the rounding of an optimizer is this small.
const REAL_PARAMETER_TOLERANCE = 1e-12

# Largest imaginary part of a log-derivative that counts as rounding when the log-derivatives go into a real vector,
# in units of the largest log-derivative (at least 1). Measured for a real GS that does not conserve Sz: 7e-16.
const REAL_GRADIENT_TOLERANCE = 1e-10

# ---- the tilt before the sweep (step 1, tilt_gaussian_state) ----

# The Newton iteration of the tilt stops when the largest mean isospin of a site is below TILT_TOLERANCE, or after
# TILT_MAX_STEPS steps. Directions in which the covariance of the isospins is below TILT_EIGENVALUE_CUT are left out
# of a step: they do not fluctuate (a GS without pairing has a fixed number of partons). The three values are not
# sensitive: a tilt changes only the proposal and never the projected state, whether it has converged or not.
const TILT_TOLERANCE = 1e-10
const TILT_MAX_STEPS = 60
const TILT_EIGENVALUE_CUT = 1e-9

# A Newton step of the tilt is shortened so that none of its components exceeds TILT_LARGEST_STEP. Then it is halved
# until the largest mean isospin decreases. Once less than the share TILT_SMALLEST_STEP_SIZE of the step is left, it
# is taken as it is. Not tuned.
const TILT_LARGEST_STEP = 2.0
const TILT_SMALLEST_STEP_SIZE = 1e-4

# Largest mean isospin of a site that the tilt may leave without a warning. Not tuned.
const TILT_WARNING_THRESHOLD = 1e-5

# ---- the sweep ----

# A spin whose probability in the GS (with tilt and field) is below this floor gets no weight and cannot be drawn,
# although its amplitude need not be zero. Measured: nothing is lost for an ordinary GS, 3e-10 to 4e-9 of the weight
# if one site is almost empty, and a GS with fewer than 1e-13 partons on a site cannot be sampled at all. Not tuned.
const PROBABILITY_FLOOR = 1e-13

# Smallest probability of one parton on a site, and on both sites of a pair, that the factor F_k uses. It keeps the
# logarithm finite for a site that cannot hold one parton. It is the smallest normal number.
const WEIGHT_FLOOR = floatmin(Float64)

# Two partners of a site count as equally strong if their strengths differ by less than this share of the largest
# strength of the site (see _strongest_pairs). Rounding errors of the strengths are of the order 1e-15.
const PAIR_STRENGTH_TIE = 1e-8

# Two undrawn sites count as equally far from one parton if their squared mean isospins differ by less than this share
# of the largest one (see _select_largest!). The tilt update then takes the site that is drawn earlier. Sites that
# are equal by the symmetry of the lattice differ by rounding only, of the order 1e-15. Without the rule rounding
# chose among them, and one unit of rounding in the start matrix moved the log of the proposal by percent.
const SQUARED_ISOSPIN_TIE = 1e-8

# Added to the fluctuation of every isospin in the tilt update (step 3). It keeps the covariance of the isospins
# positive definite for a site with a fixed isospin, so that the Cholesky factorization of the Newton step exists.
# The tilt before the sweep diagonalises its covariance and leaves such directions out instead (TILT_EIGENVALUE_CUT).
# Not tuned.
const ISOSPIN_COVARIANCE_SHIFT = 1e-6

# The Newton step of the tilt update is shortened so that none of its components exceeds this. The tilt before the
# sweep allows more (TILT_LARGEST_STEP) because it tests every step and halves it; the tilt update takes its one
# step untested. Not tuned.
const TILT_UPDATE_LARGEST_STEP = 1.0

# Half of the range of the exponents of a Float64. A product of positive factors is kept as mantissa × 2^exponent
# (see _times): while the mantissa and the next factor are in this range, their product cannot overflow or underflow.
const PRODUCT_RANGE = 2.0^512

# Stands for "the number of up spins is not fixed" in the start data of a sweep. A plain number, so that the sweep
# reads an Int and no Union.
const UP_SPINS_NOT_FIXED = -1

# ---- speed only: every value gives the same samples up to rounding ----

# Rank of the changes that are collected before they are applied to the correlation matrix in one step (particle-hole
# picture). Every read of a column pays for all collected changes, and the flush costs the same per unit of rank at
# every rank. Measured per sweep for the ranks 8 / 16 / 32 / 64 / 256: 1.27 / 1.29 / 1.35 / 1.53 / 2.47 ms at 8x8 and
# 7.04 / 6.93 / 7.32 / 8.27 / 13.3 ms at 12x12.
const PARTICLE_HOLE_PENDING_RANK = 16

# Number of column blocks of the flush of the particle-hole picture. With more blocks less of the upper triangle is
# computed for nothing, and every block is one more product. Measured: 4 and 8 blocks are equally fast at 8x8 and at
# 12x12.
const FLUSH_COLUMN_BLOCKS = 4

# Number of waiting rows of the Majorana picture after which they are added to its matrix. Measured per sweep at 8x8
# for 32 / 96 / 384 rows: 14.0 / 13.4 / 24.0 ms.
const MAJORANA_PENDING_RANK = 96

###########################################################################################################
# The state

"""
    AbstractGutzwillerParent

The GS of the partons of a [`GutzwillerProjectedState`](@ref): a [`SlaterParent`](@ref), a [`PairedParent`](@ref) or a
[`ParticleHoleParent`](@ref). The three types are defined in the next section. The state names them by this type.
"""
abstract type AbstractGutzwillerParent end

"""
    AbstractGutzwillerSweepStart

The GS at the beginning of a sweep of the direct sampling: a [`GutzwillerSweepStart`](@ref). That type is defined with
the proposal, further down. The state names it by this type.
"""
abstract type AbstractGutzwillerSweepStart end

"""
    GutzwillerProjectedState

A struct representing a Gutzwiller projected Gaussian state (GWGS) of spins 1/2.

Every spin is written with two fermions (partons) on its site, in the interleaved basis `(1↑, 1↓, 2↑, 2↓, ...)`: the
mode `2l-1` is the up and the mode `2l` the down parton of the site `l`. The partons are in a Gaussian state (GS).
The projection keeps the configurations with exactly one parton on every site: an up parton is the spin `0`, a down
parton the spin `1`. The state is not normalized.

The GS is the ground state of a parton Hamiltonian `H_BdG_func(η, 2N)`, or it is given by occupied orbitals alone.
The field `parent` holds it, in one of three forms:
- [`ParticleHoleParent`](@ref) if the Hamiltonian conserves Sz. The amplitudes are determinants, and the samples are
  drawn in the particle-hole picture (a `ParticleHoleSamplingCache`). This is the fast route.
- [`SlaterParent`](@ref) if the Hamiltonian does not conserve Sz and has no pairing, and for bare orbitals.
- [`PairedParent`](@ref) if the Hamiltonian does not conserve Sz and has pairing. The amplitudes are Pfaffians.
The samples of the last two are drawn in the Majorana picture (a `MajoranaSamplingCache`), which takes the same steps
and is slower. A state from bare orbitals has no parameters: `H_BdG_func` is `nothing` and `η` is empty. Use
`FrozenTrialState` to keep the parameters of a state fixed in an optimization.

The samples are drawn from a proposal with four steps (see [`GutzwillerSamplingCache`](@ref)). Four settings switch
the steps. They change how the samples are drawn and never the state:
- `tilt::Bool`: Whether the GS is tilted before the sweep, so that every site holds one parton on average (step 1).
- `peps_field::Bool`: Whether a PEPS that is sampled with the state puts its field into the GS (step 4, see
  [`prepare_sampling!`](@ref) and [`peps_field`](@ref)).
- `partners_per_site::Int`: With how many partners every site forms a pair in the factor `F_k` (step 2). `0` leaves
  the factor out. The default is $(DEFAULT_PARTNERS_PER_SITE): more partners gave less on the flux state of the
  triangular lattice, because pairs that overlap correct the same correlation several times.
- `tilt_update_sites::Int`: On how many undrawn sites the tilt is corrected after every drawn spin (step 3). `0` for
  none. The default is $(DEFAULT_TILT_UPDATE_SITES): with a PEPS it raised the share of effective samples from 30.7 %
  to 40.1 % at 12x12. For the state alone `0` or `1` gives more effective samples per second, because the sweep is
  then several times faster.
A changed `tilt`, `partners_per_site` or `tilt_update_sites` counts from the next sample on: its sweep is built anew,
without the field of a PEPS until [`prepare_sampling!`](@ref) is called again. The same holds for a sample that is drawn
in another order of the sites. A changed `peps_field` counts from the next call of `prepare_sampling!`.

# Fields
- `H_BdG_func::Union{Nothing,Function}`: The function to construct the Hamiltonian of the partons as BdG matrix in the Dirac basis (qp-ordered), as for a `GaussianState`. `nothing` for bare orbitals.
- `η::AbstractVector{<:Number}`: The vector of variational parameters used to construct the Hamiltonian of the partons.
- `N::Int`: The number of sites. The partons have `2N` modes.
- `Nup::Union{Nothing,Int}`: The number of up spins. The amplitude of every other configuration is zero. `nothing` for no restriction.
- `fixed_sz::Bool`: Whether the GS is the lowest state with `Nup` up partons (from a Gaussian state with `target_Sz`) and not the ground state of all sectors.
- `gap_tolerance::Float64`: The smallest gap of the partons, in units of the width of their spectrum. A pairing below this size, in units of the largest entry of the Hamiltonian, counts as no pairing.
- `hamiltonian_derivatives::Vector{Vector{Tuple{Int,Int,ComplexF64}}}`: For every parameter `ηᵢ` the nonzero entries `(row, column, value)` of `∂H_BdG/∂ηᵢ`, for the log-derivatives.
- `parent::AbstractGutzwillerParent`: The GS of the partons, not tilted. It can be set by hand before the first sample; the picture of the sampling follows its kind. A `parent` that is set after a sample or after `prepare_sampling!` is not noticed by the sampling until the next `write!`.
- `tilt::Bool`, `partners_per_site::Int`, `tilt_update_sites::Int`, `peps_field::Bool`: The four settings of the proposal, see above.
- `sweep_start::Union{Nothing,AbstractGutzwillerSweepStart}`: The GS at the beginning of a sweep, for one order of the sites (a [`GutzwillerSweepStart`](@ref)). It is built when it is first needed and discarded by every `write!` (see [`prepare_sampling!`](@ref)). Several threads read it while they draw samples, so it is an atomic field.

"""
mutable struct GutzwillerProjectedState <: AbstractTrialState
    H_BdG_func::Union{Nothing,Function} # Hamiltonian of the partons as BdG matrix (qp-ordered), nothing for bare orbitals
    η::AbstractVector{<:Number} # its parameters
    N::Int # number of sites
    Nup::Union{Nothing,Int} # fixed number of up spins, or nothing
    fixed_sz::Bool # the GS is the lowest state with Nup up partons, not the ground state of all sectors
    gap_tolerance::Float64 # smallest relative gap of the partons, and largest relative pairing that counts as none
    hamiltonian_derivatives::Vector{Vector{Tuple{Int,Int,ComplexF64}}} # nonzero entries of ∂H_BdG/∂ηᵢ
    parent::AbstractGutzwillerParent # the GS of the partons, not tilted
    tilt::Bool # steps of the proposal: tilt before the sweep,
    partners_per_site::Int # partners of every site in the factor F_k,
    tilt_update_sites::Int # sites of the tilt update,
    peps_field::Bool # and the field of a PEPS that is sampled with the state
    @atomic sweep_start::Union{Nothing,AbstractGutzwillerSweepStart} # the GS at the beginning of a sweep, for one order of the sites
end

# The state from its parts. Both public constructors end here, after their own checks: this is the one place that
# checks the settings of the proposal and that calls the constructor of the struct. A new state has no start data of
# a sweep yet.
function _gutzwiller_state(
    H_BdG_func::Union{Nothing,Function},
    η::AbstractVector{<:Number},
    N::Int,
    parent::AbstractGutzwillerParent;
    Nup::Union{Nothing,Integer},
    fixed_sz::Bool,
    gap_tolerance::Real,
    hamiltonian_derivatives::Vector{Vector{Tuple{Int,Int,ComplexF64}}},
    tilt::Bool,
    partners_per_site::Integer,
    tilt_update_sites::Integer,
    peps_field::Bool,
)
    partners_per_site >= 0 || throw(ArgumentError("partners_per_site must not be negative, got $partners_per_site"))
    tilt_update_sites >= 0 || throw(ArgumentError("tilt_update_sites must not be negative, got $tilt_update_sites"))
    return GutzwillerProjectedState(
        H_BdG_func,
        η,
        N,
        Nup,
        fixed_sz,
        gap_tolerance,
        hamiltonian_derivatives,
        parent,
        tilt,
        partners_per_site,
        tilt_update_sites,
        peps_field,
        nothing,
    )
end

"""
    GutzwillerProjectedState(gaussian_state::GaussianState; Nup=nothing, gap_tolerance=$(DEFAULT_GAP_TOLERANCE),
                             tilt=true, partners_per_site=$(DEFAULT_PARTNERS_PER_SITE),
                             tilt_update_sites=$(DEFAULT_TILT_UPDATE_SITES), peps_field=true)

Gutzwiller projection of a Gaussian state of `2N` parton modes in the interleaved basis `(1↑, 1↓, 2↑, 2↓, ...)`.
The state takes over the Hamiltonian of the Gaussian state and a copy of its parameters, which stay variational.

The last four keywords are the settings of the proposal from which the samples are drawn (see
[`GutzwillerProjectedState`](@ref)). They do not change the state.

A Gaussian state without `target_Sz` must have no quasiparticle (`occ_ref == 0`). With pairing the GS of the projected
state is the ground state of the parton Hamiltonian: the smallest energy of a quasiparticle must exceed
`gap_tolerance`, in units of the largest one, and the ground state must have the parity of `N` partons. Without
pairing the GS is the lowest state with `N` partons: the lowest `N` levels of the partons are filled, wherever the
Fermi level of the Hamiltonian lies, and they must be separated from the others by more than `gap_tolerance`, in units
of the width of the spectrum.

A Gaussian state with `target_Sz` hands its Sz sector on: the state has `Nup = N/2 + target_Sz` up spins, and a given
`Nup` must agree with that. Its GS is the lowest state of the parton Hamiltonian with `Nup` up partons. Without
pairing the up partons fill their lowest `Nup` levels and the down partons their lowest `N - Nup` levels, each with a
gap above `gap_tolerance`. So a level at the Fermi energy that an up or a down parton could fill, as on a lattice with
an odd number of sites, is filled as the sector says, also after every `write!`. For this the Hamiltonian must
conserve Sz, and the Gaussian state must have the parity of `N` partons (`parity_sector = N % 2`) and
`target_state = 0`.
"""
function GutzwillerProjectedState(
    gaussian_state::GaussianState;
    Nup::Union{Nothing,Integer}=nothing,
    gap_tolerance::Real=DEFAULT_GAP_TOLERANCE,
    tilt::Bool=true,
    partners_per_site::Integer=DEFAULT_PARTNERS_PER_SITE,
    tilt_update_sites::Integer=DEFAULT_TILT_UPDATE_SITES,
    peps_field::Bool=true,
)
    gap_tolerance >= 0 || throw(ArgumentError("gap_tolerance must not be negative, got $gap_tolerance"))
    iseven(gaussian_state.N) || throw(DimensionMismatch(
        "the Gaussian state needs an up and a down mode per site, got $(gaussian_state.N) modes",
    ))
    N = gaussian_state.N ÷ 2
    isnothing(Nup) || 0 <= Nup <= N || throw(ArgumentError("Nup must lie between 0 and N=$N, got $Nup"))
    fixed_sz = !isnothing(gaussian_state.target_Sz)
    if fixed_sz
        Nup = _sector_up_spins(gaussian_state, N, Nup)
    else
        all(iszero, gaussian_state.occ_ref) || throw(ArgumentError(
            "the Gaussian state must be the ground state of its Hamiltonian (occ_ref == 0)",
        ))
    end

    η = copy(Parameters(gaussian_state))
    hamiltonian_derivatives = _hamiltonian_derivatives(gaussian_state.H_BdG_func, η, N)
    parent = build_parent(gaussian_state.H_BdG_func, η, N, gap_tolerance, hamiltonian_derivatives, Nup, fixed_sz)
    return _gutzwiller_state(
        gaussian_state.H_BdG_func, η, N, parent;
        Nup, fixed_sz, gap_tolerance, hamiltonian_derivatives, tilt, partners_per_site, tilt_update_sites, peps_field,
    )
end

"""
    GutzwillerProjectedState(occupied_orbitals::AbstractMatrix{<:Number}; Nup=nothing, tilt=true,
                             partners_per_site=$(DEFAULT_PARTNERS_PER_SITE),
                             tilt_update_sites=$(DEFAULT_TILT_UPDATE_SITES), peps_field=true)

Gutzwiller projection of the Slater determinant of the columns of `occupied_orbitals`, a `2N × N` matrix in the
interleaved basis `(1↑, 1↓, 2↑, 2↓, ...)`. The orbitals are kept as they are, so the state has no parameters.
A given `Nup` must be a number of up partons that the orbitals can hold: otherwise the state would be zero.
The last four keywords choose the steps of the proposal, as for a state from a Gaussian state.
"""
function GutzwillerProjectedState(
    occupied_orbitals::AbstractMatrix{<:Number};
    Nup::Union{Nothing,Integer}=nothing,
    tilt::Bool=true,
    partners_per_site::Integer=DEFAULT_PARTNERS_PER_SITE,
    tilt_update_sites::Integer=DEFAULT_TILT_UPDATE_SITES,
    peps_field::Bool=true,
)
    N = size(occupied_orbitals, 2)
    N > 0 && size(occupied_orbitals, 1) == 2N || throw(DimensionMismatch(
        "one parton per site needs a 2N × N matrix of occupied orbitals, got size $(size(occupied_orbitals))",
    ))
    isnothing(Nup) || 0 <= Nup <= N || throw(ArgumentError("Nup must lie between 0 and N=$N, got $Nup"))
    singular_values = svdvals(occupied_orbitals)
    rank_tolerance = 2N * eps(Float64) * maximum(singular_values) # a singular value below it is rounding
    minimum(singular_values) > rank_tolerance || throw(ArgumentError(
        "occupied_orbitals must have full column rank",
    ))
    if !isnothing(Nup)
        # The Slater determinant holds at most as many up partons as the rows of the up partons have rank, and at
        # most as many down partons as the rows of the down partons have rank. Outside of this range every amplitude
        # with Nup up spins is zero, and no sample could be drawn.
        most_up = count(>(rank_tolerance), svdvals(occupied_orbitals[1:2:end, :]))
        fewest_up = N - count(>(rank_tolerance), svdvals(occupied_orbitals[2:2:end, :]))
        fewest_up <= Nup <= most_up || throw(ArgumentError(
            "the occupied orbitals hold " * (fewest_up == most_up ? "$most_up" : "between $fewest_up and $most_up") *
            " up partons, but Nup=$Nup: the projected state is zero in this sector",
        ))
    end

    parent = SlaterParent(Matrix{ComplexF64}(occupied_orbitals), zeros(ComplexF64, 2N, 0), Float64[], Float64[])
    return _gutzwiller_state(
        nothing, Float64[], N, parent;
        Nup, fixed_sz=false, gap_tolerance=0.0, hamiltonian_derivatives=Vector{Tuple{Int,Int,ComplexF64}}[],
        tilt, partners_per_site, tilt_update_sites, peps_field,
    )
end

"""
    gutzwiller_project(gaussian_state::GaussianState; Nup=nothing, gap_tolerance=$(DEFAULT_GAP_TOLERANCE),
                       tilt=true, partners_per_site=$(DEFAULT_PARTNERS_PER_SITE),
                       tilt_update_sites=$(DEFAULT_TILT_UPDATE_SITES), peps_field=true)
    gutzwiller_project(occupied_orbitals::AbstractMatrix{<:Number}; Nup=nothing, tilt=true,
                       partners_per_site=$(DEFAULT_PARTNERS_PER_SITE),
                       tilt_update_sites=$(DEFAULT_TILT_UPDATE_SITES), peps_field=true)

Returns the [`GutzwillerProjectedState`](@ref) of a Gaussian state or of occupied orbitals.
"""
gutzwiller_project(parent; kwargs...) = GutzwillerProjectedState(parent; kwargs...)

Parameters(state::GutzwillerProjectedState) = state.η

# a determinant or a Pfaffian of complex matrices is complex in general
Base.eltype(::GutzwillerProjectedState) = ComplexF64

"""
    write!(state::GutzwillerProjectedState, η::AbstractVector{<:Number})

Updates the variational parameters `η` of the state and recomputes its GS. The kind of the GS is chosen anew for the
new parameters (see [`GutzwillerProjectedState`](@ref)). The start data of the sweeps are discarded: the next sample
builds new ones, or [`prepare_sampling!`](@ref) does. A state from bare orbitals has no parameters and stays as it is.

If the new parameters give no valid GS, an error is thrown and the state is left exactly as it was.
"""
function write!(state::GutzwillerProjectedState, η::AbstractVector{<:Number})
    length(η) == length(state.η) || throw(DimensionMismatch(
        "the state has $(length(state.η)) parameters, got $(length(η))",
    ))
    isempty(η) && return state
    # Everything new is computed first. If a line throws (a closed gap, a wrong parity), the state is still the old one.
    if eltype(state.η) <: Real # real parameters stay real, also if the optimizer hands in complex numbers
        tolerance = REAL_PARAMETER_TOLERANCE * max(1.0, norm(η))
        maximum(abs, imag.(η)) <= tolerance || throw(ArgumentError("real parameters received an imaginary part"))
        new_η = Float64.(real.(η))
    else
        new_η = copy(η)
    end
    new_parent = build_parent(
        state.H_BdG_func, new_η, state.N, state.gap_tolerance, state.hamiltonian_derivatives, state.Nup, state.fixed_sz,
    )
    # nothing below can throw: the new values are assigned together
    state.η = new_η
    state.parent = new_parent
    @atomic state.sweep_start = nothing # it belonged to the old parameters
    return state
end

###########################################################################################################
# The GS of the partons (`parent`)

"""
    SlaterParent

The GS of a [`GutzwillerProjectedState`](@ref) without pairing whose Hamiltonian does not conserve Sz: the Slater
determinant of `N` partons in the filled orbitals of a hopping matrix. A GS from bare orbitals has only the occupied
orbitals; its other fields are empty.

# Fields
- `occupied_orbitals::Matrix{ComplexF64}`: The filled orbitals as columns (`2N × N`).
- `unoccupied_orbitals::Matrix{ComplexF64}`: The empty orbitals as columns.
- `occupied_energies::Vector{Float64}`, `unoccupied_energies::Vector{Float64}`: The energies of these orbitals.

"""
struct SlaterParent <: AbstractGutzwillerParent
    occupied_orbitals::Matrix{ComplexF64}
    unoccupied_orbitals::Matrix{ComplexF64}
    occupied_energies::Vector{Float64}
    unoccupied_energies::Vector{Float64}
end

"""
    PairedParent

The GS of a [`GutzwillerProjectedState`](@ref) with pairing whose Hamiltonian does not conserve Sz: the ground state of
a BdG Hamiltonian `H = 1/2 Ψ† H_BdG Ψ` with `Ψ = (f_1, ..., f_2N, f†_1, ..., f†_2N)`. An eigenvector `(u, v)` of `H_BdG`
with the energy `E > 0` gives the operator `Σ_m (u[m] f†_m + v[m] f_m)`, which creates a quasiparticle with this energy.
The GS has no quasiparticle and no fixed number of partons.

# Fields
- `quasiparticles::Matrix{ComplexF64}`: The eigenvectors `(u, v)` with `E > 0` as columns (`4N × 2N`).
- `energies::Vector{Float64}`: Their energies.
- `amplitude_cache::GaussianAmplitudeCache`: The matrices for the amplitudes of the GS, as for a `GaussianState`.

"""
struct PairedParent <: AbstractGutzwillerParent
    quasiparticles::Matrix{ComplexF64}
    energies::Vector{Float64}
    amplitude_cache::GaussianAmplitudeCache
end

"""
    ParticleHoleDerivatives

The derivatives `∂H_BdG/∂ηᵢ` of the parton Hamiltonian after the particle-hole map of a [`ParticleHoleParent`](@ref),
as a list of their nonzero entries. Entries of `∂H_BdG/∂ηᵢ` that change Sz have no counterpart after the map. They are
left out: they do not change an amplitude at a fixed number of up spins.

# Fields
- `dH_ptr::Vector{Int}`: The entries of the parameter `i` are those with the indices `dH_ptr[i]:dH_ptr[i+1]-1`.
- `dH_rows::Vector{Int}`, `dH_cols::Vector{Int}`, `dH_vals::Vector{ComplexF64}`: Every entry adds its value to the entry `[row, column]` of the derivative of the mapped Hamiltonian.

"""
struct ParticleHoleDerivatives
    dH_ptr::Vector{Int}
    dH_rows::Vector{Int}
    dH_cols::Vector{Int}
    dH_vals::Vector{ComplexF64}
end

"""
    ParticleHoleParent{T}

The GS of a [`GutzwillerProjectedState`](@ref) whose Hamiltonian conserves Sz, with or without pairing between up and
down partons, real (`T = Float64`) or complex (`T = ComplexF64`). It is kept in the particle-hole picture: the map
`d_l = f†_{l↓}` of the down partons turns it into a Slater determinant of `M` particles in the `2N` modes
`2l-1 = (l, ↑)` and `2l = (l, d)`. Spin up on the site `l` means that both modes of the site are full, spin down that
both are empty, so every configuration with a nonzero amplitude has `M / 2` up spins. Its amplitude is the determinant
of the rows of the up sites of the occupied orbitals. Two rows are moved together when a spin flips, so no sign of the
partons appears.

The mapped Hamiltonian is `[T↑↑ D↑↓; D↑↓† -T↓↓ᵀ]` with the hopping `T` and the pairing `D` of the parton Hamiltonian.
Without pairing the lowest `N` levels of the partons are filled, as for a [`SlaterParent`](@ref): the Fermi level `μ`
is then subtracted before the map.

# Fields
- `N::Int`: The number of sites.
- `M::Int`: The number of particles after the map.
- `occupied_orbitals::Matrix{T}`, `unoccupied_orbitals::Matrix{T}`: The orbitals of the mapped Hamiltonian as columns.
- `occupied_energies::Vector{Float64}`, `unoccupied_energies::Vector{Float64}`: Their energies.
- `unoccupied_adjoint::Matrix{T}`: The adjoint of `unoccupied_orbitals`, for the log-derivatives.
- `derivatives::ParticleHoleDerivatives`: The derivatives of the mapped Hamiltonian.

"""
struct ParticleHoleParent{T} <: AbstractGutzwillerParent
    N::Int
    M::Int
    occupied_orbitals::Matrix{T}
    unoccupied_orbitals::Matrix{T}
    occupied_energies::Vector{Float64}
    unoccupied_energies::Vector{Float64}
    unoccupied_adjoint::Matrix{T}
    derivatives::ParticleHoleDerivatives
end

# The number of up spins of the Sz sector of a Gaussian state with `target_Sz`, after the checks that its sector can
# be handed on to the projected state. `Nup` is the number the caller asked for, or nothing.
function _sector_up_spins(gaussian_state::GaussianState, N::Int, Nup::Union{Nothing,Integer})
    target_Sz = gaussian_state.target_Sz
    gaussian_state.n_flavours == 2 || throw(ArgumentError(
        "a Gaussian state with target_Sz needs an up and a down parton per site, got n_flavours=$(gaussian_state.n_flavours)",
    ))
    gaussian_state.target_state == 0 || throw(ArgumentError(
        "only the lowest state of an Sz sector can be projected, got target_state=$(gaussian_state.target_state)",
    ))
    gaussian_state.parity_sector == mod(N, 2) || throw(ArgumentError(
        "the Gaussian state has the parity $(gaussian_state.parity_sector), but $N partons have the parity $(mod(N, 2)): " *
        "its Gutzwiller projection is zero. Build it with parity_sector=$(mod(N, 2))",
    ))
    up_spins = N / 2 + target_Sz
    isapprox(up_spins, round(up_spins); atol=SECTOR_ROUNDING_TOLERANCE) && 0 < round(Int, up_spins) < N || throw(ArgumentError(
        "target_Sz=$target_Sz gives $up_spins up spins on $N sites: it must be a whole number between 1 and $(N - 1)",
    ))
    up_spins = round(Int, up_spins)
    isnothing(Nup) || Nup == up_spins || throw(ArgumentError(
        "Nup=$Nup does not agree with target_Sz=$target_Sz of the Gaussian state, which means $up_spins up spins",
    ))
    return up_spins
end

# The GS of the parton Hamiltonian with the parameters `η`. If the Hamiltonian conserves Sz, the GS is taken in the
# particle-hole picture. Otherwise it is a Slater determinant if the pairing block is zero, and a state with pairing if
# not. With `fixed_sz` it is the lowest state with `Nup` up partons, which needs a Hamiltonian that conserves Sz.
function build_parent(
    H_BdG_func::Function,
    η::AbstractVector{<:Number},
    N::Int,
    gap_tolerance::Real,
    hamiltonian_derivatives::Vector{Vector{Tuple{Int,Int,ComplexF64}}},
    Nup::Union{Nothing,Integer},
    fixed_sz::Bool,
)
    n_modes = 2N
    H_BdG = Matrix(H_BdG_func(η, n_modes))
    size(H_BdG) == (2n_modes, 2n_modes) || throw(DimensionMismatch(
        "the BdG Hamiltonian of $n_modes parton modes must have size $(2n_modes) × $(2n_modes), got $(size(H_BdG))",
    ))
    mapped_hamiltonian, sz_defect, has_pairing = _particle_hole_hamiltonian(H_BdG, N, gap_tolerance)
    if sz_defect <= SZ_CONSERVATION_TOLERANCE * max(_largest_entry(H_BdG), 1.0)
        return _particle_hole_parent(H_BdG, mapped_hamiltonian, has_pairing, N, gap_tolerance, hamiltonian_derivatives, Nup, fixed_sz)
    end
    fixed_sz && throw(ArgumentError(
        "the parton Hamiltonian does not conserve Sz, so the Sz sector of the Gaussian state (target_Sz) cannot be kept",
    ))
    return has_pairing ? _paired_parent(H_BdG, N, gap_tolerance) : _slater_parent(H_BdG[1:n_modes, 1:n_modes], N, gap_tolerance)
end

# The GS as Slater determinant of the hopping matrix of the partons: its lowest N levels are filled.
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

# The GS as ground state of the BdG Hamiltonian of the partons: no quasiparticle is there.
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
    # Only configurations with N partons survive the projection, so the GS needs their parity.
    parity = getParity(_covariance_matrix(conj(quasiparticles)))
    parity == mod(N, 2) || throw(ArgumentError(
        "the ground state of the parton Hamiltonian has the parity $parity, but $N partons have the parity $(mod(N, 2)): " *
        "its Gutzwiller projection is zero",
    ))
    amplitude_cache = build_amplitude_cache(Hermitian(H_BdG), parity, zeros(Int, n_modes))
    return PairedParent(quasiparticles, Float64.(energies), amplitude_cache)
end

_largest_entry(A) = isempty(A) ? 0.0 : maximum(abs, A)

# The Hamiltonian after the particle-hole map of the down partons, from the BdG matrix `H = [T D; D† -Tᵀ]` of the
# partons with the hopping block T and the pairing block D. Returns it with the largest entry of the BdG matrix that
# changes Sz and with whether there is pairing: a pairing below `gap_tolerance`, in units of the largest entry of the
# BdG matrix, counts as none. The mapped matrix is real only if no entry of `H` has an imaginary part at all.
function _particle_hole_hamiltonian(H::AbstractMatrix, N::Int, gap_tolerance::Real)
    n_modes = 2N
    hopping = H[1:n_modes, 1:n_modes]
    pairing = H[1:n_modes, n_modes+1:2n_modes]
    up = 1:2:n_modes
    down = 2:2:n_modes
    sz_defect = max(_largest_entry(hopping[up, down]), _largest_entry(hopping[down, up]), _largest_entry(pairing[up, up]), _largest_entry(pairing[down, down]))
    has_pairing = _largest_entry(pairing) > gap_tolerance * max(_largest_entry(H), 1.0)
    element_type = eltype(H) <: Real ? Float64 : (_largest_entry(imag(H)) == 0 ? Float64 : ComplexF64)
    mapped_hamiltonian = zeros(element_type, n_modes, n_modes)
    for k in 1:N, l in 1:N
        mapped_hamiltonian[2k-1, 2l-1] = element_type <: Real ? real(hopping[2k-1, 2l-1]) : hopping[2k-1, 2l-1]
        mapped_hamiltonian[2k, 2l] = -(element_type <: Real ? real(hopping[2l, 2k]) : hopping[2l, 2k])   # -transpose(T↓↓)
        Δ = pairing[2k-1, 2l]   # the pair amplitude between the up parton of k and the down parton of l
        mapped_hamiltonian[2k-1, 2l] = element_type <: Real ? real(Δ) : Δ
        mapped_hamiltonian[2l, 2k-1] = element_type <: Real ? real(Δ) : conj(Δ)
    end
    return mapped_hamiltonian, sz_defect, has_pairing
end

# The Fermi level in the gap above the lowest `filled` of the `levels` (sorted), for the partons called `name`.
function _sector_fermi_level(levels::Vector{Float64}, filled::Int, spectral_width::Real, gap_tolerance::Real, name::String)
    relative_gap = (levels[filled+1] - levels[filled]) / spectral_width
    relative_gap > gap_tolerance || throw(ArgumentError(
        "the relative gap $relative_gap between the filled and the empty levels of the $name partons does not " *
        "exceed gap_tolerance=$gap_tolerance",
    ))
    return (levels[filled] + levels[filled+1]) / 2
end

# The GS in the particle-hole picture, for a parton Hamiltonian that conserves Sz. `H_BdG` is its BdG matrix.
# `mapped_hamiltonian` is the Hamiltonian after the particle-hole map and `has_pairing` says whether it has pairing,
# both from `_particle_hole_hamiltonian`. `mapped_hamiltonian` is overwritten.
function _particle_hole_parent(
    H_BdG::AbstractMatrix,
    mapped_hamiltonian::Matrix,
    has_pairing::Bool,
    N::Int,
    gap_tolerance::Real,
    hamiltonian_derivatives::Vector{Vector{Tuple{Int,Int,ComplexF64}}},
    Nup::Union{Nothing,Integer},
    fixed_sz::Bool,
)
    μ_up = 0.0
    μ_down = 0.0
    if !has_pairing && fixed_sz   # the up partons fill their lowest Nup levels, the down partons their lowest N - Nup
        up_levels = eigvals(Hermitian(Matrix(H_BdG[1:2:2N, 1:2:2N])))
        down_levels = eigvals(Hermitian(Matrix(H_BdG[2:2:2N, 2:2:2N])))
        spectral_width = max(last(up_levels), last(down_levels)) - min(first(up_levels), first(down_levels))
        spectral_width > 0 || throw(ArgumentError("all levels of the parton Hamiltonian have the same energy"))
        μ_up = _sector_fermi_level(up_levels, Nup, spectral_width, gap_tolerance, "up")
        μ_down = _sector_fermi_level(down_levels, N - Nup, spectral_width, gap_tolerance, "down")
    elseif !has_pairing   # as a SlaterParent: the lowest N levels of the hopping matrix are filled, so μ lies in their gap
        levels = eigvals(Hermitian(Matrix(H_BdG[1:2N, 1:2N])))
        spectral_width = last(levels) - first(levels)
        spectral_width > 0 || throw(ArgumentError("all levels of the parton Hamiltonian have the same energy"))
        relative_fermi_gap = (levels[N+1] - levels[N]) / spectral_width
        relative_fermi_gap > gap_tolerance || throw(ArgumentError(
            "the relative gap $relative_fermi_gap between the filled and the empty levels of the partons does not " *
            "exceed gap_tolerance=$gap_tolerance",
        ))
        μ = (levels[N] + levels[N+1]) / 2
        # A Hamiltonian with particle-hole symmetry has its Fermi level at zero. Rounding must not shift it.
        abs(μ) <= _ZERO_FERMI_LEVEL * spectral_width && (μ = 0.0)
        μ_up = μ
        μ_down = μ
    end
    if !has_pairing
        for site in 1:N
            mapped_hamiltonian[2site-1, 2site-1] -= μ_up
            mapped_hamiltonian[2site, 2site] += μ_down
        end
        # a pairing below the tolerance counts as none
        mapped_hamiltonian[2:2:end, 1:2:end] .= 0
        mapped_hamiltonian[1:2:end, 2:2:end] .= 0
    end
    energies, orbitals = eigen(Hermitian(mapped_hamiltonian))
    # after the particle-hole map a state with Nup up spins has 2 Nup particles
    M = fixed_sz ? 2Nup : count(<(0), energies)
    if has_pairing && fixed_sz   # the lowest state of the sector: the lowest M levels, whatever their sign
        relative_gap = (energies[M+1] - energies[M]) / (last(energies) - first(energies))
        relative_gap > gap_tolerance || throw(ArgumentError(
            "the relative gap $relative_gap between the filled and the empty levels of the partons with $Nup up spins " *
            "does not exceed gap_tolerance=$gap_tolerance",
        ))
    elseif has_pairing
        relative_gap = minimum(abs, energies) / maximum(abs, energies)
        relative_gap > gap_tolerance || throw(ArgumentError(
            "the relative energy $relative_gap of the lowest quasiparticle of the partons does not exceed " *
            "gap_tolerance=$gap_tolerance",
        ))
    end
    iseven(M) || throw(ArgumentError(
        "the ground state of the parton Hamiltonian has $M particles after the particle-hole map, an odd number: " *
        "its Gutzwiller projection is zero",
    ))
    isnothing(Nup) || 2Nup == M || throw(ArgumentError(
        "the ground state of the parton Hamiltonian has $(M ÷ 2) up spins after the projection, but Nup=$Nup: " *
        "the projected state is zero in this sector",
    ))
    return ParticleHoleParent(N, M, orbitals[:, 1:M], orbitals[:, M+1:end], energies[1:M], energies[M+1:end],
        Matrix(adjoint(orbitals[:, M+1:end])), ParticleHoleDerivatives(hamiltonian_derivatives, N))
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

# The entries (row, column, value) of ∂H_BdG/∂ηᵢ as entries of the derivative of the mapped Hamiltonian. T and D are
# the hopping and the pairing block of the BdG matrix, as in `_particle_hole_hamiltonian`.
function ParticleHoleDerivatives(hamiltonian_derivatives::Vector{Vector{Tuple{Int,Int,ComplexF64}}}, N::Int)
    n_modes = 2N
    dH_ptr = [1]
    dH_rows = Int[]
    dH_cols = Int[]
    dH_vals = ComplexF64[]
    for entries in hamiltonian_derivatives
        for (row, column, value) in entries
            if row <= n_modes && column <= n_modes                       # hopping block T
                if isodd(row) && isodd(column)
                    push!(dH_rows, row)
                    push!(dH_cols, column)
                    push!(dH_vals, value)
                # -transpose(dT↓↓)
                elseif iseven(row) && iseven(column)
                    push!(dH_rows, column)
                    push!(dH_cols, row)
                    push!(dH_vals, -value)
                end                                    # hopping between an up and a down parton changes Sz: left out
            elseif row <= n_modes && column > n_modes                    # pairing block D, entry D[row, column - n_modes]
                pairing_column = column - n_modes
                # between an up and a down parton
                if isodd(row) && iseven(pairing_column)
                    push!(dH_rows, row)
                    push!(dH_cols, pairing_column)
                    push!(dH_vals, value)
                end                                    # between a down and an up parton: the antisymmetric partner, counted once.
                                                       # Pairing of equal spins changes Sz: left out
            elseif row > n_modes && column <= n_modes                    # block D†: (D†)[row - n_modes, column] = conj(D[column, row - n_modes])
                pairing_row = row - n_modes
                if iseven(pairing_row) && isodd(column)
                    push!(dH_rows, pairing_row)
                    push!(dH_cols, column)
                    push!(dH_vals, value)
                end
            end                                        # block -Tᵀ: contains nothing new
        end
        push!(dH_ptr, length(dH_rows) + 1)
    end
    return ParticleHoleDerivatives(dH_ptr, dH_rows, dH_cols, dH_vals)
end

###########################################################################################################
# Amplitudes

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

With the ordering `|σ_1 ... σ_N⟩ = f†_{1σ_1} f†_{2σ_2} ... f†_{Nσ_N} |0⟩` of the partons, the amplitude of a
[`SlaterParent`](@ref) is the determinant of the rows of its occupied orbitals that belong to the partons of the
configuration. For a [`PairedParent`](@ref) it is the Pfaffian amplitude of the GS, as for a `GaussianState`. For a
[`ParticleHoleParent`](@ref) it is the determinant of the particle-hole picture, which differs from these by one phase
that is common to all configurations.
"""
function get_amplitude(state::GutzwillerProjectedState, configuration::AbstractVector{<:Integer})
    modes = _parton_modes(state, configuration)
    isnothing(state.Nup) || count(iszero, configuration) == state.Nup || return zero(ComplexF64)
    state.parent isa ParticleHoleParent && return ComplexF64(_amplitude(state.parent, configuration))
    return _amplitude(state.parent, modes)
end

# amplitude of the GS on the configuration of its 2N modes in which exactly `modes` hold a parton
_amplitude(parent::SlaterParent, modes::Vector{Int}) = ComplexF64(det(view(parent.occupied_orbitals, modes, :)))
_amplitude(parent::PairedParent, modes::Vector{Int}) = _amplitude(parent.amplitude_cache, modes)
# the same from an amplitude cache of the GS, whatever its reference configuration is
function _amplitude(cache::GaussianAmplitudeCache, modes::Vector{Int})
    occupations = zeros(Int, length(cache.reference))
    occupations[modes] .= 1
    return ComplexF64(get_amplitude(cache, occupations))
end

# the rows of a spin configuration in the occupied orbitals: both modes of every up site (spin 0), in rising order
_particle_hole_rows(configuration) =
    [row for (site, spin) in enumerate(configuration) if spin == 0 for row in (2site - 1, 2site)]

function _amplitude(parent::ParticleHoleParent, configuration::AbstractVector{<:Integer})
    up_rows = _particle_hole_rows(configuration)
    return length(up_rows) == parent.M ? det(parent.occupied_orbitals[up_rows, :]) : zero(eltype(parent.occupied_orbitals))
end

"""
    get_prob(state::GutzwillerProjectedState, configuration::AbstractVector{<:Integer})

Returns the weight `|amplitude|^2` of the spin configuration `configuration` of all sites. It is not normalized.

There is no method for a part of the sites (the `occ_dict` of other trial states): the probability of the spins of a
part of the sites has no closed form. The direct sampling uses an estimate of it, see
[`GutzwillerSamplingCache`](@ref).
"""
get_prob(state::GutzwillerProjectedState, configuration::AbstractVector{<:Integer}) =
    abs2(get_amplitude(state, configuration))

"""
    ParticleHoleAmplitudeCache(parent::ParticleHoleParent, configuration)

The amplitude of the spin configuration `configuration` (one entry per site, `0` for up and `1` for down) of a
[`ParticleHoleParent`](@ref), with what is needed for the amplitudes of the configurations close to it: one LU
factorization of the `M × M` matrix `A` of the rows of the up sites, and `ratios = Φ[down rows, :] A⁻¹`.

`get_amplitude(amplitudes, other_configuration)` returns the amplitude of another configuration. If it differs from
`configuration` by `k` exchanges of an up and a down spin, the ratio of the two amplitudes is a determinant of size
`2k` of entries of `ratios`.

# Fields
- `configuration::Vector{Int}`: The spin configuration of the sample.
- `up_position::Vector{Int}`: For every site the position `p` of its two rows among those of the up sites (columns `2p-1`, `2p` of `ratios`), `0` for a down site.
- `down_position::Vector{Int}`: For every site the position `q` of its two rows among those of the down sites (rows `2q-1`, `2q` of `ratios`), `0` for an up site.
- `up_rows::Vector{Int}`: The rows of the up sites in the occupied orbitals.
- `factorization::LU{T,Matrix{T},Vector{Int}}`: The LU factorization of `A`.
- `ratios::Matrix{T}`: The matrix `Φ[down rows, :] A⁻¹` (`(2N - M) × M`).
- `amplitude::T`: The amplitude of the sample, `det(A)`.

"""
mutable struct ParticleHoleAmplitudeCache{T}
    configuration::Vector{Int}
    up_position::Vector{Int}    # site -> position of its two rows among those of the up sites, 0 for a down site
    down_position::Vector{Int}  # site -> position of its two rows among those of the down sites, 0 for an up site
    up_rows::Vector{Int}        # rows of the up sites
    factorization::LU{T,Matrix{T},Vector{Int}}
    ratios::Matrix{T}           # (2N - M) × M
    amplitude::T
end

function ParticleHoleAmplitudeCache(parent::ParticleHoleParent{T}, configuration::AbstractVector{<:Integer}) where {T}
    N = parent.N
    up_position = zeros(Int, N)
    down_position = zeros(Int, N)
    n_up = 0
    n_down = 0
    for site in 1:N
        if configuration[site] == 0
            n_up += 1
            up_position[site] = n_up
        else
            n_down += 1
            down_position[site] = n_down
        end
    end
    up_rows, factorization = _up_rows_factorization(parent, configuration)
    down_rows = [row for (site, spin) in enumerate(configuration) if spin != 0 for row in (2site - 1, 2site)]
    ratios = parent.occupied_orbitals[down_rows, :]
    rdiv!(ratios, factorization)      # ratios = Φ[down rows, :] / A
    amplitude = det(factorization)
    return ParticleHoleAmplitudeCache{T}(
        collect(Int, configuration), up_position, down_position, up_rows, factorization, ratios, amplitude,
    )
end

# The rows of the up sites of a spin configuration in the occupied orbitals, and the LU factorization of the matrix
# `A` of these rows. The amplitude is its determinant. The amplitude cache and the log-derivatives both start from it;
# the log-derivatives need nothing else of the cache.
function _up_rows_factorization(parent::ParticleHoleParent, configuration::AbstractVector{<:Integer})
    up_rows = _particle_hole_rows(configuration)
    length(up_rows) == parent.M || throw(ArgumentError(
        "the configuration has $(length(up_rows) ÷ 2) up spins, the state $(parent.M ÷ 2)",
    ))
    return up_rows, lu!(parent.occupied_orbitals[up_rows, :]; check=false)
end

# The ratio amplitude(other_configuration) / amplitude(sample): one pass over the sites, then a determinant of size
# 2k for k exchanges of an up and a down spin.
function _amplitude_ratio(amplitudes::ParticleHoleAmplitudeCache{T}, other_configuration) where {T}
    now_down = Int[] # the sites that are up in the sample and down in the other configuration
    now_up = Int[]   # the sites that are down in the sample and up in the other configuration
    @inbounds for site in eachindex(amplitudes.configuration)
        spin, other_spin = amplitudes.configuration[site], other_configuration[site]
        spin == other_spin && continue
        spin == 0 ? push!(now_down, site) : push!(now_up, site)
    end
    length(now_down) == length(now_up) || return zero(T)
    n_exchanges = length(now_down)
    n_exchanges == 0 && return one(T)
    ratios = amplitudes.ratios
    if n_exchanges == 1
        row = 2amplitudes.down_position[now_up[1]]
        column = 2amplitudes.up_position[now_down[1]]
        return ratios[row-1, column-1] * ratios[row, column] - ratios[row-1, column] * ratios[row, column-1]
    end
    rows = [row for site in now_up for row in (2amplitudes.down_position[site] - 1, 2amplitudes.down_position[site])]
    columns = [column for site in now_down for column in (2amplitudes.up_position[site] - 1, 2amplitudes.up_position[site])]
    return det(ratios[rows, columns])
end

get_amplitude(amplitudes::ParticleHoleAmplitudeCache, configuration::AbstractVector{<:Integer}) =
    ComplexF64(amplitudes.amplitude * _amplitude_ratio(amplitudes, configuration))

"""
    PairedParentAmplitudes

The amplitudes of a state with a [`PairedParent`](@ref) for the spin configurations close to a sample: the amplitude
cache of the GS with the sample as its reference configuration (see `change_reference`). A configuration that differs
from the sample on `k` sites then needs a Pfaffian of `2k` modes, and not one of all the modes on which it differs
from the fixed reference of the GS (about `N` of them). `get_amplitude(amplitudes, configuration)` returns what
`get_amplitude(state, configuration)` returns.

# Fields
- `state::GutzwillerProjectedState`: The state. Only its number of sites and of up spins are read.
- `cache::GaussianAmplitudeCache`: The amplitudes of the GS relative to the sample.

"""
struct PairedParentAmplitudes
    state::GutzwillerProjectedState   # only read: the number of sites and of up spins
    cache::GaussianAmplitudeCache     # the amplitudes of the GS relative to the sample
end

function get_amplitude(amplitudes::PairedParentAmplitudes, configuration::AbstractVector{<:Integer})
    state = amplitudes.state
    modes = _parton_modes(state, configuration)
    isnothing(state.Nup) || count(iszero, configuration) == state.Nup || return zero(ComplexF64)
    return _amplitude(amplitudes.cache, modes)
end

"""
    trial_amplitude_cache(state::GutzwillerProjectedState, sample)

Returns an object `amplitudes` for which `get_amplitude(amplitudes, configuration)` gives the amplitudes of the
configurations close to `sample` from one factorization: a [`ParticleHoleAmplitudeCache`](@ref) (the rows of the up
sites) for a [`ParticleHoleParent`](@ref), a [`PairedParentAmplitudes`](@ref) (the modes on which the sample differs
from the reference of the GS) for a [`PairedParent`](@ref).

A [`SlaterParent`](@ref) has no such cache, and with a [`PairedParent`](@ref) a sample that is no spin configuration of
the state gets none: the state itself is returned, and `get_amplitude(state, configuration)` computes every amplitude
anew or says what is wrong. With a [`ParticleHoleParent`](@ref) such a sample throws an error here.
"""
function trial_amplitude_cache(state::GutzwillerProjectedState, sample)
    parent = state.parent
    parent isa ParticleHoleParent && return ParticleHoleAmplitudeCache(parent, collect(Int, vec(sample)))
    if parent isa PairedParent && length(sample) == state.N && all(spin -> spin == 0 || spin == 1, sample)
        occupations = zeros(Int, 2state.N)
        occupations[_parton_modes(state, sample)] .= 1
        return PairedParentAmplitudes(state, change_reference(parent.amplitude_cache, occupations))
    end
    return state
end

###########################################################################################################
# Log-derivatives

"""
    gutzwiller_log_gradient(state::GutzwillerProjectedState, configuration::AbstractArray{<:Integer})

Returns the log-derivatives `∂ log(amplitude) / ∂ηᵢ` of the amplitude of the spin configuration `configuration` with
respect to the parameters of the state.

A change `dH_BdG` of the parton Hamiltonian changes the log of the amplitude by `tr(Y dH_BdG)` in first order, with
a matrix `Y` that depends on the GS and on the configuration (see `_gradient_weights`). The trace is taken over the
nonzero entries of `∂H_BdG/∂ηᵢ`. The common phase and the norm of the GS are arbitrary and fixed such that the change
of the GS has no overlap with the GS; differences of log-amplitudes do not depend on this.
"""
function gutzwiller_log_gradient(state::GutzwillerProjectedState, configuration::AbstractArray{<:Integer})
    isempty(state.η) && return ComplexF64[]
    modes = _parton_modes(state, configuration)
    isnothing(state.Nup) || count(iszero, configuration) == state.Nup || throw(ArgumentError(
        "the configuration has $(count(iszero, configuration)) up spins, the state $(state.Nup)",
    ))
    if state.parent isa ParticleHoleParent
        # the factorization alone: the matrix of the amplitude cache for the configurations close by is not needed here
        return _log_gradient(state.parent, _up_rows_factorization(state.parent, vec(configuration))...)
    end
    state.parent isa PairedParent && return _log_gradient(state.parent, modes, state.hamiltonian_derivatives)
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
    w_k = (u_k, v_k) of H_BdG, and |ψ⟩ the GS. The change dH = 1/2 Ψ† dH_BdG Ψ of the Hamiltonian creates two
    quasiparticles on the GS, with the weights C[k, l] = w_k† dH_BdG (conj(v_l), conj(u_l)). Such a state lies
    E_k + E_l above the GS, so in first order

        |dψ⟩ = -Σ_{k<l} C[k, l] / (E_k + E_l) a†_k a†_l |ψ⟩,

    and d log(amplitude) = ⟨S|dψ⟩ / ⟨S|ψ⟩ for the configuration S of the partons. This needs

        c[k, l] = ⟨S| a†_k a†_l |ψ⟩ / ⟨S|ψ⟩.

    It follows from three facts about t[i, j] = ⟨S| Ψ_i Ψ_j |ψ⟩ / ⟨S|ψ⟩:
    1. t vanishes on the right for the operators that give zero on |ψ⟩: the columns of R = conj(W), W = (w_1, ...).
    2. t vanishes on the left for the operators that give zero on ⟨S|: f_m for a mode with a parton (the entry m of
       Ψ) and f†_m for a mode without one (the entry 2N + m). These entries are `selected`, the others `others`.
    3. t[i, j] + t[j, i] is the anticommutator of Ψ_i and Ψ_j: 1 for a pair f_m, f†_m and 0 otherwise.
    With X = (v; u) for the operators a†_l this gives c = W[selected, :]ᵀ (X[selected, :] - R[selected, :] R[others, :]⁻¹ X[others, :]).
    Collecting the terms, d log(amplitude) = tr(Y dH_BdG) with Y = conj(X) weights W† / -2 and the weights below.

    Y is 4N × 4N, and the derivatives meet only a few of its entries. So it is not formed: the function returns the
    two factors `left` and `right` (2N rows each) with Y[i, j] = Σ_k left[k, i] right[k, j] / -2.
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
    return permutedims(swap_halves(conj(W))), weights * adjoint(W)
end

# The log-derivatives with pairing: tr(Y ∂H_BdG/∂ηᵢ) over the nonzero entries (row, column, value) of every derivative.
# Each needed entry Y[column, row] is one product of a column of `left` with a column of `right` (see
# _gradient_weights). Measured against the full Y at 12x12: 107 ms in place of 194 ms per sample.
function _log_gradient(parent::PairedParent, modes::Vector{Int}, hamiltonian_derivatives::Vector{Vector{Tuple{Int,Int,ComplexF64}}})
    left, right = _gradient_weights(parent, modes)
    n_rows = size(left, 2)
    gradient = zeros(ComplexF64, length(hamiltonian_derivatives))
    @inbounds for (i, dH) in enumerate(hamiltonian_derivatives)
        total = zero(ComplexF64)
        for (row, column, value) in dH
            max(row, column) <= n_rows || continue
            entry = zero(ComplexF64)
            @simd for k in axes(left, 1)
                entry += left[k, column] * right[k, row]
            end
            total += entry * value
        end
        gradient[i] = total / -2
    end
    return gradient
end

# The log-derivatives ∂ log(amplitude) / ∂ηᵢ of a sample, from the rows `up_rows` of its up sites and their
# factorization (see _up_rows_factorization). A change dh of the mapped Hamiltonian mixes the empty orbitals Ψ into the
# occupied orbitals Φ in first order, and d log(amplitude) = tr(Y dh) with Y = Φ S' Ψ†,
# S'[f, e] = (A⁻¹ Ψ[up rows, :])[f, e] / (ε_f - ε_e). `response` holds S'. Only the entries of Y that meet a nonzero
# entry of a derivative are formed.
function _log_gradient(parent::ParticleHoleParent{T}, up_rows::Vector{Int}, factorization::LU{T}) where {T}
    response = parent.unoccupied_orbitals[up_rows, :]
    ldiv!(factorization, response)   # A⁻¹ Ψ[up rows, :]
    @inbounds for e in axes(response, 2), f in axes(response, 1)
        response[f, e] /= (parent.occupied_energies[f] - parent.unoccupied_energies[e])
    end
    Pt = transpose(response) * transpose(parent.occupied_orbitals)            # transpose(Φ S')
    return _contract_derivatives(Pt, parent.unoccupied_adjoint, parent.derivatives)
end
function _contract_derivatives(Pt::Matrix{T}, unoccupied_adjoint::Matrix{T}, derivatives::ParticleHoleDerivatives) where {T}
    gradient = zeros(ComplexF64, length(derivatives.dH_ptr) - 1)
    n_empty = size(Pt, 1)
    @inbounds for i in eachindex(gradient)
        total = zero(ComplexF64)
        for index in derivatives.dH_ptr[i]:derivatives.dH_ptr[i+1]-1
            row = derivatives.dH_rows[index]
            column = derivatives.dH_cols[index]
            weight = zero(T)
            @simd for e in 1:n_empty
                weight += Pt[e, column] * unoccupied_adjoint[e, row]
            end
            total += weight * derivatives.dH_vals[index]
        end
        gradient[i] = total
    end
    return gradient
end

"""
    get_Ok(state::GutzwillerProjectedState, S::Matrix{Int64}, Ok)

Writes the log-derivatives of the amplitude of the sample `S` with respect to the parameters of the state into the
last entries of `Ok` (see [`gutzwiller_log_gradient`](@ref)) and returns `Ok`.

A real `Ok` (a real PEPS) takes the real parts. This needs log-derivatives that are real up to rounding
(`REAL_GRADIENT_TOLERANCE`); otherwise an error says that a complex PEPS is needed. A GS with a real Hamiltonian in
the particle-hole picture (`ParticleHoleParent{Float64}`) is not tested: if a parameter has an imaginary derivative of
the Hamiltonian there (a parameter on an imaginary hopping that stands at exactly zero), its log-derivative is lost.
"""
function get_Ok(state::GutzwillerProjectedState, S::Matrix{Int64}, Ok)
    gradient = gutzwiller_log_gradient(state, S)
    if eltype(Ok) <: Real && !(state.parent isa ParticleHoleParent{Float64})
        # A real Ok (a real PEPS) can hold the log-derivatives only if they are real. For these kinds of GS they are
        # computed with complex numbers, so they are real up to rounding at best. Imaginary parts that are exactly
        # zero pass in any case.
        largest_imaginary = _largest_entry(imag.(gradient))
        tolerance = REAL_GRADIENT_TOLERANCE * max(1.0, _largest_entry(gradient))
        largest_imaginary == 0 || largest_imaginary <= tolerance || throw(ArgumentError(
            "the log-derivatives of the state are complex (largest imaginary part $largest_imaginary): " *
            "they do not fit into a real gradient, a complex PEPS is needed",
        ))
    end
    # the log-derivatives of a real state with real parameters are real: a real Ok takes their real part
    Ok[end-length(gradient)+1:end] .= eltype(Ok) <: Real ? real.(gradient) : gradient
    return Ok
end

###########################################################################################################
# Proposal: shared steps

"""
    GutzwillerPicture

The picture in which the proposal of the direct sampling is computed: [`ParticleHolePicture`](@ref) or
[`MajoranaPicture`](@ref). The kind of the GS picks one of them (`_picture`). The functions that build the start data
of a sweep have one method per picture.
"""
abstract type GutzwillerPicture end

"""
    ParticleHolePicture

The picture of a GS that conserves Sz ([`ParticleHoleParent`](@ref)): 2 modes per site, determinants. It has no fields.
"""
struct ParticleHolePicture <: GutzwillerPicture end

"""
    MajoranaPicture

The picture of every other GS ([`SlaterParent`](@ref), [`PairedParent`](@ref)): 4 Majorana modes per site, Pfaffians.
It has no fields.
"""
struct MajoranaPicture <: GutzwillerPicture end

_picture(::ParticleHoleParent) = ParticleHolePicture()
_picture(::Union{SlaterParent,PairedParent}) = MajoranaPicture()

"""
    GutzwillerSweepStart(picture, matrix, pairs, field, sites, up_spins, tilt, partners_per_site, tilt_update_sites)

The start data of a sweep of the direct sampling: the GS as it enters the sweep, with the pairs of the factor `F_k`
and the settings of the proposal it was built with. [`build_sweep_start`](@ref) builds it once per iteration. It is
never changed afterwards, and all threads read it.

The picture is part of the type: `ParticleHoleSweepStart{T}` for a GS that conserves Sz (`T = Float64` for a real GS,
`ComplexF64` for a complex one), `MajoranaSweepStart` for every other GS. The constructor takes the pairs in any
order: it sorts them and fills `first_pair`. The field and the sites are copied.
"""
struct GutzwillerSweepStart{P<:GutzwillerPicture,T<:Union{Float64,ComplexF64}} <: AbstractGutzwillerSweepStart
    matrix::Matrix{T}                 # particle-hole picture: the correlation matrix C (2N × 2N). Majorana picture: G = 2Γ
                                      # (4N × 4N, real). Tilted, with the field in it, sites in the order of the sweep
    pairs::Vector{Tuple{Int,Int}}     # the pairs (l, m) of the factor F_k, l < m, sorted, positions in the sweep
    first_pair::Vector{Int}           # first_pair[k+1] = index of the first pair with l > k
    field::Vector{Float64}            # the field h that is contained in `matrix`, in the order of the sweep
    sites::Vector{Int}                # sites[k] = number of the site that is drawn as the k-th
    up_spins::Int                     # number of up spins of every configuration, UP_SPINS_NOT_FIXED if it is free
    tilt::Bool                        # the three settings it was built with: the tilt before the sweep,
    partners_per_site::Int            # the partners of every site in the factor F_k (0: no factor),
    tilt_update_sites::Int            # and the sites of the tilt update (0: no tilt update)
end
const ParticleHoleSweepStart{T} = GutzwillerSweepStart{ParticleHolePicture,T}
const MajoranaSweepStart = GutzwillerSweepStart{MajoranaPicture,Float64}

function GutzwillerSweepStart(
    ::P,
    matrix::Matrix{T},
    pairs::Vector{Tuple{Int,Int}},
    field::AbstractVector{<:Real},
    sites::AbstractVector{<:Integer},
    up_spins::Integer,
    tilt::Bool,
    partners_per_site::Integer,
    tilt_update_sites::Integer,
) where {P<:GutzwillerPicture,T}
    pairs = sort(pairs)
    first_pair = [something(findfirst(pair -> pair[1] > position, pairs), length(pairs) + 1) for position in 0:length(sites)]
    return GutzwillerSweepStart{P,T}(
        matrix, pairs, first_pair, collect(Float64, field), collect(Int, sites), up_spins, tilt, partners_per_site, tilt_update_sites,
    )
end

"""
    GutzwillerSamplingCache(start::GutzwillerSweepStart)

One sweep of the direct sampling of a [`GutzwillerProjectedState`](@ref): the GS at the beginning of the sweep
(`start`, shared by all sweeps and only read) and everything that this sweep writes. The new cache has its own work
space and stands at the first site. Every sample needs its own cache, so sweeps can run at the same time.

The spins are drawn site by site. `projected_conditional_probabilities(cache)` returns the weights of spin up and spin
down for the next site, and `condition_projected_gaussian!(cache, spin)` fixes its spin. The weight of a spin is the
norm of the GS with the spins drawn so far and with one parton on each of these sites, times a factor `F_k` for the
sites not drawn yet. The exact conditional probability of the projected state has no closed form. Four steps bring
the weights close to it:
1. The tilt. Before the sweep the GS is multiplied by an operator on every site that does not change the projected
   state, such that every site holds one parton on average (setting `tilt`).
2. The factor `F_k`. It estimates the probability that the sites not drawn yet hold one parton each, from single
   sites and from pairs of sites (setting `partners_per_site`, `0` for no factor).
3. The tilt update. After every drawn spin the tilt of a few undrawn sites is corrected by one Newton step (setting
   `tilt_update_sites`, `0` for none).
4. The field. A PEPS that is sampled with the state puts its preference for one spin on every site into the GS
   (setting `peps_field`, see [`prepare_sampling!`](@ref)).
All four change only how the samples are drawn: the importance weights use the weights from which the spins were
drawn. With a fixed number of up spins, a spin with which this number cannot be reached any more gets no weight.

The picture is part of the type: the sweep of a GS that conserves Sz is a `ParticleHoleSamplingCache`, that of every
other GS a `MajoranaSamplingCache`.
"""
mutable struct GutzwillerSamplingCache{P<:GutzwillerPicture,T,W}
    start::GutzwillerSweepStart{P,T}  # the GS at the beginning of the sweep: shared, only read
    work::W                           # the work space of the picture: ParticleHoleWork{T} or MajoranaWork
    position::Int                     # the place in the sweep of the site that is drawn next (1 to N)
    up_spins_drawn::Int               # number of up spins drawn so far
    up_proposed::Bool                 # did the candidate up / down of this site get a weight? Only then it can be drawn.
    down_proposed::Bool
end
function GutzwillerSamplingCache(start::GutzwillerSweepStart{P,T}) where {P,T}
    work = _work_space(start)
    _reset!(work, start)
    return GutzwillerSamplingCache{P,T,typeof(work)}(start, work, 1, 0, false, false)
end

# The pairs of sites for the factor F_k (step 2), from the strength of the correlation between every two sites
# (`strength[l, m]`, sites in the order of the sweep): every site with its `partners_per_site` strongest partners.
# Returned as (l, m), l < m.
# Among equally strong partners the one that is drawn earlier comes first. On a symmetric lattice such ties are exact.
# Without this rule rounding would decide them, and the two pictures, or two machines, would use different pairs.
function _strongest_pairs(strength::AbstractMatrix{<:Real}; partners_per_site)
    N = size(strength, 1)
    list = Tuple{Int,Int}[]
    for l in 1:N
        others = filter(!=(l), 1:N)
        largest = maximum(strength[l, m] for m in others; init=0.0)
        # the strength in units of the tie width: equally strong partners get the same number
        rounded = [largest > 0 ? round(strength[l, m] / (largest * PAIR_STRENGTH_TIE)) : 0.0 for m in others]
        strongest_first = sortperm(collect(zip(-rounded, others)))
        append!(list, minmax.(l, others[strongest_first[1:min(partners_per_site, end)]]))
    end
    return unique!(list)
end

# The sites of the tilt update (step 3): the `n` entries of `range` with the largest `values` (the squared mean
# isospins), written into selected[1:n] in rising order. Both pictures choose their sites here.
# Values that differ by less than the share SQUARED_ISOSPIN_TIE of the largest value count as equal, and among equal
# sites the one that is drawn earlier wins: the sites are visited in the order in which they are drawn, and a later
# site enters the full list only if it is larger than the value in the last place of the list by more than this width. It then
# takes the first place whose value it exceeds by more than the width.
# So rounding cannot decide between sites that are equal by the symmetry of the lattice. The rule changes only which
# proposal is used; the probability that the sweep reports is that of the proposal it drew from.
function _select_largest!(selected, values, range, n)
    n > 0 || return selected
    largest = 0.0
    @inbounds @simd for l in range
        largest = ifelse(values[l] > largest, values[l], largest)
    end
    tie_width = SQUARED_ISOSPIN_TIE * largest
    @inbounds for i in 1:n
        selected[i] = 0
    end
    @inbounds for l in range
        value = values[l]
        smallest = selected[n]
        smallest == 0 || value > values[smallest] + tie_width || continue   # the usual case: one comparison per site
        for i in 1:n
            if selected[i] == 0 || value > values[selected[i]] + tie_width
                for j in n:-1:i+1
                    selected[j] = selected[j-1]
                end
                selected[i] = l
                break
            end
        end
    end
    sort!(view(selected, 1:n))
    return selected
end

"""
    tilt_gaussian_state(picture, gs; tolerance=TILT_TOLERANCE, maxiter=TILT_MAX_STEPS, cut=TILT_EIGENVALUE_CUT)
        -> gs, steps, isospin_left

The tilt of a GS (step 1 of the proposal), in both pictures. `gs` is the GS as the build of the start data hands it on
(see `_gaussian_state_data`): its orbitals and its correlation matrix in the particle-hole picture, the matrix `G = 2Γ`
in the Majorana picture. Returns the tilted GS in the same form, the number of Newton steps and the largest mean
isospin of a site that is left.

The tilted GS is `∏_l exp(-λ_l·τ_l/2) |GS⟩` with the isospin `τ_l` of the site `l`. The isospin is zero on a site with
one parton, so the tilt does not change the projected state. The `λ_l` are chosen such that the mean isospin vanishes
on every site: the site then holds one parton on average, and no pair of partons is created or removed on it on
average. Newton's method finds them: the gradient is the mean `u` of the isospins, the Hessian their covariance `K`.
Directions in which the covariance is below `cut` do not change the means and are left out of the step: a GS without
pairing has a fixed number of partons, and a common factor on all sites changes nothing. A step that does not lower
the largest mean isospin is halved.

The loop is the same for both pictures. Each picture supplies the mean and the covariance of the isospins
(`_isospin_statistics`), the largest mean isospin (`_largest_isospin`) and the GS after a step (`_with_tilt`).

A tilt never changes the projected state, whether it has converged or not. A tilt that did not converge leaves sites
that do not hold one parton on average, which makes the proposal weaker.
"""
function tilt_gaussian_state(picture::GutzwillerPicture, gs; tolerance=TILT_TOLERANCE, maxiter=TILT_MAX_STEPS, cut=TILT_EIGENVALUE_CUT)
    for iteration in 0:maxiter
        u, K = _isospin_statistics(picture, gs)
        maximum(abs, u) < tolerance && return gs, iteration, maximum(abs, u)
        spectrum = eigen(K)
        step = spectrum.vectors * ([eigenvalue > cut ? 1 / eigenvalue : 0.0 for eigenvalue in spectrum.values] .* (spectrum.vectors' * u))
        step_size = min(1.0, TILT_LARGEST_STEP / maximum(abs, step))
        while true # halve the step until the largest mean isospin decreases
            new = _with_tilt(picture, gs, step_size .* step)
            if _largest_isospin(picture, new) < maximum(abs, u) || step_size < TILT_SMALLEST_STEP_SIZE
                gs = new
                break
            end
            step_size /= 2
        end
    end
    return gs, maxiter, _largest_isospin(picture, gs)
end

# The tilted GS (see tilt_gaussian_state), with a warning if the tilt did not converge. The warning does not say that
# the sampling stays exact: a GS without weight at one parton per site has no projected state to sample.
function _tilted(picture::GutzwillerPicture, gs)
    tilted, _, isospin_left = tilt_gaussian_state(picture, gs)
    isospin_left > TILT_WARNING_THRESHOLD && @warn "The tilt of the parton state did not converge: the largest mean isospin of a site is $isospin_left. The tilt cannot bring every site to one parton on average, so the proposal is weaker. If the GS has no weight at one parton per site, the projected state is zero and cannot be sampled."
    return tilted
end

"""
    build_sweep_start(state::GutzwillerProjectedState, order, field) -> GutzwillerSweepStart

Builds the start data of the sweeps of the state for the order `order` of the sites. `field` is the field of step 4,
one value per site in this order, or `nothing`. The picture is that of the kind of GS that the state holds now.

The steps: the GS from the orbitals that `state.parent` holds, with its sites in natural order
(`_gaussian_state_data`); the field, if one of its entries is not zero (`_with_field`); the tilt (`_tilted`); then the
matrix with the sites in the order of the sweep (`_sweep_matrix`), and the pairs of the factor `F_k` from it
(`_pair_strengths`, `_strongest_pairs`).
"""
function build_sweep_start(state::GutzwillerProjectedState, order::AbstractVector{<:Integer}, field::Union{Nothing,AbstractVector{<:Real}})
    sort(collect(order)) == 1:state.N || throw(ArgumentError("the sampling order must be a permutation of 1:$(state.N)"))
    isnothing(field) || length(field) == state.N || throw(DimensionMismatch(
        "the field has $(length(field)) entries, the state $(state.N) sites",
    ))
    (; tilt, partners_per_site, tilt_update_sites) = state
    parent = state.parent
    picture = _picture(parent)
    sweep_field = isnothing(field) ? zeros(state.N) : collect(Float64, field)
    gs = _gaussian_state_data(parent)
    if any(!iszero, sweep_field)
        field_by_site = zeros(state.N) # the field is given in the order of the sweep
        field_by_site[order] = sweep_field
        gs = _with_field(picture, gs, field_by_site)
    end
    tilt && (gs = _tilted(picture, gs))
    matrix = _sweep_matrix(picture, gs, order)
    pairs = partners_per_site > 0 ? _strongest_pairs(_pair_strengths(picture, matrix); partners_per_site) : Tuple{Int,Int}[]
    return GutzwillerSweepStart(
        picture, matrix, pairs, sweep_field, order, _up_spins(parent, state.Nup), tilt, partners_per_site, tilt_update_sites,
    )
end

"""
    get_sweep_start(state::GutzwillerProjectedState, order) -> GutzwillerSweepStart

Returns the start data of the state for the order `order`: those that the state holds, if they were built for this
order and with the settings that the state has now, or new ones without a field. Several threads may ask at once.
Each then builds its own, which costs time but does no harm.
"""
function get_sweep_start(state::GutzwillerProjectedState, order::AbstractVector{<:Integer})
    start = @atomic state.sweep_start
    if isnothing(start) || start.sites != order || start.tilt != state.tilt ||
       start.partners_per_site != state.partners_per_site || start.tilt_update_sites != state.tilt_update_sites
        start = set_sweep_start!(state, order, nothing)
    end
    return start
end

"""
    set_sweep_start!(state::GutzwillerProjectedState, order, field) -> GutzwillerSweepStart

Builds the start data of the state for the order `order` and the field `field` (see [`build_sweep_start`](@ref)) and
stores them in the state. They are complete before they are stored, and stored ones are never changed: new ones take
their place.
"""
function set_sweep_start!(state::GutzwillerProjectedState, order::AbstractVector{<:Integer}, field::Union{Nothing,AbstractVector{<:Real}})
    start = build_sweep_start(state, order, field)
    @atomic state.sweep_start = start
    return start
end

# the number of the site that the sweep draws next
next_site(cache::GutzwillerSamplingCache) = cache.start.sites[cache.position]

# The logs of the weights of spin up and spin down for the next site. This is the one place that asks the picture
# for a candidate: the checks around it are the same for both pictures.
function _candidate_log_weights!(cache::GutzwillerSamplingCache)
    start = cache.start
    cache.position <= length(start.sites) || throw(ArgumentError("all sites have already been drawn"))
    _prepare_site!(cache.work, start, cache.position)
    return _candidate_log_weight!(cache, 0), _candidate_log_weight!(cache, 1)
end
function _candidate_log_weight!(cache::GutzwillerSamplingCache, spin::Int)
    start, position = cache.start, cache.position
    spin == 0 ? (cache.up_proposed = false) : (cache.down_proposed = false)
    if start.up_spins != UP_SPINS_NOT_FIXED      # can this number of up spins still be reached?
        up_after = cache.up_spins_drawn + (spin == 0)
        sites_left = length(start.sites) - position
        (up_after > start.up_spins || up_after + sites_left < start.up_spins) && return -Inf
    end
    result = _evaluate_candidate!(cache.work, start, position, spin)
    result === nothing && return -Inf
    spin == 0 ? (cache.up_proposed = true) : (cache.down_proposed = true)
    log_probability, log_norm_change, log_pair_factor = result
    own_field = spin == 0 ? start.field[position] : -start.field[position]   # the PEPS already contains this site itself
    return log_probability + log_norm_change + log_pair_factor - own_field
end

"""
    projected_conditional_probabilities(cache::GutzwillerSamplingCache)

The weights `[up, down]` of the two spins of the next site of `cache`, with the larger one equal to 1. A spin that is
not proposed has the weight 0.
"""
function projected_conditional_probabilities(cache::GutzwillerSamplingCache)
    up, down = _candidate_log_weights!(cache)
    largest = max(up, down)
    largest == -Inf && return [0.0, 0.0]
    return [exp(up - largest), exp(down - largest)]
end

"""
    condition_projected_gaussian!(cache::GutzwillerSamplingCache, spin)

Fixes the spin of the next site of `cache`: `0` for up, `1` for down. Only a spin that got a weight in the last call of
`projected_conditional_probabilities` can be fixed.
"""
function condition_projected_gaussian!(cache::GutzwillerSamplingCache, spin::Integer)
    spin in (0, 1) || throw(ArgumentError("spin must be 0 or 1, got $spin"))
    cache.position <= length(cache.start.sites) || throw(ArgumentError("all sites have already been drawn"))
    (spin == 0 ? cache.up_proposed : cache.down_proposed) || throw(ArgumentError(
        "the spin $spin of the site $(next_site(cache)) has no weight in the proposal"))
    _draw_candidate!(cache.work, cache.start, cache.position, Int(spin))
    cache.position += 1
    cache.up_spins_drawn += spin == 0
    cache.up_proposed = cache.down_proposed = false
    return cache
end

###########################################################################################################
# Proposal: particle-hole picture

# ---- 2 × 2 matrices as tuples (m11, m12, m21, m22), without allocations ----

const Block2{T} = NTuple{4,T}
@inline _identity2(::Type{T}) where {T} = (one(T), zero(T), zero(T), one(T))
@inline _mul2(A::Block2, B::Block2) = (A[1] * B[1] + A[2] * B[3], A[1] * B[2] + A[2] * B[4], A[3] * B[1] + A[4] * B[3], A[3] * B[2] + A[4] * B[4])
@inline _mul2_adjoint(A::Block2, B::Block2) = (A[1] * conj(B[1]) + A[2] * conj(B[2]), A[1] * conj(B[3]) + A[2] * conj(B[4]),
                                               A[3] * conj(B[1]) + A[4] * conj(B[2]), A[3] * conj(B[3]) + A[4] * conj(B[4]))  # A B†
@inline _add2(A::Block2, B::Block2) = (A[1] + B[1], A[2] + B[2], A[3] + B[3], A[4] + B[4])
@inline _adjoint2(A::Block2) = (conj(A[1]), conj(A[3]), conj(A[2]), conj(A[4]))
@inline _det2(A::Block2) = A[1] * A[4] - A[2] * A[3]
@inline _inv2(A::Block2) = (d = _det2(A); (A[4] / d, -A[2] / d, -A[3] / d, A[1] / d))
@inline _one_minus(A::Block2) = (1 - A[1], -A[2], -A[3], 1 - A[4])
@inline _sandwich(A::Block2, X::Block2, B::Block2) = _mul2_adjoint(_mul2(A, X), B)             # A X B†
# the Hermitian part of a block whose diagonal is real up to rounding
@inline _hermitian2(B::Block2{T}) where {T} = (T(real(B[1])), (B[2] + conj(B[3])) / 2, (conj(B[2]) + B[3]) / 2, T(real(B[4])))
# the adjoint of a matrix; for a real one the transpose, which stays a real BLAS call
_dagger(X::AbstractMatrix{<:Real}) = transpose(X)
_dagger(X::AbstractMatrix) = adjoint(X)

# probability that a site with the 2 × 2 block C of the correlation matrix holds one parton: both modes full or both empty
@inline _single_parton_probability(C::Block2) = real(1 - C[1] - C[4] + 2_det2(C))

# Probability that two sites both hold one parton. Cll, Cmm are the blocks of the two sites, Clm the block between
# them (rows of l, columns of m). It is the sum over (full, empty) on both sites of det(C - I_empty), four 4 × 4
# determinants. By the Laplace expansion along the rows of l, each of them is a sum over pairs of columns of a minor of
# the rows of l times the complementary minor of the rows of m. The minors of l depend only on the choice for l and
# those of m only on the choice for m, so the four determinants are one dot product of summed minors.
@inline function _pair_probability(Cll::Block2, Cmm::Block2, Clm::Block2)
    # rows of l: (Cll - x I, Clm), rows of m: (Cml, Cmm - y I), summed over x, y in {0, 1}
    a11, a12, a21, a22 = Cll
    b11, b12, b21, b22 = Clm
    d11, d12, d21, d22 = Cmm
    # minors of the rows of l, columns (1,2) (1,3) (1,4) (2,3) (2,4) (3,4), summed over x
    t12 = (a11 * a22 - a12 * a21) + ((a11 - 1) * (a22 - 1) - a12 * a21)
    t13 = (2a11 - 1) * b21 - 2a21 * b11
    t14 = (2a11 - 1) * b22 - 2a21 * b12
    t23 = 2a12 * b21 - (2a22 - 1) * b11
    t24 = 2a12 * b22 - (2a22 - 1) * b12
    t34 = 2(b11 * b22 - b12 * b21)
    # rows of m: (c11, c12, d11 - y, d12) and (c21, c22, d21, d22 - y), with Cml = Clm†
    c11, c12, c21, c22 = conj(b11), conj(b21), conj(b12), conj(b22)
    s12 = 2(c11 * c22 - c12 * c21)
    s13 = 2c11 * d21 - c21 * (2d11 - 1)
    s14 = c11 * (2d22 - 1) - 2c21 * d12
    s23 = 2c12 * d21 - c22 * (2d11 - 1)
    s24 = c12 * (2d22 - 1) - 2c22 * d12
    s34 = (d11 * d22 - d12 * d21) + ((d11 - 1) * (d22 - 1) - d12 * d21)
    return real(t12 * s34 - t13 * s24 + t14 * s23 + t23 * s14 - t24 * s13 + t34 * s12)
end

# Cholesky solve of the symmetric positive n × n system K x = b in place (K is overwritten by its factor, b by x).
# Returns false if K is not positive definite. Written out because the systems are at most 9 × 9 and the library call
# allocates.
function _cholesky_solve!(K, b, n)
    @inbounds for j in 1:n
        s = K[j, j]
        for k in 1:j-1
            s -= K[j, k]^2
        end
        s > 0 || return false
        s = sqrt(s)
        K[j, j] = s
        for i in j+1:n
            t = K[i, j]
            for k in 1:j-1
                t -= K[i, k] * K[j, k]
            end
            K[i, j] = t / s
        end
    end
    @inbounds for i in 1:n               # L y = b
        t = b[i]
        for k in 1:i-1
            t -= K[i, k] * b[k]
        end
        b[i] = t / K[i, i]
    end
    @inbounds for i in n:-1:1            # L' x = y
        t = b[i]
        for k in i+1:n
            t -= K[k, i] * b[k]
        end
        b[i] = t / K[i, i]
    end
    return true
end

# LU with partial pivoting of the n × n matrix M in place; solves M† X = B for the n × n matrix B (overwritten by X).
# Returns log |det M|. Written out for the same reason as the Cholesky solve: small systems, no allocation.
function _lu_solve_adjoint!(M, B, n, pivots)
    logdet = 0.0
    @inbounds for k in 1:n
        pivot = k
        v = abs(M[k, k])
        for i in k+1:n
            abs(M[i, k]) > v && (v = abs(M[i, k]); pivot = i)
        end
        pivots[k] = pivot
        if pivot != k
            for j in 1:n
                M[k, j], M[pivot, j] = M[pivot, j], M[k, j]
            end
        end
        logdet += log(abs(M[k, k]))
        for i in k+1:n
            M[i, k] /= M[k, k]
            for j in k+1:n
                M[i, j] -= M[i, k] * M[k, j]
            end
        end
    end
    # P M = L U  =>  M† = U† L† P,  M† X = B  <=>  U† Y = B, L† Z = Y, X = P' Z
    @inbounds for c in 1:n
        for i in 1:n           # U† Y = B
            t = B[i, c]
            for k in 1:i-1
                t -= conj(M[k, i]) * B[k, c]
            end
            B[i, c] = t / conj(M[i, i])
        end
        for i in n:-1:1        # L† Z = Y (unit diagonal)
            t = B[i, c]
            for k in i+1:n
                t -= conj(M[k, i]) * B[k, c]
            end
            B[i, c] = t
        end
        for k in n:-1:1        # X = P' Z: undo the row swaps in reverse
            pivot = pivots[k]
            pivot != k && ((B[k, c], B[pivot, c]) = (B[pivot, c], B[k, c]))
        end
    end
    return logdet
end

# ---- The GS in the particle-hole picture: isospins, tilt, field and pairs ----

_site_block(C, l, m) = @inbounds (C[2l-1, 2m-1], C[2l-1, 2m], C[2l, 2m-1], C[2l, 2m])   # rows of the site l, columns of the site m
# number of components of the isospin that are used: (τ_z, τ_x) for a real GS, (τ_z, τ_x, τ_y) for a complex one
_isospin_components(::Type{<:Real}) = 2
_isospin_components(::Type{<:Complex}) = 3

# the mean isospin of a site from its block of the correlation matrix
@inline _isospin(C::Block2{<:Real}) = (C[1] - C[4], C[2] + C[3])
@inline _isospin(C::Block2{<:Complex}) = (real(C[1] - C[4]), real(C[2] + C[3]), real(im * (C[2] - C[3])))

# covariance of the isospins τ_a of the site l and τ_b of another site m: -Re tr(C_lm† σ_a C_lm σ_b), with σ_1 = σ_z,
# σ_2 = σ_x and σ_3 = σ_y. B is the block C_lm of the correlation matrix. For a real GS as (zz, zx, xz, xx).
function _isospin_cross_covariance(B::Block2{<:Real})
    B11, B12, B21, B22 = B
    zz = -(B11^2 - B12^2 - B21^2 + B22^2)
    zx = -2(B11 * B12 - B21 * B22)
    xz = -2(B11 * B21 - B12 * B22)
    xx = -2(B11 * B22 + B12 * B21)
    return zz, zx, xz, xx
end
const PAULI_ZXY = ((1.0 + 0.0im, 0.0im, 0.0im, -1.0 + 0.0im), (0.0im, 1.0 + 0.0im, 1.0 + 0.0im, 0.0im), (0.0im, -1.0im, 1.0im, 0.0im))
@inline function _isospin_cross_covariance(B::Block2{<:Complex}, a, b)
    X = _mul2(_mul2(_adjoint2(B), PAULI_ZXY[a]), _mul2(B, PAULI_ZXY[b]))
    return -real(X[1] + X[4])
end
# write the covariance of the isospins of two sites with the block B into K, at the rows after `row` and the columns after `col`
@inline function _write_cross_covariance!(K, row, col, B::Block2{<:Real})
    zz, zx, xz, xx = _isospin_cross_covariance(B)
    @inbounds (K[row+1, col+1] = zz; K[row+1, col+2] = zx; K[row+2, col+1] = xz; K[row+2, col+2] = xx)
    return K
end
@inline function _write_cross_covariance!(K, row, col, B::Block2{<:Complex})
    @inbounds for a in 1:3, b in 1:3
        K[row+a, col+b] = _isospin_cross_covariance(B, a, b)
    end
    return K
end

# Mean u and covariance K of the isospins of all sites of the GS `gs` (see _gaussian_state_data): two entries per site
# for a real GS, three for a complex one. Both triangles of K are filled.
function _isospin_statistics(::ParticleHolePicture, gs)
    C = gs.correlations
    N = size(C, 1) ÷ 2
    nc = _isospin_components(eltype(C))
    u = zeros(nc * N)
    K = zeros(nc * N, nc * N)
    for l in 1:N
        block = _site_block(C, l, l)
        ul = _isospin(block)
        e = 1 - _single_parton_probability(block)   # the probability of no parton or of two: the fluctuation of the isospin
        o = nc * (l - 1)
        for a in 1:nc
            u[o+a] = ul[a]
            for b in 1:nc
                K[o+a, o+b] = (a == b) * e - ul[a] * ul[b]
            end
        end
        for m in 1:l-1
            _write_cross_covariance!(K, o, nc * (m - 1), _site_block(C, l, m))
            for a in 1:nc, b in 1:nc
                K[nc*(m-1)+b, o+a] = K[o+a, nc*(m-1)+b]
            end
        end
    end
    return u, Symmetric(K)
end

# the largest mean isospin of a site of the GS `gs`
function _largest_isospin(::ParticleHolePicture, gs)
    C = gs.correlations
    return maximum(maximum(abs, _isospin(_site_block(C, l, l))) for l in 1:size(C, 1)÷2)
end

# the tilt exp(-λ·σ/2) of the two modes of one site, with λ = (λ_z, λ_x) or (λ_z, λ_x, λ_y), to the given power
function _tilt_block(λ_z, λ_x, power)
    r = hypot(λ_z, λ_x)
    r == 0 && return (1.0, 0.0, 0.0, 1.0)
    c = cosh(power * r / 2)
    s = sinh(power * r / 2) / r
    return (c - s * λ_z, -s * λ_x, -s * λ_x, c + s * λ_z)
end
function _tilt_block(λ_z, λ_x, λ_y, power)
    r = sqrt(λ_z^2 + λ_x^2 + λ_y^2)
    r == 0 && return _identity2(ComplexF64)
    c = cosh(power * r / 2)
    s = sinh(power * r / 2) / r
    return (complex(c - s * λ_z), -s * complex(λ_x, -λ_y), -s * complex(λ_x, λ_y), complex(c + s * λ_z))
end

# The correlation matrix C = Q Q† of the Slater determinant of the columns of `orbitals`, which need not be orthonormal.
# It is the product of one matrix with its own adjoint, so it is exactly Hermitian.
_correlations(orbitals) = (Q = Matrix(qr(orbitals).Q); Q * Q')

# The GS in the particle-hole picture, as the build of the start data hands it from step to step: its occupied
# orbitals (as columns; after a field or a tilt they are not orthonormal) and its correlation matrix. The sites are in
# their natural order. The orbitals of the GS itself are those that `parent` holds; they are never written.
_gaussian_state_data(parent::ParticleHoleParent) =
    (orbitals=parent.occupied_orbitals, correlations=_correlations(parent.occupied_orbitals))

# The GS with a field (step 4): |GS⟩ -> ∏_l exp(h_l σ^z_l / 2) |GS⟩ with the Pauli matrix σ^z_l of the spin of the
# site l and h_l = field_by_site[l]. In the particle-hole picture both modes of the site are multiplied by exp(h_l / 2).
function _with_field(::ParticleHolePicture, gs, field_by_site)
    orbitals = repeat(exp.(field_by_site ./ 2), inner=2) .* gs.orbitals
    return (orbitals=orbitals, correlations=_correlations(orbitals))
end

# The GS after the tilt ∏_l exp(-λ_l·τ_l/2) (see tilt_gaussian_state): the two rows of every site of the orbitals are
# multiplied by the 2 × 2 matrix of the tilt of the site. λ holds (λ_z, λ_x) of all sites one after the other for a
# real GS, and (λ_z, λ_x, λ_y) for a complex one.
function _with_tilt(::ParticleHolePicture, gs, λ)
    Φ = gs.orbitals
    nc = _isospin_components(eltype(Φ))
    tilted = copy(Φ)
    for l in 1:size(Φ, 1)÷2
        block = _tilt_block(ntuple(a -> λ[nc*(l-1)+a], nc)..., 1)
        r1, r2 = Φ[2l-1, :], Φ[2l, :]
        tilted[2l-1, :] .= block[1] .* r1 .+ block[2] .* r2
        tilted[2l, :] .= block[3] .* r1 .+ block[4] .* r2
    end
    return (orbitals=tilted, correlations=_correlations(tilted))
end

# the correlation matrix of the GS with the sites in the order `sites` in which they are drawn
function _sweep_matrix(::ParticleHolePicture, gs, sites)
    rows = [2site - 2 + s for site in sites for s in 1:2]
    return gs.correlations[rows, rows]
end

# The strength of the correlation between every two sites, for the choice of the pairs of the factor F_k (see
# _strongest_pairs). In the particle-hole picture it is the sum of the squares of the block of the correlation matrix
# between the two sites.
function _pair_strengths(::ParticleHolePicture, C)
    N = size(C, 1) ÷ 2
    return [sum(abs2, _site_block(C, l, m)) for l in 1:N, m in 1:N]
end

# The number of up spins of every configuration with a nonzero amplitude: after the particle-hole map a state with
# M particles has M / 2 up spins (see ParticleHoleParent). `Nup` of the state is not needed.
_up_spins(parent::ParticleHoleParent, Nup) = parent.M ÷ 2

# ---- One sweep in the particle-hole picture ----

# number of rank-1 terms by which a candidate changes the correlation matrix: 2 for the fixed spin and 2 per site
# whose tilt is updated
_factors_per_candidate(tilt_update_sites::Int) = 2 + 2tilt_update_sites

"""
    ParticleHoleWork(start::ParticleHoleSweepStart)

The work space of one sweep in the particle-hole picture: everything that the sweep writes.

The correlation matrix of the sites not drawn yet is `C = A Ĉ A†`, where `A` is block diagonal with the product `A_l`
of the tilt updates of the site `l` so far (the identity at the beginning). Fixing a spin and updating tilts are
Hermitian changes of `Ĉ` of low rank: fixing the spin of the site at the position `k` adds `W Z W†` with the two
columns `W` of `Ĉ` of this site, a tilt update adds `V Z_b V†` with the columns `V` of its sites. A candidate (spin up
or down for the next site) keeps its change as factors `X Y†` with `X = W` or `V` and `Y = X Z`.

The change of the drawn candidate is not applied at once: `Ĉ` is the stored lower triangle plus
`pending_x pending_y†`. The collected changes are added to the stored lower triangle when their rank reaches
`PARTICLE_HOLE_PENDING_RANK` (`_apply_pending!`). A step only reads the two true columns of its own site and those of
the sites whose tilt it updates. The 2 × 2 blocks of the sites and of the pairs are kept up to date in every step.

# Fields
The matrix and the changes that wait:
- `stored::Matrix{T}`: The lower triangle of `Ĉ` without the collected changes.
- `site_tilt::Vector{Block2{T}}`: The tilt `A_l` of every site.
- `pending_x::Matrix{T}`, `pending_y::Matrix{T}`, `n_pending::Int`: The collected changes `pending_x pending_y†` as columns, and their rank.
The blocks and columns of the true `Ĉ` (stored plus collected):
- `site_blocks::Vector{Block2{T}}`, `pair_blocks::Vector{Block2{T}}`: The 2 × 2 block of every site, and the block between the two sites of every pair.
- `site_columns::Matrix{T}`: The two columns of the site that is drawn (`W`).
- `tilt_columns::Matrix{T}`, `tilt_column_sites::Vector{Int}`, `n_tilt_columns::Int`: The columns of the sites with a tilt update, kept for one step, with the sites they belong to and their number.
- `update_columns::Matrix{T}`, `update_scratch::Matrix{T}`: The columns `V` of the sites of the tilt update that is built, and scratch space for a product `X Z`.
For each of the two candidates (index 1 for up, 2 for down):
- `factor_x::Array{T,3}`, `factor_y::Array{T,3}`, `n_factors::Vector{Int}`: The change of `Ĉ` as `Σ_a factor_x[a, :, candidate] factor_y[a, :, candidate]†`, and the number of its terms.
- `changed_sites::Matrix{Int}`, `new_tilt::Matrix{Block2{T}}`, `old_tilt::Matrix{Block2{T}}`, `n_changed::Vector{Int}`: The sites whose tilt the candidate changes, their tilt after and before, and their number.
- `candidate_site_blocks::Matrix{Block2{T}}`, `candidate_pair_blocks::Matrix{Block2{T}}`: The blocks of the sites and of the pairs with the change of the candidate.
- `single_probability::Matrix{Float64}`: The probability of one parton on every site not drawn yet.
The tilt update of the candidate that is evaluated:
- `squared_isospin::Vector{Float64}`: The squared mean isospin of every site not drawn yet.
- `tilt_sites::Vector{Int}`: The sites of the tilt update.
- `isospin_covariance::Matrix{Float64}`, `isospin_mean::Vector{Float64}`: The covariance and the mean of the isospins of these sites. The mean is overwritten by the Newton step.
- `small_Z::Matrix{T}`, `small_M::Matrix{T}`, `small_B::Matrix{T}`, `pivots::Vector{Int}`: The small systems of a change of `Ĉ` (`Z`, `M = I + Ĉ_SS D` and `D` of `_update_tilt!`), and the pivots of the LU factorization.

"""
mutable struct ParticleHoleWork{T}
    stored::Matrix{T}
    site_tilt::Vector{Block2{T}}
    # collected changes pending_x pending_y† and their rank
    pending_x::Matrix{T}
    pending_y::Matrix{T}
    n_pending::Int
    # true blocks of Ĉ (stored + collected)
    site_blocks::Vector{Block2{T}}
    pair_blocks::Vector{Block2{T}}
    site_columns::Matrix{T}                                      # true Ĉ[:, modes of the current site]
    # true columns of the sites with a tilt update, kept for one step
    tilt_columns::Matrix{T}
    tilt_column_sites::Vector{Int}
    n_tilt_columns::Int
    # columns of the sites of the tilt update that is built, and V Z_b
    update_columns::Matrix{T}
    update_scratch::Matrix{T}
    # for each candidate 1 (up), 2 (down)
    # change of Ĉ: Σ_a factor_x[a, :, candidate] factor_y[a, :, candidate]†
    factor_x::Array{T,3}
    factor_y::Array{T,3}
    n_factors::Vector{Int}
    # changes of the tilts
    changed_sites::Matrix{Int}
    new_tilt::Matrix{Block2{T}}
    old_tilt::Matrix{Block2{T}}
    n_changed::Vector{Int}
    candidate_site_blocks::Matrix{Block2{T}}
    candidate_pair_blocks::Matrix{Block2{T}}
    single_probability::Matrix{Float64}
    squared_isospin::Vector{Float64}
    tilt_sites::Vector{Int}                                      # sites of the tilt update
    # covariance and mean of their isospins, then the Newton step
    isospin_covariance::Matrix{Float64}
    isospin_mean::Vector{Float64}
    # small systems of a change of Ĉ
    small_Z::Matrix{T}
    small_M::Matrix{T}
    small_B::Matrix{T}
    pivots::Vector{Int}
end
function ParticleHoleWork(start::ParticleHoleSweepStart{T}) where {T}
    n_sites = length(start.sites)
    n_modes = 2n_sites
    n_pairs = length(start.pairs)
    n_tilt_sites = max(start.tilt_update_sites, 1)
    n_tilt_modes = 2n_tilt_sites
    n_isospins = _isospin_components(T) * n_tilt_sites
    factors_per_candidate = _factors_per_candidate(start.tilt_update_sites)
    capacity = max(PARTICLE_HOLE_PENDING_RANK, factors_per_candidate) + factors_per_candidate
    identity_block = _identity2(T)
    return ParticleHoleWork{T}(
        # stored, site_tilt
        zeros(T, n_modes, n_modes), fill(identity_block, n_sites),
        # pending_x, pending_y, n_pending
        zeros(T, n_modes, capacity), zeros(T, n_modes, capacity), 0,
        # site_blocks, pair_blocks, site_columns
        fill(identity_block, n_sites), fill(identity_block, n_pairs), zeros(T, n_modes, 2),
        # tilt_columns, tilt_column_sites, n_tilt_columns
        zeros(T, n_modes, 2 * 2n_tilt_sites), zeros(Int, 2n_tilt_sites), 0,
        # update_columns, update_scratch
        zeros(T, n_modes, n_tilt_modes), zeros(T, n_modes, n_tilt_modes),
        # factor_x, factor_y, n_factors
        zeros(T, factors_per_candidate, n_modes, 2), zeros(T, factors_per_candidate, n_modes, 2), zeros(Int, 2),
        # changed_sites, new_tilt, old_tilt, n_changed
        zeros(Int, n_tilt_sites, 2), fill(identity_block, n_tilt_sites, 2), fill(identity_block, n_tilt_sites, 2), zeros(Int, 2),
        # candidate_site_blocks, candidate_pair_blocks, single_probability, squared_isospin
        fill(identity_block, n_sites, 2), fill(identity_block, n_pairs, 2), zeros(n_sites, 2), zeros(n_sites),
        # tilt_sites, isospin_covariance, isospin_mean
        zeros(Int, n_tilt_sites), zeros(n_isospins, n_isospins), zeros(n_isospins),
        # small_Z, small_M, small_B, pivots
        zeros(T, n_tilt_modes, n_tilt_modes), zeros(T, n_tilt_modes, n_tilt_modes), zeros(T, n_tilt_modes, n_tilt_modes),
        zeros(Int, n_tilt_modes),
    )
end

# the sweep of a GS that conserves Sz, real (T = Float64) or complex (T = ComplexF64)
const ParticleHoleSamplingCache{T} = GutzwillerSamplingCache{ParticleHolePicture,T,ParticleHoleWork{T}}
_work_space(start::ParticleHoleSweepStart) = ParticleHoleWork(start)

# the entry (i, j) of the Hermitian matrix Ĉ of which only the lower triangle is stored
@inline _stored(Ĉ, i, j) = @inbounds i >= j ? Ĉ[i, j] : conj(Ĉ[j, i])

# back to the beginning of the sweep
function _reset!(work::ParticleHoleWork{T}, start::ParticleHoleSweepStart{T}) where {T}
    copyto!(work.stored, start.matrix)
    fill!(work.site_tilt, _identity2(T))
    work.n_pending = 0
    for l in 1:length(start.sites)
        work.site_blocks[l] = _site_block(start.matrix, l, l)
    end
    for (q, (l, m)) in enumerate(start.pairs)
        work.pair_blocks[q] = _site_block(start.matrix, l, m)
    end
    return work
end

# the true columns `j0, j0+1` of Ĉ (stored plus collected changes) on the rows `rows`, into `out[rows, c0:c0+1]`
function _true_columns!(out, c0, work::ParticleHoleWork, j0, rows)
    @inbounds for c in 0:1, i in rows
        out[i, c0+c] = _stored(work.stored, i, j0 + c)
    end
    work.n_pending > 0 && mul!(view(out, rows, c0:c0+1), view(work.pending_x, rows, 1:work.n_pending), _dagger(view(work.pending_y, j0:j0+1, 1:work.n_pending)), 1.0, 1.0)
    return out
end
# The first of the two columns of `work.tilt_columns` that hold the true columns of the site `site`. They are read
# once per step and shared by the two candidates.
function _cached_columns(work::ParticleHoleWork, site, rows)
    for i in 1:work.n_tilt_columns
        work.tilt_column_sites[i] == site && return 2i - 1
    end
    work.n_tilt_columns += 1
    c0 = 2work.n_tilt_columns - 1
    work.tilt_column_sites[work.n_tilt_columns] = site
    _true_columns!(work.tilt_columns, c0, work, 2site - 1, rows)
    return c0
end

# Σ_{a in factors} X_a[l] Y_a[m]†: the 2 × 2 block (rows of the site l, columns of the site m) of the change of the
# candidate
@inline function _factor_block(work::ParticleHoleWork{T}, candidate, l, m, factors) where {T}
    x1 = x2 = x3 = x4 = zero(T)
    @inbounds for a in factors
        l1 = work.factor_x[a, 2l-1, candidate]
        l2 = work.factor_x[a, 2l, candidate]
        m1 = conj(work.factor_y[a, 2m-1, candidate])
        m2 = conj(work.factor_y[a, 2m, candidate])
        x1 += l1 * m1
        x2 += l1 * m2
        x3 += l2 * m1
        x4 += l2 * m2
    end
    return (x1, x2, x3, x4)
end

# Append the factors (X, Y) = (cols, cols * Zm) on the rows `rows` to the change of the candidate (cols: rows × kk,
# Zm: kk × kk). `YZ` is scratch space for the product. Returns the indices of the new factors.
function _add_factors!(work::ParticleHoleWork, candidate, cols, Zm, kk, rows, YZ)
    c0 = work.n_factors[candidate]
    mul!(view(YZ, rows, 1:kk), view(cols, rows, 1:kk), view(Zm, 1:kk, 1:kk))
    @inbounds for a in 1:kk, r in rows
        work.factor_x[c0+a, r, candidate] = cols[r, a]
        work.factor_y[c0+a, r, candidate] = YZ[r, a]
    end
    work.n_factors[candidate] = c0 + kk
    return c0+1:c0+kk
end

# The tilt changes of a candidate are applied to work.site_tilt while the candidate is evaluated, undone afterwards and
# applied again if the candidate is drawn.
function _apply_tilt!(work::ParticleHoleWork, candidate)
    @inbounds for i in 1:work.n_changed[candidate]
        work.site_tilt[work.changed_sites[i, candidate]] = work.new_tilt[i, candidate]
    end
end
function _undo_tilt!(work::ParticleHoleWork, candidate)
    @inbounds for i in work.n_changed[candidate]:-1:1
        work.site_tilt[work.changed_sites[i, candidate]] = work.old_tilt[i, candidate]
    end
end
function _set_tilt!(work::ParticleHoleWork, candidate, site, new)
    i = work.n_changed[candidate] += 1
    work.changed_sites[i, candidate] = site
    work.old_tilt[i, candidate] = work.site_tilt[site]
    work.new_tilt[i, candidate] = new
    work.site_tilt[site] = new
end

@inline _squared_isospin(C::Block2) = sum(abs2, _isospin(C))          # squared mean isospin of a site

# the probability of one parton and the squared mean isospin of every site not drawn yet, for the candidate
# (work.site_tilt holds the tilt of the candidate)
function _refresh_sites!(work::ParticleHoleWork, position, N, candidate)
    @inbounds for l in position+1:N
        C = _sandwich(work.site_tilt[l], work.candidate_site_blocks[l, candidate], work.site_tilt[l])
        work.single_probability[l, candidate] = _single_parton_probability(C)
        work.squared_isospin[l] = _squared_isospin(C)
    end
end

# Before the candidates of the site at the position `position`: the two true columns of the site. The columns kept for
# the tilt update belong to the site before and are dropped.
function _prepare_site!(work::ParticleHoleWork, start::ParticleHoleSweepStart, position)
    work.n_tilt_columns = 0
    _true_columns!(work.site_columns, 1, work, 2position - 1, 2position-1:2length(start.sites))
    return
end

# One candidate: the site at the position `position` gets the spin `spin` (0 = up, 1 = down; in the work space the
# candidate has the index spin + 1). Returns the log of the probability of this spin in the GS, the log of the change
# of the norm by the tilt update, and the log of the factor F_k (0 without the factor); or nothing if the spin is not
# proposed. In the comments, k is the position, A_k the tilt of the site and Ĉ_kk its block.
function _evaluate_candidate!(work::ParticleHoleWork, start::ParticleHoleSweepStart, position, spin)
    N = length(start.sites)
    candidate = spin + 1
    Ak = work.site_tilt[position]
    Ĉ_kk = work.site_blocks[position]
    Ckk = _sandwich(Ak, Ĉ_kk, Ak)
    if candidate == 1   # up: both modes full,  C' = A (Ĉ - Ĉ_:k Ĉ_kk^-1 Ĉ_k:) A†
        probability = real(_det2(Ckk))
        Z = _inv2(Ĉ_kk)
        Z = (-Z[1], -Z[2], -Z[3], -Z[4])
    else        # down: both modes empty, C' = A (Ĉ + Ĉ_:k A_k†(I - C_kk)^-1 A_k Ĉ_k:) A†
        probability = real(_det2(_one_minus(Ckk)))
        Z = _sandwich(_adjoint2(Ak), _inv2(_one_minus(Ckk)), _adjoint2(Ak))
    end
    probability > PROBABILITY_FLOOR || return nothing
    work.n_factors[candidate] = 0
    work.n_changed[candidate] = 0
    position == N && return (log(probability), 0.0, 0.0)
    rows = 2position+1:2N
    Zm = work.small_Z
    Z = _hermitian2(Z)
    Zm[1, 1] = Z[1]
    Zm[2, 2] = Z[4]
    Zm[1, 2] = Z[2]
    Zm[2, 1] = Z[3]
    _add_factors!(work, candidate, work.site_columns, Zm, 2, rows, work.update_scratch)
    @inbounds for l in position+1:N
        work.candidate_site_blocks[l, candidate] = _add2(work.site_blocks[l], _hermitian2(_factor_block(work, candidate, l, l, 1:2)))
    end
    _refresh_sites!(work, position, N, candidate)
    log_norm_change = 0.0
    if start.tilt_update_sites > 0
        log_norm_change += _update_tilt!(work, start, position, candidate)
    end
    use_pair_factor = start.partners_per_site > 0
    log_pair_factor = use_pair_factor ? _log_pair_factor!(work, start, position, candidate) : 0.0
    use_pair_factor || _candidate_pairs!(work, start, position, candidate)
    _undo_tilt!(work, candidate)
    return (log(probability), log_norm_change, log_pair_factor)
end

# the blocks of the pairs with the change of the candidate
function _candidate_pairs!(work::ParticleHoleWork, start::ParticleHoleSweepStart, position, candidate)
    factors = 1:work.n_factors[candidate]
    @inbounds for q in start.first_pair[position+1]:length(start.pairs)
        l, m = start.pairs[q]
        work.candidate_pair_blocks[q, candidate] = _add2(work.pair_blocks[q], _factor_block(work, candidate, l, m, factors))
    end
end

# a product of positive factors as mantissa × 2^exponent: no logarithm per factor, no underflow or overflow
@inline function _times(mantissa, exponent, x)
    if !(1 / PRODUCT_RANGE < x < PRODUCT_RANGE)
        f, e = frexp(x)
        x = f
        exponent += e
    end
    mantissa *= x
    if !(1 / PRODUCT_RANGE < mantissa < PRODUCT_RANGE)
        f, e = frexp(mantissa)
        mantissa = f
        exponent += e
    end
    return mantissa, exponent
end

# log F_k = log( ∏_l W_l ∏_pairs P_lm / (W_l W_m) ) for the candidate, over the sites and pairs after the position.
# W_l is the probability that the site l holds one parton, P_lm that both l and m do. (work.site_tilt holds the tilt
# of the candidate.)
function _log_pair_factor!(work::ParticleHoleWork, start::ParticleHoleSweepStart, position, candidate)
    N = length(start.sites)
    mantissa = 1.0
    exponent = 0
    @inbounds for l in position+1:N
        probability = max(work.single_probability[l, candidate], WEIGHT_FLOOR)
        work.single_probability[l, candidate] = probability
        mantissa, exponent = _times(mantissa, exponent, probability)
    end
    _candidate_pairs!(work, start, position, candidate)
    @inbounds for q in start.first_pair[position+1]:length(start.pairs)
        l, m = start.pairs[q]
        Al = work.site_tilt[l]
        Am = work.site_tilt[m]
        pair_probability = _pair_probability(_sandwich(Al, work.candidate_site_blocks[l, candidate], Al), _sandwich(Am, work.candidate_site_blocks[m, candidate], Am), _sandwich(Al, work.candidate_pair_blocks[q, candidate], Am))
        mantissa, exponent = _times(mantissa, exponent, max(pair_probability, WEIGHT_FLOOR) / (work.single_probability[l, candidate] * work.single_probability[m, candidate]))
    end
    return log(mantissa) + exponent * log(2.0)
end

# One Newton step of the tilt (step 3) for the candidate, on the sites not drawn yet with the largest mean isospin.
# Returns the log of the change of the norm. In the comments, S are these sites and V their columns.
function _update_tilt!(work::ParticleHoleWork{T}, start::ParticleHoleSweepStart{T}, position, candidate) where {T}
    N = length(start.sites)
    n = min(start.tilt_update_sites, N - position)
    kk = 2n
    nc = _isospin_components(T)
    nk = nc * n
    tilt_sites = view(work.tilt_sites, 1:n)
    _select_largest!(tilt_sites, work.squared_isospin, position+1:N, n)
    rows = 2position+1:2N
    V = work.update_columns
    factors = 1:work.n_factors[candidate]
    @inbounds for i in 1:n          # V = columns of the sites S of Ĉ for this candidate: true Ĉ[:, S] + the factors of the candidate so far
        site = tilt_sites[i]
        c0 = _cached_columns(work, site, rows)
        for c in 1:2
            j = 2site - 2 + c
            for r in rows
                x = work.tilt_columns[r, c0+c-1]
                for a in factors
                    x += work.factor_x[a, r, candidate] * conj(work.factor_y[a, j, candidate])
                end
                V[r, 2i-2+c] = x
            end
        end
    end
    # mean u and covariance K of the isospins of the sites S; the Newton step is λ = K^-1 u
    K = work.isospin_covariance
    step = work.isospin_mean
    @inbounds for i in 1:n
        site = tilt_sites[i]
        As = work.site_tilt[site]
        C = _sandwich(As, work.candidate_site_blocks[site, candidate], As)
        e = 1 - work.single_probability[site, candidate]
        u = _isospin(C)
        oi = nc * (i - 1)
        for a in 1:nc
            step[oi+a] = u[a]
            for c in 1:nc
                K[oi+a, oi+c] = (a == c) * (e + ISOSPIN_COVARIANCE_SHIFT) - u[a] * u[c]
            end
        end
        for j in 1:i-1
            other_site = tilt_sites[j]
            _write_cross_covariance!(K, oi, nc * (j - 1), _sandwich(As, (V[2site-1, 2j-1], V[2site-1, 2j], V[2site, 2j-1], V[2site, 2j]), work.site_tilt[other_site]))
        end
    end
    _cholesky_solve!(K, step, nk) || return 0.0
    largest = 0.0
    for i in 1:nk
        largest = max(largest, abs(step[i]))
    end
    # no component of the step exceeds TILT_UPDATE_LARGEST_STEP
    if largest > TILT_UPDATE_LARGEST_STEP
        for i in 1:nk
            step[i] = TILT_UPDATE_LARGEST_STEP * step[i] / largest
        end
    end
    # D = A†(E² - I)A per site with the tilt E = exp(-λ·σ/2), M = I + Ĉ_SS D, Z_b = -D M^-1, log of the norm change = log det M
    M = work.small_M
    B = work.small_B
    Zm = work.small_Z
    @inbounds for i in 1:n
        site = tilt_sites[i]
        As = work.site_tilt[site]
        tilt_squared = _tilt_block(ntuple(a -> step[nc*(i-1)+a], Val(_isospin_components(T)))..., 2)
        D = _sandwich(_adjoint2(As), (tilt_squared[1] - 1, tilt_squared[2], tilt_squared[3], tilt_squared[4] - 1), _adjoint2(As))
        for j in 1:kk
            B[j, 2i-1] = zero(T)
            B[j, 2i] = zero(T)
        end
        B[2i-1, 2i-1] = D[1]
        B[2i-1, 2i] = D[2]
        B[2i, 2i-1] = D[3]
        B[2i, 2i] = D[4]
    end
    @inbounds for j in 1:kk, i in 1:kk
        mode = 2tilt_sites[(i + 1) ÷ 2] - isodd(i)
        x = T(i == j)
        for a in 1:kk
            x += V[mode, a] * B[a, j]
        end
        M[i, j] = x
    end
    log_norm_change = _lu_solve_adjoint!(M, B, kk, work.pivots)           # B <- M†^-1 D, so Z_b = -B†
    @inbounds for j in 1:kk, i in 1:kk
        Zm[i, j] = -(conj(B[j, i]) + B[i, j]) / 2
    end
    @inbounds for i in 1:n
        site = tilt_sites[i]
        _set_tilt!(work, candidate, site, _mul2(_tilt_block(ntuple(a -> step[nc*(i-1)+a], Val(_isospin_components(T)))..., 1), work.site_tilt[site]))
    end
    new = _add_factors!(work, candidate, V, Zm, kk, rows, work.update_scratch)
    @inbounds for l in position+1:N
        work.candidate_site_blocks[l, candidate] = _add2(work.candidate_site_blocks[l, candidate], _hermitian2(_factor_block(work, candidate, l, l, new)))
    end
    _refresh_sites!(work, position, N, candidate)
    return log_norm_change
end

# Apply the collected changes to the stored matrix: its lower triangle gets pending_x pending_y†, the same numbers that
# _true_columns! adds before. Every block of columns is one product on the rows from its first column on. This is
# about 60 % of the work of a rank-2k update (syr2k), which forms both this product and its adjoint. The entries above
# the diagonal inside a block are written too and never read (_stored reads row >= column only).
function _apply_pending!(work::ParticleHoleWork, rows)
    r = work.n_pending
    if r > 0
        first_row, last_row = first(rows), last(rows)
        width = max(2, 2 * cld(length(rows), 2 * FLUSH_COLUMN_BLOCKS))
        for c0 in first_row:width:last_row
            c1 = min(c0 + width - 1, last_row)
            mul!(view(work.stored, c0:last_row, c0:c1), view(work.pending_x, c0:last_row, 1:r), _dagger(view(work.pending_y, c0:c1, 1:r)), 1.0, 1.0)
        end
    end
    work.n_pending = 0
end

# the candidate `spin` (0 = up, 1 = down) of the site at the position `position` is drawn: its changes become those of
# the sweep
function _draw_candidate!(work::ParticleHoleWork, start::ParticleHoleSweepStart, position, spin)
    N = length(start.sites)
    position == N && return
    candidate = spin + 1
    rows = 2position+1:2N
    @inbounds for l in position+1:N
        work.site_blocks[l] = work.candidate_site_blocks[l, candidate]
    end
    @inbounds for q in start.first_pair[position+1]:length(start.pairs)
        work.pair_blocks[q] = work.candidate_pair_blocks[q, candidate]
    end
    @inbounds for a in 1:work.n_factors[candidate]
        column = work.n_pending + a
        for r in rows
            work.pending_x[r, column] = work.factor_x[a, r, candidate]
            work.pending_y[r, column] = work.factor_y[a, r, candidate]
        end
    end
    work.n_pending += work.n_factors[candidate]
    _apply_tilt!(work, candidate)
    factors_per_candidate = _factors_per_candidate(start.tilt_update_sites)
    work.n_pending + factors_per_candidate > max(PARTICLE_HOLE_PENDING_RANK, factors_per_candidate) && _apply_pending!(work, rows)
end

###########################################################################################################
# Proposal: Majorana picture

#=
    The proposal in the Majorana picture. It takes the same four steps as the particle-hole picture and works for
    every GS: also for one that does not conserve Sz, and for one with complex parameters, because the matrix G = 2Γ
    of the Majorana modes is real for every GS. The site at the position k of the sweep has the modes 4k-3, ..., 4k.

    The three components of the isospin of a site have the matrices ISOSPIN_1, ISOSPIN_2, ISOSPIN_3 below: the mean of
    the component α on the site l is the sum of ISOSPIN_α .* G[site l, site l], divided by 4. This picture measures
    T = -τ: its tilt is exp(λ_l · T_l / 2) on every site, the same operator as exp(-λ_l · τ_l / 2).
=#

# ---- The GS in the Majorana picture: isospins, tilt, field and pairs ----

# the matrices of the three components of T = -τ of a site in its four Majorana modes
const ISOSPIN_1 = [0.0 1 0 0; -1 0 0 0; 0 0 0 1; 0 0 -1 0]
const ISOSPIN_2 = [0.0 0 1 0; 0 0 0 -1; -1 0 0 0; 0 1 0 0]
const ISOSPIN_3 = [0.0 0 0 1; 0 0 1 0; 0 -1 0 0; -1 0 0 0]
# the matrix of -σ^z of the spin of a site, in the same convention
const MINUS_SPIN_Z = [0.0 1 0 0; -1 0 0 0; 0 0 0 -1; 0 0 1 0]

# the order of the six entries above the diagonal of the 4 × 4 block of a site, and the place of the entry (i, j) in it
const SITE_ENTRIES = ((1, 2), (3, 4), (1, 3), (2, 4), (1, 4), (2, 3))
const SITE_ENTRY_INDEX = [0 1 3 5; 0 0 6 4; 0 0 0 2; 0 0 0 0]

# the mean of the three components of T = -τ on the site l
function _majorana_isospin_mean(G, l)
    o = 4l - 4
    return ((G[o+1, o+2] + G[o+3, o+4]) / 2, (G[o+1, o+3] - G[o+2, o+4]) / 2, (G[o+1, o+4] + G[o+2, o+3]) / 2)
end
# Pfaffian of the block of the site l: the mean of the parity (-1)^n of the site
_majorana_site_pfaffian(G, l) = (o = 4l - 4; G[o+1, o+2] * G[o+3, o+4] - G[o+1, o+3] * G[o+2, o+4] + G[o+1, o+4] * G[o+2, o+3])
# probability that the site l holds exactly one parton
_majorana_single_probability(G, l) = (1 - _majorana_site_pfaffian(G, l)) / 2

# Covariance of the isospins of two different sites l and m, written into K[kl+α, km+β]: -tr(Aᵀ_α B A_β Bᵀ) / 8 with
# the block B of G between the two sites, written out in the 2 × 2 minors of B.
function _majorana_isospin_cross_covariance!(K, kl, km, G, l, m)
    a, b = 4l - 4, 4m - 4
    @inbounds begin
        B11, B12, B13, B14 = G[a+1, b+1], G[a+1, b+2], G[a+1, b+3], G[a+1, b+4]
        B21, B22, B23, B24 = G[a+2, b+1], G[a+2, b+2], G[a+2, b+3], G[a+2, b+4]
        B31, B32, B33, B34 = G[a+3, b+1], G[a+3, b+2], G[a+3, b+3], G[a+3, b+4]
        B41, B42, B43, B44 = G[a+4, b+1], G[a+4, b+2], G[a+4, b+3], G[a+4, b+4]
        # the minors with the rows (i, j) and the columns (k, l)
        m1212 = B11 * B22 - B12 * B21
        m1234 = B13 * B24 - B14 * B23
        m3412 = B31 * B42 - B32 * B41
        m3434 = B33 * B44 - B34 * B43
        m1213 = B11 * B23 - B13 * B21
        m1224 = B12 * B24 - B14 * B22
        m3413 = B31 * B43 - B33 * B41
        m3424 = B32 * B44 - B34 * B42
        m1214 = B11 * B24 - B14 * B21
        m1223 = B12 * B23 - B13 * B22
        m3414 = B31 * B44 - B34 * B41
        m3423 = B32 * B43 - B33 * B42
        m1312 = B11 * B32 - B12 * B31
        m1334 = B13 * B34 - B14 * B33
        m2412 = B21 * B42 - B22 * B41
        m2434 = B23 * B44 - B24 * B43
        m1313 = B11 * B33 - B13 * B31
        m1324 = B12 * B34 - B14 * B32
        m2413 = B21 * B43 - B23 * B41
        m2424 = B22 * B44 - B24 * B42
        m1314 = B11 * B34 - B14 * B31
        m1323 = B12 * B33 - B13 * B32
        m2414 = B21 * B44 - B24 * B41
        m2423 = B22 * B43 - B23 * B42
        m1412 = B11 * B42 - B12 * B41
        m1434 = B13 * B44 - B14 * B43
        m2312 = B21 * B32 - B22 * B31
        m2334 = B23 * B34 - B24 * B33
        m1413 = B11 * B43 - B13 * B41
        m1424 = B12 * B44 - B14 * B42
        m2313 = B21 * B33 - B23 * B31
        m2324 = B22 * B34 - B24 * B32
        m1414 = B11 * B44 - B14 * B41
        m1423 = B12 * B43 - B13 * B42
        m2314 = B21 * B34 - B24 * B31
        m2323 = B22 * B33 - B23 * B32
        s = -0.25
        K[kl+1, km+1] = s * (m1212 + m1234 + m3412 + m3434)
        K[kl+1, km+2] = s * (m1213 - m1224 + m3413 - m3424)
        K[kl+1, km+3] = s * (m1214 + m1223 + m3414 + m3423)
        K[kl+2, km+1] = s * (m1312 + m1334 - m2412 - m2434)
        K[kl+2, km+2] = s * (m1313 - m1324 - m2413 + m2424)
        K[kl+2, km+3] = s * (m1314 + m1323 - m2414 - m2423)
        K[kl+3, km+1] = s * (m1412 + m1434 + m2312 + m2334)
        K[kl+3, km+2] = s * (m1413 - m1424 + m2313 - m2324)
        K[kl+3, km+3] = s * (m1414 + m1423 + m2314 + m2323)
    end
    return K
end

# Mean u and covariance K (lower triangle) of the isospins of the given sites: three entries per site. `regularization`
# is added to the fluctuation of every site.
function _majorana_isospin_statistics(G, sites; regularization=0.0)
    n = length(sites)
    u = zeros(3n)
    K = zeros(3n, 3n)
    for (i, l) in enumerate(sites)
        ul = _majorana_isospin_mean(G, l)
        empty_or_double = 1 - _majorana_single_probability(G, l)
        for α in 1:3
            u[3i-3+α] = ul[α]
            for β in 1:3
                K[3i-3+α, 3i-3+β] = (α == β) * (empty_or_double + regularization) - ul[α] * ul[β]
            end
        end
        for j in 1:i-1
            _majorana_isospin_cross_covariance!(K, 3i - 3, 3j - 3, G, l, sites[j])
        end
    end
    return u, K
end

#=
    The operators that give zero on the GS, as columns of a 4N × 2N matrix with orthonormal columns: the column
    (a, b) stands for the operator Σ_m (a[m] f_m + b[m] f†_m). They fix the GS, and the direct sampling starts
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

# The GS with pairing has no quasiparticle: the adjoint Σ_m (conj(u[m]) f_m + conj(v[m]) f†_m) of every operator
# that creates one gives zero.
_annihilators(parent::PairedParent) = conj(parent.quasiparticles)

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

# The GS in the Majorana picture, as the build of the start data hands it from step to step: the matrix G = 2Γ with
# the covariance matrix Γ of the GS. The sites are in their natural order.
_gaussian_state_data(parent::Union{SlaterParent,PairedParent}) = 2 .* _covariance_matrix(_annihilators(parent))

# The GS after the operator exp(X_l / 2) on every site, where X_l has the 4 × 4 matrix r_l A_l with A_l² = -1. The
# matrix `sine` holds the blocks sinh(r_l / 2) A_l and `cosine` the values cosh(r_l / 2) of the four modes of every
# site. Returns the new G and the log of the factor by which the norm of the state changes.
function _majorana_gaussian_operator(G, sine, cosine)
    denominator = lu!(Diagonal(cosine) .- sine * G)
    new = (sine .+ Diagonal(cosine) * G) / denominator
    return (new .- new') ./ 2, logabsdet(denominator)[1] / 2
end

# the tilt exp(λ_l · T_l / 2) of every site, λ = (λ_1x, λ_1y, λ_1z, λ_2x, ...)
function _majorana_tilt(G, λ)
    d = size(G, 1)
    sine = zeros(d, d)
    cosine = ones(d)
    for l in 1:d÷4
        v = (λ[3l-2], λ[3l-1], λ[3l])
        r = sqrt(sum(abs2, v))
        r == 0 && continue
        cosine[4l-3:4l] .= cosh(r / 2)
        sine[4l-3:4l, 4l-3:4l] .= (sinh(r / 2) / r) .* (v[1] .* ISOSPIN_1 .+ v[2] .* ISOSPIN_2 .+ v[3] .* ISOSPIN_3)
    end
    return _majorana_gaussian_operator(G, sine, cosine)
end

# The GS with a field (step 4): |GS⟩ -> ∏_l exp(h_l σ^z_l / 2) |GS⟩ with the Pauli matrix σ^z_l of the spin of the
# site l. `h[l]` is the field of the site l.
function _with_field(::MajoranaPicture, G, h)
    d = size(G, 1)
    sine = zeros(d, d)
    cosine = ones(d)
    for l in 1:d÷4
        h[l] == 0 && continue
        cosine[4l-3:4l] .= cosh(h[l] / 2)
        sine[4l-3:4l, 4l-3:4l] .= sinh(-h[l] / 2) .* MINUS_SPIN_Z
    end
    return _majorana_gaussian_operator(G, sine, cosine)[1]
end

# The GS after one step of the tilt (see tilt_gaussian_state). The loop there hands in λ = K⁻¹ u, with the mean u and
# the covariance K of the isospins as this picture measures them. This picture measures T = -τ, and its tilt is
# exp(λ_l · T_l / 2) on every site (see _majorana_tilt): the step that lowers the means is then -λ.
_with_tilt(::MajoranaPicture, G, λ) = _majorana_tilt(G, -λ)[1]

# Mean u and covariance K of the isospins of all sites of the GS with the matrix G: three entries per site. Only the
# lower triangle of K is filled.
function _isospin_statistics(::MajoranaPicture, G)
    u, K = _majorana_isospin_statistics(G, 1:size(G, 1)÷4)
    return u, Symmetric(K, :L)
end

# the largest mean isospin of a site of the GS with the matrix G
_largest_isospin(::MajoranaPicture, G) = maximum(maximum(abs, _majorana_isospin_mean(G, l)) for l in 1:size(G, 1)÷4)

# the matrix G of the GS with the sites in the order `sites` in which they are drawn
function _sweep_matrix(::MajoranaPicture, G, sites)
    modes = [4site - 4 + i for site in sites for i in 1:4]
    return G[modes, modes]
end

# The strength of the correlation between every two sites, for the choice of the pairs of the factor F_k (see
# _strongest_pairs). In the Majorana picture it is the sum of the squares of the entries of G between the two sites.
# For a GS that conserves Sz it is 8 times the strength of the particle-hole picture, so both pictures pick the same
# pairs.
function _pair_strengths(::MajoranaPicture, G)
    N = size(G, 1) ÷ 4
    return [sum(abs2, view(G, 4l-3:4l, 4m-3:4m)) for l in 1:N, m in 1:N]
end

# the number of up spins of every configuration: `Nup` of the state, or UP_SPINS_NOT_FIXED if the state fixes none
_up_spins(::Union{SlaterParent,PairedParent}, Nup) = something(Nup, UP_SPINS_NOT_FIXED)

# The covariance matrix Γ in the Majorana basis from which the samples are drawn without a field: that of the GS after
# the tilt of step 1 (or without it), with the sites in their natural order. A GS in the particle-hole picture draws
# from its correlation matrix and has none.
function _tilted_covariance_matrix(parent::Union{SlaterParent,PairedParent}, tilt::Bool)
    G = _gaussian_state_data(parent)
    tilt && (G = _tilted(MajoranaPicture(), G))
    return G ./ 2
end
_tilted_covariance_matrix(::ParticleHoleParent, ::Bool) = zeros(0, 0)

# Pfaffian of an antisymmetric matrix, by elimination with pivoting. The matrix is overwritten. Written out because
# the matrix is 8 × 8 and it is called once per pair and candidate, without allocation.
function _pfaffian!(A)
    n = size(A, 1)
    result = 1.0
    @inbounds for k in 1:2:n-1
        j = k + 1
        best = abs(A[k, k+1])
        for jj in k+2:n
            abs(A[k, jj]) > best && (best = abs(A[k, jj]); j = jj)
        end
        best == 0 && return 0.0
        if j != k + 1
            for r in 1:n
                A[r, k+1], A[r, j] = A[r, j], A[r, k+1]
            end
            for c in 1:n
                A[k+1, c], A[j, c] = A[j, c], A[k+1, c]
            end
            result = -result
        end
        a = A[k, k+1]
        result *= a
        for c in k+2:n, r in k+2:n
            A[r, c] += (A[k+1, r] * A[k, c] - A[k, r] * A[k+1, c]) / a
        end
    end
    return result
end

# ---- One sweep in the Majorana picture ----

"""
    MajoranaCandidate

What a candidate (spin up or down on the next site) adds to the matrix of the sites after it, as views into the
[`MajoranaWork`](@ref): the matrix changes by `site_xᵀ site_y - leftᵀ solved`, plus the rows `patch` on the modes of
the sites of the tilt update. Without a tilt update the last four fields are empty.

# Fields
- `site_x::Matrix{Float64}`, `site_y::Matrix{Float64}`: 4 rows each, from the drawn site.
- `left::TL`, `solved::TL`: The rows of the tilt update.
- `row_of_mode::TR`: For every mode the row of `patch` that belongs to it, `0` for a mode without a tilt update.
- `patch::TL`: The rows that the tilt update adds on the modes of its sites.

"""
struct MajoranaCandidate{TL<:AbstractMatrix{Float64},TR<:AbstractVector{Int}}
    # 4 rows each: the drawn site
    site_x::Matrix{Float64}
    site_y::Matrix{Float64}
    # the tilt update changes the matrix by -leftᵀ solved, plus the rows `patch` on the sites of the update
    left::TL
    solved::TL
    row_of_mode::TR
    patch::TL
end

"""
    MajoranaWork(start::MajoranaSweepStart)

The work space of one sweep in the Majorana picture: everything that the sweep writes.

The matrix of the sites not drawn yet is `G + pending_xᵀ pending_y` with rows that wait to be added (as in the
particle-hole picture, every drawn site and every tilt update changes it by a matrix of low rank). The rows are added
to `G` when their number reaches `MAJORANA_PENDING_RANK` (`_apply_pending!`). A candidate (spin up or down on the next
site) adds its own few rows, which are kept until the spin is fixed.

# Fields
- `G::Matrix{Float64}`: The matrix `G = 2Γ` without the rows that wait.
- `pending_x::Matrix{Float64}`, `pending_y::Matrix{Float64}`, `n_pending::Int`: The rows that wait, and their number.
- `site_rows::Matrix{Float64}`: The 4 rows of the site that is drawn.
- `tilt_rows::Matrix{Float64}`: The rows of the sites of the tilt update.
- `site_x`, `site_y`, `solved`, `patch`, `left`, `row_of_mode`: For each of the two candidates what it adds to the matrix, see [`MajoranaCandidate`](@ref).
- `tilt_modes::Vector{Vector{Int}}`, `has_tilt::Vector{Bool}`: For each candidate the modes of the sites of its tilt update, and whether it has one.
- `site_blocks::Matrix{Float64}`: The six entries above the diagonal of the block of every site not drawn yet.
- `candidate_site_blocks::Matrix{Float64}`: The same with the change of one candidate, kept for the pairs of `F_k`.
- `pair_blocks::Matrix{Float64}`: The 16 entries of the block between the two sites of every pair.
- `pfaffian::Vector{Float64}`, `log_single::Vector{Float64}`: For every site not drawn yet the Pfaffian of its block and the log of the probability of one parton, for the candidate that is evaluated.
- `block::Matrix{Float64}`: The 8 × 8 block of a pair of sites.
- `no_tilt::MajoranaCandidate`: The empty parts of a candidate without a tilt update.

"""
mutable struct MajoranaWork
    G::Matrix{Float64}
    # the rows that wait: the matrix is G + pending_x[1:n_pending, :]ᵀ pending_y[1:n_pending, :]
    pending_x::Matrix{Float64}
    pending_y::Matrix{Float64}
    n_pending::Int
    site_rows::Matrix{Float64}                          # the 4 rows of the site that is drawn
    tilt_rows::Matrix{Float64}                          # the rows of the sites of the tilt update
    # per candidate, see MajoranaCandidate
    site_x::Vector{Matrix{Float64}}
    site_y::Vector{Matrix{Float64}}
    solved::Vector{Matrix{Float64}}
    patch::Vector{Matrix{Float64}}
    left::Vector{Matrix{Float64}}
    row_of_mode::Vector{Vector{Int}}
    tilt_modes::Vector{Vector{Int}}
    has_tilt::Vector{Bool}
    site_blocks::Matrix{Float64}                        # the six entries of the block of every site not drawn yet
    candidate_site_blocks::Matrix{Float64}              # the same with the change of one candidate, kept for the pairs of F_k
    pair_blocks::Matrix{Float64}                        # the 16 entries of the block between the sites of every pair
    pfaffian::Vector{Float64}
    log_single::Vector{Float64}
    block::Matrix{Float64}
    no_tilt::MajoranaCandidate{Matrix{Float64},Vector{Int}}
end
function MajoranaWork(start::MajoranaSweepStart)
    N = length(start.sites)
    n_modes = 4N
    n_tilt_modes = 4max(start.tilt_update_sites, 1)
    rank = max(MAJORANA_PENDING_RANK, 2(4 + n_tilt_modes))
    per_candidate(rows) = [zeros(rows, n_modes), zeros(rows, n_modes)]
    return MajoranaWork(zeros(n_modes, n_modes), zeros(rank, n_modes), zeros(rank, n_modes), 0, zeros(4, n_modes), zeros(n_tilt_modes, n_modes),
        per_candidate(4), per_candidate(4), per_candidate(n_tilt_modes), per_candidate(n_tilt_modes), per_candidate(n_tilt_modes),
        [zeros(Int, n_modes), zeros(Int, n_modes)], [Int[], Int[]], [false, false],
        zeros(6, N), zeros(6, N), zeros(16, length(start.pairs)), zeros(N), zeros(N), zeros(8, 8),
        MajoranaCandidate(zeros(4, 0), zeros(4, 0), zeros(0, n_modes), zeros(0, n_modes), Int[], zeros(0, 0)))
end

# the sweep of every GS that does not conserve Sz
const MajoranaSamplingCache = GutzwillerSamplingCache{MajoranaPicture,Float64,MajoranaWork}
_work_space(start::MajoranaSweepStart) = MajoranaWork(start)

# the entry (a, b) of the matrix of the sweep: G plus the rows that wait
@inline function _entry(work::MajoranaWork, a, b)
    s = work.G[a, b]
    @inbounds for x in 1:work.n_pending
        s += work.pending_x[x, a] * work.pending_y[x, b]
    end
    return s
end
# the rows `rows` of the matrix over the columns `cols`
function _rows!(out, work::MajoranaWork, rows, cols)
    @inbounds for (j, c) in enumerate(cols), (i, a) in enumerate(rows)
        out[i, j] = work.G[a, c]
    end
    if work.n_pending > 0
        pending_x = rows isa AbstractRange ? view(work.pending_x, 1:work.n_pending, rows) : work.pending_x[1:work.n_pending, rows]   # BLAS needs a strided matrix
        mul!(out, transpose(pending_x), view(work.pending_y, 1:work.n_pending, cols), 1.0, 1.0)
    end
    return out
end
# add the rows that wait to G, from the mode `from` on, and make G exactly antisymmetric again
function _apply_pending!(work::MajoranaWork, from)
    work.n_pending == 0 && return
    n = size(work.G, 1)
    mul!(view(work.G, from:n, from:n), transpose(view(work.pending_x, 1:work.n_pending, from:n)), view(work.pending_y, 1:work.n_pending, from:n), 1.0, 1.0)
    @inbounds for c in from:n
        work.G[c, c] = 0.0
        for a in c+1:n
            v = (work.G[a, c] - work.G[c, a]) / 2
            work.G[a, c] = v
            work.G[c, a] = -v
        end
    end
    work.n_pending = 0
end
# the rows `x` (with the sign `sign`) and `y` on the columns `cols` join the rows that wait
function _append!(work::MajoranaWork, x, y, cols, sign)
    n_rows = size(x, 1)
    n_pending = work.n_pending
    @inbounds for (j, c) in enumerate(cols), i in 1:n_rows
        work.pending_x[n_pending+i, c] = sign * x[i, j]
        work.pending_y[n_pending+i, c] = y[i, j]
    end
    work.n_pending = n_pending + n_rows
end

# what the candidate adds to the entry (a, b) of the matrix of the sites after it (modes counted from the first of them)
@inline function _change(candidate::MajoranaCandidate, a, b)
    x = candidate.site_x
    y = candidate.site_y
    @inbounds v = x[1, a] * y[1, b] + x[2, a] * y[2, b] + x[3, a] * y[3, b] + x[4, a] * y[4, b]
    left = candidate.left
    solved = candidate.solved
    @inbounds for i in axes(left, 1)
        v -= left[i, a] * solved[i, b]
    end
    if !isempty(candidate.row_of_mode)
        @inbounds i = candidate.row_of_mode[a]
        i > 0 && (v += candidate.patch[i, b])
    end
    return v
end

# The log of the factor F_k of a candidate, from the single sites and the pairs after the position. The sites after it
# are counted from it here (the l-th site after the position is the site l); the column of a pair in `pair_blocks` is
# its place in the list of all pairs. The six entries of every site with the change of the candidate are kept in
# `candidate_site_blocks`: the pairs read them from there and compute only the block between their two sites.
function _log_pair_factor!(work::MajoranaWork, candidate::MajoranaCandidate, start::MajoranaSweepStart, position)
    sites_left = length(start.sites) - position
    pfaffian = work.pfaffian
    log_single = work.log_single
    site_blocks = work.site_blocks
    candidate_site_blocks = work.candidate_site_blocks
    result = 0.0
    @inbounds for l in 1:sites_left
        o = 4l - 4
        e = ntuple(i -> site_blocks[i, l] + _change(candidate, o + SITE_ENTRIES[i][1], o + SITE_ENTRIES[i][2]), 6)
        for i in 1:6
            candidate_site_blocks[i, l] = e[i]
        end
        pfaffian[l] = e[1] * e[2] - e[3] * e[4] + e[5] * e[6]
        log_single[l] = log(max((1 - pfaffian[l]) / 2, WEIGHT_FLOOR))
        result += log_single[l]
    end
    block = work.block
    @inbounds for q in start.first_pair[position+1]:length(start.pairs)
        l, m = start.pairs[q] .- position
        ol, om = 4l - 4, 4m - 4
        for i in 1:4, j in i+1:4
            v = candidate_site_blocks[SITE_ENTRY_INDEX[i, j], l]
            block[i, j] = v
            block[j, i] = -v
            v = candidate_site_blocks[SITE_ENTRY_INDEX[i, j], m]
            block[4+i, 4+j] = v
            block[4+j, 4+i] = -v
        end
        for i in 1:4
            block[i, i] = 0.0
            block[4+i, 4+i] = 0.0
        end
        for i in 1:4, j in 1:4
            v = work.pair_blocks[4(j-1)+i, q] + _change(candidate, ol + i, om + j)
            block[i, 4+j] = v
            block[4+j, i] = -v
        end
        both_single = (1 - pfaffian[l] - pfaffian[m] + _pfaffian!(block)) / 4
        result += log(max(both_single, WEIGHT_FLOOR)) - log_single[l] - log_single[m]
    end
    return result
end

# back to the beginning of the sweep
function _reset!(work::MajoranaWork, start::MajoranaSweepStart)
    copyto!(work.G, start.matrix)
    work.n_pending = 0
    return work
end

# Before the candidates of the site at the position `position`: its rows, and the blocks of the sites and of the pairs
# after it. The two candidates share them.
function _prepare_site!(work::MajoranaWork, start::MajoranaSweepStart, position)
    N = length(start.sites)
    sites_left = N - position
    _rows!(view(work.site_rows, :, 1:4(sites_left+1)), work, 4position-3:4position, 4position-3:4N)
    @inbounds for l in 1:sites_left, i in 1:6
        o = 4position + 4l - 4
        work.site_blocks[i, l] = _entry(work, o + SITE_ENTRIES[i][1], o + SITE_ENTRIES[i][2])
    end
    pairs = start.pairs
    @inbounds for q in start.first_pair[position+1]:length(pairs)
        l, m = pairs[q]
        for j in 1:4, i in 1:4
            work.pair_blocks[4(j-1)+i, q] = _entry(work, 4l - 4 + i, 4m - 4 + j)
        end
    end
    return
end

# The candidate `spin` (0 = up, 1 = down) for the site at the position `position`. Returns nothing if its probability
# is below PROBABILITY_FLOOR, else the log of its probability, the log of the change of the norm by the tilt update,
# and the log of F_k (0 without the factor).
function _evaluate_candidate!(work::MajoranaWork, start::MajoranaSweepStart, position, spin)
    N = length(start.sites)
    sites_left = N - position
    d = 4sites_left
    candidate = spin + 1
    rows = work.site_rows
    s = spin == 0 ? -1.0 : 1.0
    # the block of the site with the measurement of this spin, and its Pfaffian
    k12 = rows[1, 2] + s
    k13 = rows[1, 3]
    k14 = rows[1, 4]
    k23 = rows[2, 3]
    k24 = rows[2, 4]
    k34 = rows[3, 4] - s
    pfaffian = k12 * k34 - k13 * k24 + k14 * k23
    probability = -pfaffian / 4
    probability > PROBABILITY_FLOOR || return nothing
    work.has_tilt[candidate] = false
    sites_left == 0 && return log(probability), 0.0, 0.0
    x = view(work.site_x[candidate], :, 1:d)
    y = view(work.site_y[candidate], :, 1:d)
    @inbounds for c in 1:d
        g1, g2, g3, g4 = rows[1, c+4], rows[2, c+4], rows[3, c+4], rows[4, c+4]
        x[1, c] = g1
        x[2, c] = g2
        x[3, c] = g3
        x[4, c] = g4
        y[1, c] = (-k34 * g2 + k24 * g3 - k23 * g4) / pfaffian
        y[2, c] = (k34 * g1 - k14 * g3 + k13 * g4) / pfaffian
        y[3, c] = (-k24 * g1 + k14 * g2 - k12 * g4) / pfaffian
        y[4, c] = (k23 * g1 - k13 * g2 + k12 * g3) / pfaffian
    end
    drawn(a, b) = x[1, a] * y[1, b] + x[2, a] * y[2, b] + x[3, a] * y[3, b] + x[4, a] * y[4, b]
    log_norm_change = 0.0
    if start.tilt_update_sites > 0
        # the sites with the largest isospin after the site is drawn
        squared_isospin = zeros(sites_left)
        @inbounds for l in 1:sites_left
            o = 4l - 4
            e = ntuple(i -> work.site_blocks[i, l] + drawn(o + SITE_ENTRIES[i][1], o + SITE_ENTRIES[i][2]), 6)
            squared_isospin[l] = ((e[1] + e[2]) / 2)^2 + ((e[3] - e[4]) / 2)^2 + ((e[5] + e[6]) / 2)^2
        end
        n = min(start.tilt_update_sites, sites_left)
        sites = zeros(Int, n)
        _select_largest!(sites, squared_isospin, 1:sites_left, n)
        m = 4n
        modes = [4l - 4 + i for l in sites for i in 1:4]
        tilt_rows = view(work.tilt_rows, 1:m, 1:d)
        _rows!(tilt_rows, work, modes .+ 4position, 4position+1:4N)
        mul!(tilt_rows, transpose(work.site_x[candidate][:, modes]), y, 1.0, 1.0)
        own = zeros(m, m)
        for i in 1:m, j in 1:m
            own[i, j] = (tilt_rows[i, modes[j]] - tilt_rows[j, modes[i]]) / 2
        end
        # one Newton step for the tilt of these sites
        u, K = _majorana_isospin_statistics(own, 1:n; regularization=ISOSPIN_COVARIANCE_SHIFT)
        F = cholesky!(Symmetric(K, :L); check=false)
        if issuccess(F)
            λ = -(F \ u)
            λ .*= min(1.0, TILT_UPDATE_LARGEST_STEP / max(maximum(abs, λ), WEIGHT_FLOOR))
            cosine = ones(m)
            sine = zeros(m, m)
            for i in 1:n
                v = (λ[3i-2], λ[3i-1], λ[3i])
                r = sqrt(sum(abs2, v))
                r == 0 && continue
                cosine[4i-3:4i] .= cosh(r / 2)
                sine[4i-3:4i, 4i-3:4i] .= (sinh(r / 2) / r) .* (v[1] .* ISOSPIN_1 .+ v[2] .* ISOSPIN_2 .+ v[3] .* ISOSPIN_3)
            end
            # the tilted matrix is g + E patch - leftᵀ solved, with the rows E of the sites of the update
            solved = view(work.solved[candidate], 1:m, 1:d)
            patch = view(work.patch[candidate], 1:m, 1:d)
            left = view(work.left[candidate], 1:m, 1:d)
            mul!(solved, sine, tilt_rows, -1.0, 0.0)
            @inbounds for c in 1:d, i in 1:m
                patch[i, c] = (cosine[i] - 1) * tilt_rows[i, c]
                left[i, c] = -tilt_rows[i, c]
            end
            for (i, mode) in enumerate(modes)
                solved[i, mode] += cosine[i] - 1
                for (j, other) in enumerate(modes)
                    patch[i, other] += sine[i, j]
                end
            end
            factorization = lu(solved[:, modes] + I)
            ldiv!(factorization, solved)
            for i in 1:m, j in 1:m
                left[j, modes[i]] += patch[i, modes[j]]
            end
            row_of_mode = view(work.row_of_mode[candidate], 1:d)
            fill!(row_of_mode, 0)
            for (i, mode) in enumerate(modes)
                row_of_mode[mode] = i
            end
            work.tilt_modes[candidate] = modes
            work.has_tilt[candidate] = true
            log_norm_change = logabsdet(factorization)[1] / 2
        end
    end
    start.partners_per_site > 0 || return log(probability), log_norm_change, 0.0
    return log(probability), log_norm_change, _log_pair_factor!(work, _candidate(work, candidate, d), start, position)
end

# what the candidate adds to the matrix, as views into the work space
function _candidate(work::MajoranaWork, candidate, d)
    work.has_tilt[candidate] || return MajoranaCandidate(work.site_x[candidate], work.site_y[candidate], work.no_tilt.left, work.no_tilt.solved, work.no_tilt.row_of_mode, work.no_tilt.patch)
    m = length(work.tilt_modes[candidate])
    return MajoranaCandidate(work.site_x[candidate], work.site_y[candidate], view(work.left[candidate], 1:m, 1:d), view(work.solved[candidate], 1:m, 1:d),
        view(work.row_of_mode[candidate], 1:d), view(work.patch[candidate], 1:m, 1:d))
end

# the candidate `spin` of the site at the position `position` is drawn: its rows become those of the sweep
function _draw_candidate!(work::MajoranaWork, start::MajoranaSweepStart, position, spin)
    N = length(start.sites)
    position == N && return
    candidate = spin + 1
    d = 4(N - position)
    cols = 4position+1:4N
    modes = work.has_tilt[candidate] ? work.tilt_modes[candidate] : Int[]
    m = length(modes)
    work.n_pending + 4 + m > size(work.pending_x, 1) && _apply_pending!(work, 4position + 1)
    _append!(work, view(work.site_x[candidate], :, 1:d), view(work.site_y[candidate], :, 1:d), cols, 1.0)
    if work.has_tilt[candidate]
        # the rows `patch` go into G itself; only -leftᵀ solved waits
        patch = work.patch[candidate]
        @inbounds for c in 1:d, (i, mode) in enumerate(modes)
            work.G[4position+mode, 4position+c] += patch[i, c]
        end
        _append!(work, view(work.left[candidate], 1:m, 1:d), view(work.solved[candidate], 1:m, 1:d), cols, -1.0)
    end
    return
end

###########################################################################################################
# Glue to sampling

# the sweep of one sample: the start data of the state and a work space of its own (see sample_ρr in sampling.jl)
_direct_sampling_cache(state::GutzwillerProjectedState, order) = GutzwillerSamplingCache(get_sweep_start(state, order))
