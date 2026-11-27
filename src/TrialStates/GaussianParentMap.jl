#=
    GaussianParentMap.jl — parent map of the exact Gaussian optimiser (option B): from an optimal pure
    Gaussian state Γ* (`optimize_gaussian_state`) to mean-field parameters η of a production quadratic
    family `H_BdG_func(η, N)`, such that `GaussianState(H_BdG_func, N; η, parity_sector, target_state,
    target_Sz, n_flavours)` reproduces Γ* (target_state = 0 unless Γ* is an excited state of every parent, map5). Every returned η has been verified by building that state.

    Conventions (those of ExactGaussianOptimization.jl, checked in map1/logs/conv_check.log):
        W = 2Γ, k = transform_H_to_majorana_qq(H_BdG) (real antisymmetric), h = ∂E/∂Γ = _hfb_scale()·k
        (= k/4, also for complex H). For [h, W] = 0 the matrix R = w'(W·h)w (w: the +1 eigenvectors of iW,
        i.e. the annihilators of which Γ is the vacuum) has the eigenvalues σ_k = ±ε_k/2, and occupying the
        k-th of its eigenmodes in Γ changes the energy of the BdG Hamiltonian by 2σ_k. Γ is the BdG vacuum
        (its ground state) ⇔ R ≻ 0; Γ is the lowest state of its parity sector ⇔ the two smallest σ add to
        a positive number. The production builder (`get_Γ_from_H_BdG`) returns for target_state = t the state
        with the mod(parity + parity_vac, 2) + 2t lowest quasiparticles occupied (with target_Sz: the t-th state
        of its Sz-sector ladder).
    Written 2026-11-18 (map1); acceptance changed in map2; map3 (review_map1 findings D1-D5): builder-state
    merit for the commutant search, gap-based null space, total-energy gate with a computed round-off scale,
    Frobenius cap, fixed offset coefficient, Sz tolerances derived from the acceptance, purification of Γ.
    map4 (review_map2 findings D1-D3 and minor items): energies without H's constant, the cap from the gate's
    quadratic-model bound at Γ (λmin of rounding_floor_test), the closest admissible commutant element
    (first-order ΔΓ) and selection across candidates by margin/gate tier, then ≥ 2× closeness, offsets against the family's absolute scale, a concave
    stage 1b, keyword validation, field refusals, snapping near-real complex η, silenced Sz warnings.
    map5 (rebase onto the fix10 optimiser, EGO 8015b976): energy_factor 16 -> 3 from the measured fix10 evaluator
    error, the cap from Γp's certified convergence (Δconv), no energy tier in the parent order, a 1e-10 round-off
    floor on the 2× closeness rule; review_map3 findings: the null-space ceiling from the input's stationarity
    (F1), excited builder targets target_state = t (F2), a verified pairing snap for tiny complex pairing (F3), the
    map's numerics at a fixed BLAS thread count and a noise-free parent order with a conditioning guard (F4, F5),
    lambda_min > 0, a note for tiny λmin.
=#

"""
    ParentNotRepresentable(msg, result)

Thrown by [`parent_parameters`](@ref) (with `throw_on_failure = true`) when no candidate parent passed
the checks and the round trip, or when Γ itself is not a valid (real, pure) covariance matrix. `result` is
the NamedTuple that `throw_on_failure = false` would have returned (`verified = false`, `η = nothing`, the
reason and the numbers of every attempt in `attempts`).
"""
struct ParentNotRepresentable <: Exception
    msg::String
    result::NamedTuple
end
Base.showerror(io::IO, e::ParentNotRepresentable) = print(io, "ParentNotRepresentable: ", e.msg)

const _PARENT_CANDIDATES = (:hfb, :commutant, :flatband)

# Ω H_qq Ω' of a qp-ordered 2N×2N matrix: purely imaginary (= i k/2) iff H is a Hermitian BdG matrix
function _majorana_complex(H::AbstractMatrix)
    n = size(H, 1); N = n ÷ 2
    perm = zeros(Int, n); perm[1:2:n] = 1:N; perm[2:2:n] = N+1:n
    Ω = kron(I(N), _Ω0)
    return Ω * Matrix{ComplexF64}(H)[perm, perm] * Ω'
end

# Real-affine family H(η) = H(0) + Σ_j c_j ∂_j H, j over the real directions (Re ηₐ, and Im ηₐ for complex
# η), in the Majorana picture k(η) = K0 + G c with G stored on the support of the generators.
# The offset K0 = k(H(0)) is split into its part in the span of the generators, G c0, and the rest K0perp:
# offset = :none (K0 = 0), :in_span (K0perp = 0: the family is linear in η + c0) or :outside.
struct _ParentFamily
    f::Function
    N::Int
    S::Type                       # element type of η
    nη::Int
    dirs::Vector{Tuple{Int,Bool}} # (index a, imaginary part?) of each real direction
    support::Vector{Int}          # linear indices into the 2N×2N Majorana matrix
    G::Matrix{Float64}            # length(support) × length(dirs)
    K0::Matrix{Float64}           # Majorana generator of the offset H(0)
    has_offset::Bool              # K0 ≠ 0
    Ur::Matrix{Float64}           # orthonormal basis of the span of the generators (support space)
    T::Matrix{Float64}            # generator coefficients c = T y of the basis element U_r y
    σ::Vector{Float64}            # singular values of G
    rank::Int
    offset::Symbol                # :none, :in_span, :outside
    c0::Vector{Float64}           # G c0 = the part of K0 in the span of the generators
    K0perp::Matrix{Float64}       # K0 - G c0 (dense; zero unless offset = :outside)
    scale::Float64                # map4 (D3): ‖G‖_F/√(#dirs), the RMS Frobenius norm of the generator of a unit η-direction
    offset_norm::Float64          # ‖K0‖_F (also when it is below the round-off and the offset counts as :none)
end

# BdG structure of a qp-ordered matrix: Hermitian and Ω H Ω' purely imaginary
function _bdg_structure_error(H::AbstractMatrix)
    M = _majorana_complex(H)
    return max(maximum(abs, H - H'; init = 0.0), maximum(abs, real.(M); init = 0.0))
end

# dense 2N×2N matrix with the support vector v placed on fam.support
function _embed_support(fam_support::Vector{Int}, n2::Int, v::AbstractVector)
    K = zeros(n2, n2)
    for (r, i) in enumerate(fam_support)
        K[i] = v[r]
    end
    return K
end

function _parent_family(H_BdG_func::Function, N::Int, ηt::AbstractVector; sz = nothing, affine_rtol::Real = 1e-10,
                        rank_rtol::Real = 1e-10, rng = Random.Xoshiro(20261118))
    S = eltype(ηt)
    (S <: AbstractFloat || S <: Complex{<:AbstractFloat}) ||
        throw(ArgumentError("the template η must have a floating-point (real or complex) element type, got $S"))
    n = length(ηt)
    e = zeros(S, n)
    H0 = _family_eval_raw(H_BdG_func, e, N)
    scale0 = max(1.0, maximum(abs, H0; init = 0.0))
    b0 = _bdg_structure_error(H0)
    b0 <= affine_rtol * scale0 || throw(ArgumentError("H_BdG_func(0, N) is not a Hermitian BdG matrix [T D; D† -Tᵀ] (error $b0)"))
    K0 = Q_transform(H0)
    dirs = Tuple{Int,Bool}[]
    for a in 1:n
        push!(dirs, (a, false))
        S <: Complex && push!(dirs, (a, true))
    end
    entries = Dict{Tuple{Int,Int},ComplexF64}()
    cols = Vector{Vector{Tuple{Int,Float64}}}(undef, length(dirs))
    n2 = 2N
    for (j, (a, isim)) in enumerate(dirs)
        e[a] = isim ? S(im) : one(S)
        dH = _family_eval_raw(H_BdG_func, e, N) .- H0
        e[a] = zero(S)
        sc = max(1.0, maximum(abs, dH; init = 0.0))
        herr = maximum(abs, dH - dH'; init = 0.0)
        herr <= affine_rtol * sc || throw(ArgumentError("∂H/∂$(isim ? "Im " : "")η[$a] is not Hermitian (error $herr)"))
        if sz !== nothing
            cerr = maximum(abs, dH .* (transpose(sz) .- sz); init = 0.0)
            cerr <= affine_rtol * sc || throw(ArgumentError(
                "the family does not conserve Sz: ‖[∂H/∂$(isim ? "Im " : "")η[$a], Ŝz]‖ = $cerr (n_flavours > 1 requires an Sz-conserving family; the production builder throws otherwise)"))
        end
        _majorana_entries!(entries, dH, N)
        col = Tuple{Int,Float64}[]
        for ((r, c), v) in entries
            abs(real(v)) <= affine_rtol * sc || throw(ArgumentError(
                "∂H/∂$(isim ? "Im " : "")η[$a] is not a BdG matrix [T D; D† -Tᵀ] (Majorana real part $(abs(real(v))))"))
            hv = 2 * imag(v)
            abs(hv) > 1e-14 * sc && push!(col, ((c - 1) * n2 + r, hv))
        end
        cols[j] = col
    end
    if sz !== nothing
        cerr = maximum(abs, H0 .* (transpose(sz) .- sz); init = 0.0)
        cerr <= affine_rtol * scale0 || throw(ArgumentError("the offset H(0) of the family does not conserve Sz (error $cerr)"))
    end
    support = sort!(unique!(Int[i for col in cols for (i, _) in col]))
    row = Dict(i => r for (r, i) in enumerate(support))
    G = zeros(length(support), length(dirs))
    for (j, col) in enumerate(cols), (i, v) in col
        G[row[i], j] += v
    end
    F = svd(G)
    σ = F.S
    rk = isempty(σ) ? 0 : count(>(rank_rtol * σ[1]), σ)
    Ur = F.U[:, 1:rk]
    T = F.V[:, 1:rk] * Diagonal(1 ./ σ[1:rk])
    n0 = norm(K0)
    fscale = isempty(G) ? 0.0 : norm(G) / sqrt(length(dirs))
    # map4 (D3): an offset counts only above the round-off of the family's own entries (affine_rtol relative to the
    # generators of a unit η, ‖G‖_F); below it, it is ignored by the search (`:none`; the production state built
    # with it is what is verified). Before, any n0 > 0 counted (review_map2: a round-off offset made normalize_to throw).
    has_offset = n0 > affine_rtol * max(norm(G), floatmin())
    z0 = isempty(support) || !has_offset ? zeros(rk) : transpose(Ur) * K0[support]
    c0 = isempty(support) || !has_offset ? zeros(length(dirs)) : T * z0
    K0perp = !has_offset ? zeros(n2, n2) : K0 .- _embed_support(support, n2, Ur * z0)
    offset = !has_offset ? :none : (norm(K0perp) <= affine_rtol * n0 ? :in_span : :outside)
    offset === :outside || (K0perp = zeros(n2, n2))
    fam = _ParentFamily(H_BdG_func, N, S, n, dirs, support, G, K0, has_offset, Ur, T, σ, rk, offset, c0, K0perp,
                        fscale, n0)
    _check_affine(fam, H0; affine_rtol, rng)
    return fam
end

Q_transform(H) = transform_H_to_majorana_qq(Matrix{ComplexF64}(H))

function _family_eval_raw(f, η, N)
    # map4: an error of the family itself (e.g. a template of the wrong length) is reported as an ArgumentError
    H = try
        f(η, N)
    catch err
        throw(ArgumentError("H_BdG_func(η, $N) threw for a template η of length $(length(η)) and element type $(eltype(η)): " *
                            first(sprint(showerror, err), 300)))
    end
    size(H) == (2N, 2N) || throw(DimensionMismatch("H_BdG_func(η, $N) returned a $(size(H)) matrix, expected $(2N)×$(2N)"))
    return Matrix{ComplexF64}(H)
end

# dense Majorana generator of the family element with generator coefficients c (offset included)
function _family_k(fam::_ParentFamily, c::AbstractVector; offset::Real = 1.0)
    K = offset .* fam.K0
    v = fam.G * c
    for (r, i) in enumerate(fam.support)
        K[i] += v[r]
    end
    return K
end

# η of the generator coefficients c
function _eta_from_coefficients(fam::_ParentFamily, c::AbstractVector)
    η = zeros(fam.S, fam.nη)
    for (j, (a, isim)) in enumerate(fam.dirs)
        η[a] += isim ? fam.S(im * c[j]) : fam.S(c[j])
    end
    return η
end
_coefficients_from_eta(fam::_ParentFamily, η) =
    [isim ? imag(η[a]) : real(η[a]) for (a, isim) in fam.dirs]

# Numerical affinity test: at random η (three scales) H(η) must equal H(0) + Σ ∂_jH c_j entry by entry
# (as complex Majorana matrices, i.e. as full Dirac matrices).
function _check_affine(fam::_ParentFamily, H0; affine_rtol, rng)
    for s in (1.0, 3.7, -0.6)
        η = s .* randn(rng, fam.S, fam.nη)
        Hp = _family_eval_raw(fam.f, η, fam.N)
        Mp = _majorana_complex(Hp .- H0)
        pred = _family_k(fam, _coefficients_from_eta(fam, η); offset = 0.0)
        sc = max(1.0, maximum(abs, Mp; init = 0.0), maximum(abs, pred; init = 0.0))
        err = max(maximum(abs, 2 .* imag.(Mp) .- pred; init = 0.0), maximum(abs, real.(Mp); init = 0.0))
        err <= affine_rtol * sc || throw(ArgumentError(
            "H_BdG_func is not (real-)affine in η: at a random η (scale $s) H(η) differs from " *
            "H(0) + Σ ∂H/∂η·η by $err (relative $(err / sc)); the parent map needs an affine family " *
            "(production treats families as affine, see majorana_derivative_entries)"))
    end
    return nothing
end

# Least-squares representation of the Majorana matrix Kt in the family, K0 + G c = λ Kt with the offset's
# coefficient fixed at 1. Returns (c, λ, relative residual), all on dense matrices:
# - offset :none or :in_span: λ = 1 (an in-span offset is absorbed: c = c' - c0); residual = the part of
#   Kt outside the span of the generators, ‖Kt - P Kt‖/‖Kt‖.
# - offset :outside: the part of the parent outside the span is K0perp (coefficient 1), so λ is fixed by
#   matching it: λ = ⟨Kt⊥, K0perp⟩/‖Kt⊥‖² (Kt⊥ = Kt - P Kt); residual ‖K0perp - λKt⊥‖/max(λ‖Kt‖, ‖K0perp‖)
#   (1 if Kt has no positive component along K0perp: the fixed offset cannot be matched).
# map3: before, an in-span offset gave λ ≈ round-off and the residual ‖·‖/(λ‖Kt‖) ≈ 1e14 (review_map1 edges.log).
function _family_fit(fam::_ParentFamily, Kt::AbstractMatrix)
    nKt = norm(Kt)
    nc = length(fam.dirs)
    nKt > 0 || return (zeros(nc), 1.0, Inf)
    n2 = 2fam.N
    yk = transpose(fam.Ur) * Kt[fam.support]
    Kpar = _embed_support(fam.support, n2, fam.Ur * yk)
    if fam.offset === :outside
        Ktp = Kt .- Kpar
        a2 = sum(abs2, Ktp)
        ab = dot(Ktp, fam.K0perp)
        n0p = norm(fam.K0perp)
        λ = (a2 > (1e-12 * nKt)^2 && ab > 0) ? ab / a2 : 1.0
        res = (a2 > (1e-12 * nKt)^2 && ab > 0) ? norm(fam.K0perp .- λ .* Ktp) / max(λ * nKt, n0p) : 1.0
        c = fam.T * (λ .* yk) .- fam.c0
        return (c, λ, res)
    end
    c = fam.T * yk .- fam.c0
    return (c, 1.0, norm(Kt .- Kpar) / nKt)
end

# ---------------------------------------------------------------------------------------------------
# Commutant coordinates: z = y (rank r; offset :none or :in_span) or z = (y, τ) (offset :outside), the element
# U_r y + τ K0perp/‖K0perp‖. All coordinate directions are orthonormal in the Frobenius norm.
# ---------------------------------------------------------------------------------------------------
_n_commutant_coords(fam::_ParentFamily) = fam.rank + (fam.offset === :outside ? 1 : 0)

function _commutant_k(fam::_ParentFamily, z::AbstractVector)
    r = fam.rank
    K = _embed_support(fam.support, 2fam.N, fam.Ur * z[1:r])
    fam.offset === :outside && (K .+= (z[r+1] / norm(fam.K0perp)) .* fam.K0perp)
    return K
end

function _commutant_coords(fam::_ParentFamily, K::AbstractMatrix)
    z = transpose(fam.Ur) * K[fam.support]
    fam.offset === :outside && (z = vcat(z, dot(K, fam.K0perp) / norm(fam.K0perp)))
    return z
end

# The linear map z ↦ wᵀ k(z) w (w: eigenvectors of iW with eigenvalue +1; [k, W] = 0 ⇔ wᵀkw = 0), as a real
# matrix A on the upper triangle (Re, Im). Returns its singular values s (ascending), the right singular
# vectors V (same order) and A. Singular values are relative commutators of unit-norm elements.
function _family_commutant(fam::_ParentFamily, w::AbstractMatrix)
    N = fam.N; n2 = 2N
    iu = [(k, l) for l in 1:N for k in 1:l-1]
    nr = length(iu)
    upper(C) = (v = [C[k, l] for (k, l) in iu]; vcat(real.(v), imag.(v)))
    A = zeros(2nr, length(fam.dirs))
    rows = [(i - 1) % n2 + 1 for i in fam.support]
    colsK = [(i - 1) ÷ n2 + 1 for i in fam.support]
    for j in axes(fam.G, 2)
        nz = findall(!iszero, view(fam.G, :, j))
        isempty(nz) && continue
        C = transpose(w[rows[nz], :]) * Diagonal(fam.G[nz, j]) * w[colsK[nz], :]
        A[:, j] = upper(C)
    end
    Ay = A * fam.T
    fam.offset === :outside && (Ay = hcat(Ay, upper(transpose(w) * (fam.K0perp ./ norm(fam.K0perp)) * w)))
    m, nc = size(Ay)
    F = svd(Ay; full = m < nc)
    s = vcat(F.S, zeros(max(nc - length(F.S), 0)))
    order = sortperm(s)
    return (s = s[order], V = F.V[:, order], A = Ay)
end

# Null-space dimension from the singular values s (ascending): the uppermost index d with s[d] ≤ ceiling and
# s[d+1] ≥ gap·max(s[d], floor) (a clear gap; the floor keeps exact zeros, ~1e-16, from making a gap between
# exact and stationarity-level null directions); all of s if s[end] ≤ ceiling; 0 if there is no clear gap.
function _commutant_dimension(s::AbstractVector; ceiling::Real, gap::Real, floor::Real = 1e-14)
    isempty(s) && return 0, NaN
    s[end] <= ceiling && return length(s), Inf
    d, ratio = 0, NaN
    for k in 1:length(s)-1
        s[k] <= ceiling || break
        q = s[k+1] / max(s[k], floor)
        q >= gap && ((d, ratio) = (k, q))
    end
    return d, ratio
end

# maximiser (Nelder–Mead) of a scale-invariant function f on R^d
function _nelder_mead_max(f, x0::Vector{Float64}, step::Real; maxiter::Int = 4000, ftol::Real = 1e-13)
    n = length(x0)
    X = [copy(x0) for _ in 1:n+1]
    for i in 1:n
        X[i+1][i] += step
    end
    F = [f(x) for x in X]
    for _ in 1:maxiter
        p = sortperm(F; rev = true); X = X[p]; F = F[p]
        F[1] - F[end] <= ftol && break
        c = sum(X[1:n]) ./ n
        xr = c .+ (c .- X[end]); fr = f(xr)
        if fr > F[1]
            xe = c .+ 2 .* (c .- X[end]); fe = f(xe)
            fe > fr ? (X[end] = xe; F[end] = fe) : (X[end] = xr; F[end] = fr)
        elseif fr > F[n]
            X[end] = xr; F[end] = fr
        else
            xc = fr > F[end] ? c .+ 0.5 .* (xr .- c) : c .+ 0.5 .* (X[end] .- c)
            fc = f(xc)
            if fc > max(fr, F[end])
                X[end] = xc; F[end] = fc
            else
                for i in 2:n+1
                    X[i] = X[1] .+ 0.5 .* (X[i] .- X[1]); F[i] = f(X[i])
                end
            end
        end
    end
    i = argmax(F)
    return X[i] ./ norm(X[i]), F[i]
end

# ---------------------------------------------------------------------------------------------------
# Builder-state merits in the frame of Γ (map3, D1). For a commutant element with R = w'(W·h)w, the eigenmodes
# of R are annihilators of which Γ is the vacuum; occupying a set S of them changes the energy by 2Σ_S σ_k, the
# parity by |S| and (Sz-conserving element and Γ) Sz by Σ_S Q_k/2, Q_k = 4σ^{Sz}_k (integer; σ^{Sz}: the same
# construction for Ŝz). Γ is the builder's state (the lowest state of its parity sector, and of its Sz sector
# with target_Sz) iff G = min over nonempty S with |S| even (and Σ_S Q_k = 0) of Σ_S σ_k is positive; G is
# then half the gap to the next state of the sector. The builder's margin (as in `_classify`) is
# min(ε_min, gap)/ε_max = min(min|σ|, G)/max|σ|.
# ---------------------------------------------------------------------------------------------------
struct _MeritFrame
    blocks::Vector{Vector{Matrix{ComplexF64}}}  # blocks[j][b]: element j of the basis restricted to charge block b
    charges::Vector{Int}                         # Q of each block (0 without Sz)
end

function _merit_frame(Rs::Vector{<:AbstractMatrix}, Rsz)
    if Rsz === nothing
        return _MeritFrame([[Matrix{ComplexF64}(R)] for R in Rs], [0])
    end
    F = eigen(Hermitian((Rsz + Rsz') ./ 2))
    q = round.(Int, 4 .* F.values)
    qs = sort!(unique(q))
    B = [F.vectors[:, q .== Qb] for Qb in qs]
    return _MeritFrame([[Bb' * R * Bb for Bb in B] for R in Rs], qs)
end

# min over nonempty S with |S| even and Σ_S Q = 0 of Σ_S σ (Inf if no such S): DP over the charge blocks,
# taking the n smallest σ of each block (optimal for given counts)
function _sector_gap(vals::Vector{Vector{Float64}}, Q::Vector{Int})
    span = sum(abs(Q[b]) * length(vals[b]) for b in eachindex(vals))
    W = 2span + 1; off = span + 1
    cur = fill(Inf, W, 2, 2)          # (charge + off, parity + 1, nonempty + 1)
    cur[off, 1, 1] = 0.0
    for b in eachindex(vals)
        P = vcat(0.0, cumsum(sort(vals[b])))
        nxt = fill(Inf, W, 2, 2)
        for ci in 1:W, p in 1:2, e in 1:2
            c = cur[ci, p, e]
            isfinite(c) || continue
            for n in 0:length(vals[b])
                cj = ci + n * Q[b]
                1 <= cj <= W || continue
                pj = (p - 1 + n) % 2 + 1
                ej = (e == 2 || n > 0) ? 2 : 1
                v = c + P[n+1]
                v < nxt[cj, pj, ej] && (nxt[cj, pj, ej] = v)
            end
        end
        cur = nxt
    end
    return cur[off, 1, 2]
end

# (margin merit m, gap merit g, vacuum merit v, raw gap G) of the element Σ x_j (basis element j). G (not
# normalised) is concave in x: a minimum, over the admissible occupation counts, of sums of smallest eigenvalues of
# the blocks of a matrix linear in x (Ky Fan); G/max|σ| is therefore quasi-concave only where it is ≥ 0.
function _builder_merits(fr::_MeritFrame, x::AbstractVector)
    nb = length(fr.charges)
    vals = Vector{Vector{Float64}}(undef, nb)
    for b in 1:nb
        M = sum(x[j] .* fr.blocks[j][b] for j in eachindex(x))
        vals[b] = isempty(M) ? Float64[] : eigvals(Hermitian((M + M') ./ 2))
    end
    σall = reduce(vcat, vals)
    S = isempty(σall) ? 0.0 : maximum(abs, σall)
    S > 0 || return (-3.0, -3.0, -3.0, -Inf)
    G = _sector_gap(vals, fr.charges)
    emin = minimum(abs, σall)
    m = G > 0 ? min(emin, G) / S : G / S
    g = isfinite(G) ? G / S : 2.0
    return (m, g, minimum(σall) / S, G)
end

# Spectral data of a candidate k with respect to Γ: commutator residual, signed quasiparticle energies
# (eigenvalues of w'(W·h)w, = ±ε/2), production energies ε, the builder's zero-mode cut.
function _candidate_spectrum(H_BdG::AbstractMatrix, W::AbstractMatrix, w::AbstractMatrix)
    K = Q_transform(H_BdG)
    h = _hfb_scale() .* K
    comm = norm(K * W - W * K) / max(norm(K), floatmin())
    R = w' * (W * h) * w
    σ = eigvals(Hermitian((R + R') ./ 2))
    E0 = eigvals(Hermitian(Matrix{ComplexF64}(H_BdG)))
    a = sort(abs.(E0))
    ε = [(a[2k-1] + a[2k]) / 2 for k in 1:length(a)÷2]     # ascending
    cut = zero_mode_threshold(E0)
    n_cut = count(<=(cut), abs.(E0)) ÷ 2
    return (; comm, σ = sort(σ; by = abs), ε, cut, n_cut)
end

# The builder's rule applied to the signed spectrum, its gap to the next state of the sector and the margin
# (computed from the production BdG spectrum and, with target_Sz, from the production DP)
function _classify(sp, H_BdG, parity::Int, target_Sz, n_flavours::Int)
    σ = sp.σ                                   # sorted by |σ|
    εmin, εmax = sp.ε[1], sp.ε[end]
    nneg = count(<(0), σ)
    kind = nneg == 0 ? :vacuum : (nneg == 1 && σ[1] < 0 ? :lowest_flip : :not_ground)
    gap = Inf
    gap_error = ""
    t = 0
    if target_Sz === nothing
        if kind === :lowest_flip
            gap = length(sp.ε) > 1 ? sp.ε[2] - sp.ε[1] : Inf
        elseif kind === :not_ground && all(<(0), view(σ, 1:nneg))
            # map5 (review_map3 F2): the nneg lowest quasiparticles occupied = the builder's target_state
            # t = nneg ÷ 2 (it fills mod(parity + parity_vac, 2) + 2t modes by energy); the state is unique iff the
            # next mode lies clearly above the last occupied one
            kind = :excited
            t = nneg ÷ 2
            gap = nneg < length(sp.ε) ? sp.ε[nneg+1] - sp.ε[nneg] : Inf
        end
    elseif kind !== :vacuum
        # the builder's DP in the Sz sector: energy difference of its first and second state
        kind = :sector
        try
            Hh = Hermitian(Matrix{ComplexF64}(H_BdG))
            E, M = bogoliubov(Hh)
            M = align_bogoliubov_to_Sz(Hh, E, M, n_flavours)
            pv = getParity(get_Γ0_from_H_BdG(Hh))
            Nq = length(E) ÷ 2
            o0 = select_occ_ref_by_target_Sz(M, E, parity, pv, target_Sz, 0, n_flavours)
            # map4: only the energy of the builder's second state is needed here; its "target_state=1 reference
            # is degenerate" warnings concern target_state = 1 itself (not used by the map) and are silenced
            o1 = try
                Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
                    select_occ_ref_by_target_Sz(M, E, parity, pv, target_Sz, 1, n_flavours)
                end
            catch
                nothing
            end
            gap = o1 === nothing ? Inf : sum(o1 .* E[1:Nq]) - sum(o0 .* E[1:Nq])
        catch err
            gap = 0.0
            gap_error = first(sprint(showerror, err), 200)
        end
    end
    margin = εmax > 0 ? min(εmin, gap) / εmax : 0.0
    return (; kind, gap, margin, εmin, εmax, gap_error, t)
end

# pure state nearest W (sign function of iW), exactly antisymmetric; and the +1 eigenvectors of iW
function _purify_W(W::AbstractMatrix)
    F = eigen(Hermitian(im .* W))
    Wp = real.(-im .* (F.vectors * Diagonal(sign.(F.values)) * F.vectors'))
    Wp = (Wp .- transpose(Wp)) ./ 2
    N = size(W, 1) ÷ 2
    return Wp, F.vectors[:, N+1:2N]
end

"""
    parent_parameters(Γ, H_BdG_func, N; η, H=nothing, parity_sector=nothing, target_state=nothing,
                      target_Sz=nothing, n_flavours=1, normalize_to=nothing, min_margin=1e-3,
                      Γ_tol=1e-8, energy_factor=3, energy_tol=nothing, ΔΓ_cap=1e-4, lambda_min=nothing,
                      Sz_tol=nothing, fit_rtol=1e-6, commutant_rtol=1e-6, commutant_gap=100,
                      max_commutant_dim=24, offset_max_scale=1e3, candidates=(:hfb, :commutant, :flatband),
                      affine_rtol=1e-10, throw_on_failure=true, seed=20261118, blas_threads=1) -> NamedTuple

Parent map of the exact Gaussian optimiser: mean-field parameters `η` of the quadratic family
`H_BdG_func(η, N)` (the production constructor's family; any range) such that the production state

    GaussianState(H_BdG_func, N; η, parity_sector, target_state, target_Sz, n_flavours)

(with the returned `target_state`, 0 unless stated) reproduces the covariance matrix `Γ` (QNfP convention, real, `(2Γ)² = -1`, e.g. the `Γ` of
`optimize_gaussian_state`).

**Usage: always build with the returned fields, `target_state = r.target_state` included.** The parent of an
odd-parity optimum can be an excited target of the builder (flux-π/2 L = 4: `target_state = 1`, a note says
so); `GaussianState(...; η = r.η)` with the default `target_state = 0` then builds a different state
(‖ΔΓ‖_F = 2, 2.2e12 eps·E_scale higher, review_map4 misc.log). A refusal reports `target_state` as passed
(`nothing` if not passed). What "reproduces" means is stated under "Acceptance": without the energy
Hamiltonian `H`, Γ_b = Γ to `Γ_tol` (for exact inputs only: an optimiser output is stationary only to its
precision, ~1e-7, and is refused without `H`, e.g. 0 of the 13 odd-parity optima of review_map2 — pass `H` for
such inputs); with `H`, the built state is not resolvably higher in energy than Γ and lies within the cap. The
energy gate is one-sided: for a Γ that is resolvably NOT converged, the returned parent's state can be lower in
energy than Γ (typically the HFB fixed point nearby) as long as it lies within the cap — the map then returns a
better state, not Γ (review_map2 pert.log: Γ* rotated by 2e-6 gave Γ_b 1e-7 from Γ*, 1.4e-6 from the input).
The keyword `η` is a template: only its length and element type are used (`Float64` → real η; `ComplexF64` →
complex η, with Re and Im parts as independent real directions; other element types throw).

# The target
Γ is checked (real to 1e-10, antisymmetric and pure to 1e-8 in max-abs) and replaced by Γp, the pure state
nearest to it (W_p = the sign function of W = 2Γ, from the eigenvectors of iW); everything below (ΔΓ, E, Sz,
parity) refers to Γp. `purification_ΔΓ` = max|Γp - Γ| (≤ 5e-15 at the fix-6 optima). The map does not
otherwise modify Γ (no polishing towards stationarity).

# What is returned
On success: `(verified = true, η, parity_sector, target_state, target_Sz, n_flavours, candidate,
fit_residual, commutator_residual, ΔΓ, ΔΓ_frobenius, ΔΓ_input, ΔE_total, ΔE_per_site, criterion, ΔΓ_cap,
ΔΓ_cap_bound, ΔΓ_cap_gate, ΔE_convergence, lambda_min, probe_status, Γ_tol, energy_tol, energy_resolution, energy_factor,
gate_fraction, purification_ΔΓ, ε_min, ε_max, margin, min_margin, low_margin, cut_ratio,
n_builder_zero_modes, state, offset, scale_ratio, offset_pinned, commutant_k, commutant_pick, predicted_ΔΓ,
pairing_snapped, real_subfamily, commutant_dim, commutant_svals, commutant_gap_ratio, commutant_hfb_added, attempts, notes)`.
- `candidate`: `:hfb`, `:commutant` or `:flatband` (below); `commutant_pick` ∈ `:margin`, `:closest`,
  `:energy` (map6); `pairing_snapped`/`real_subfamily` (map6): the returned η is the D = 0 / Im η = 0 variant
  (below; a note).
- Γ_b is the builder's state: the Γ of the production `GaussianState` built here with the returned η and
  fields (what a PPEPS run receives). `ΔΓ` = max|Γ_b - Γp| (max-abs; an imaginary part counts),
  `ΔΓ_frobenius` = ‖Γ_b - Γp‖_F, `ΔΓ_input` = max|Γ_b - Γ|; with `H`: `ΔE_total` = E(Γ_b) - E(Γp) (SIGNED;
  negative: Γ_b is lower) and `ΔE_per_site` = ΔE_total/sites, sites = N/n_flavours (`missing` without `H`).
  Both ΔΓ norms and ΔE are always reported.
- `criterion`: `:energy` (`H` given) or `:exact` (no `H`); `ΔΓ_cap` (the cap applied), `ΔΓ_cap_bound` (the
  keyword), `ΔΓ_cap_gate` (the gate's quadratic-model bound, or missing), `ΔE_convergence` (Δconv, below), `lambda_min`, `probe_status` (where
  it came from: `:positive`/`:flat`/`:negative`/`:unresolved` from `rounding_floor_test`, `:given`),
  `Γ_tol`, `energy_tol` (TOTAL energy), `energy_resolution` (= eps·E_scale), `energy_factor`,
  `gate_fraction` = ΔE_total/energy_tol: the thresholds that were applied (`missing` where not).
- `ε_min`, `ε_max`: quasiparticle energies of `H_BdG_func(η, N)`; `state`: `:vacuum` (Γ is the BdG
  vacuum), `:lowest_flip` (vacuum with the lowest quasiparticle occupied: the builder's state when the
  vacuum has the other parity), `:excited` (map5: the n lowest quasiparticles occupied, n ≥ 2: the builder's
  `target_state` = n ÷ 2 state; returned in `target_state`, the PEPS run must pass it to `GaussianState`) or
  `:sector` (target_Sz: the builder's lowest state of the sector);
  `margin` = min(ε_min, gap to the next state of the sector the builder chooses from; for `:excited` the gap
  between the last occupied and the first empty quasiparticle) / ε_max;
  `low_margin` = margin < 1e-2 (also a note); `cut_ratio` = the builder's zero-mode cut
  (`zero_mode_threshold`) / ε_max; `n_builder_zero_modes` = number of modes below that cut (0 for every
  returned η). `offset` = how the family's offset H(0) enters (`:none`, `:in_span`, `:outside`);
  `scale_ratio` = ‖G c‖_F/‖G‖_F (c: the real coefficients of η, G: the generators of a unit η; ≈ 1 at the
  template normalisation ‖η‖ = √length(η)); `offset_pinned` = an `:outside` offset sets the parent's scale
  (scale_ratio < 1e-3; also a note).
- `commutant_*`: the subspace searched by `:commutant` and, for a `:commutant` parent, the nested subspace `k`,
  the pick (`:margin` or `:closest`, below) and its first-order `predicted_ΔΓ` (`missing` otherwise).
- `attempts`: one NamedTuple per tried candidate element with its numbers and the reason it was rejected.

# Acceptance: what "verified" means (checked here for every returned η)
The production state with the returned η and fields is built; its covariance matrix Γ_b is judged.
- **`H` given** (`criterion = :energy`): accepted iff
  `ΔE_total = E(Γ_b) - E(Γp) ≤ energy_tol` (one-sided: a lower energy is fine) AND
  `‖Γ_b - Γp‖_F ≤ ΔΓ_cap` (Frobenius; see "The cap"). `Γ_tol` is not used.
  Energies are those of H without its constant (the optimiser's `_without_constant`: the constant cancels in
  ΔE, and kept it added eps·|constant| of round-off; map4: before, H.constant = 1e4 refused an exact parent at
  193 eps·E_scale and ±1e6 accepted only by the sign of the rounding, review_map2 kw.log).
  `energy_tol` (TOTAL energy) defaults to `energy_factor·eps·E_scale`, E_scale = Σ|terms| of the Wick
  energy at Γp (`_energy_term_scale`, the round-off scale of E used by `rounding_floor_test`). Default
  `energy_factor` = 3 (map5, for the fix10 evaluator, EGO 8015b976; map4 had 16 for the fix5–fix9 evaluator,
  whose noise was ~10× larger). Measured at the 35 fix-6 optima, the 35 fix10 re-optimisations of the same starts
  (fix10/results/B) and the 17 odd-parity optima regenerated with fix10 (L = 4–12; map5/logs/noise5_*.log,
  map5/logs/sim.log): the error of the map's ΔE_total = E(Γ_b) - E(Γp) against the exact (BigFloat, fix10/bigE.jl)
  difference, over all 1044 builder-state parents the map builds there (gate opened): std 0.14–0.17 eps·E_scale,
  mean -0.03 to -0.01, max |.| 0.43; single evaluations at 12 decorrelated neighbours of each point (rotations by
  τ = 1e-4): std ≤ 0.18, max |.| 0.26. A noise-only tolerance would be 4σ + |bias| ≈ 0.7. But a parent can lie
  above Γp by what Γp's own convergence leaves open: the optimiser certifies Γp only to its resolvable level
  floor_factor·δE = 4 eps·E_scale (δE = eps·E_scale at all 87 points), and the exact ΔE of the parents the map
  returns reaches 2.22 eps·E_scale (odd L = 6 s6; ≤ 0.66 at the fix10 35). 3 lies between: accepted ⇒ exact ΔE ≤
  3 + 0.43 < 4δE, so the gate never accepts a parent the optimiser would resolve as higher than Γp, and 3 ≥ the
  largest exact ΔE of a returned parent there plus 4σ (2.22 + 0.68). Over the 1044 parents, measured ≤ 3 and exact ≤ 3
  agree for every one (no false accept, no false refusal). The gate is honest but not lossless near 3: over the
  195 odd-parity inputs of review_map3 (their fix8 and fix10 versions, map5/rev3/logs) returned parents reach exact
  2.83 and measured 0.97·energy_tol; one parent at exact 2.94 measured 3.01 and was refused (zero-flux L = 6 s24,
  fix8 input); the acceptance's closed-shell case 6 (quadratic H, degenerate shell) has exact 2.41, measured 2.92
  (error 0.51, above the 0.43 at the optima), accepted (map5/c6big.jl). With 2 the odd L = 6 s6 parent (measured 2.18) is
  refused and its replacement changes with the evaluation noise in 8% of simulated draws (sim.log). So "accepted"
  means: E(Γ_b) is not above E(Γp) by more than the optimiser's own resolution. `gate_fraction` reports how close
  a parent is to the gate (values below, from map5/acc/logs). Error budget (map6, review_map4 V7): the reference
  is Γp, the Float64 purification of the input, and "exact" above is the BigFloat difference against that same
  Γp; taking instead the BigFloat purification of the input as reference shifts the exact ΔE by −1.05 to +1.03
  eps·E_scale (review_map4 gate_pur.log), a shift of the reference, not an error of the gate. The largest
  measured-vs-exact error seen is 0.51 (case 6 above); review_map4 found one accept at measured 2.904, exact
  3.182 (π-flux L = 6 s26: above 3, within 3.51). So: accepted ⇒ exact ΔE (vs Γp) ≤ 3 + 0.51 = 3.51 < 4δE on
  every input measured, and a parent at exact 2.5–3.5 can go either way, depending on the evaluation's
  round-off (the parent selection below avoids such parents when one clear of the gate exists).
  **The cap.** In the quadratic model at the minimum Γ0 near Γp (curvature ≥ λmin along every direction, with
  ‖Γ(τ) - Γ‖_F = τ for a unit horizontal generator, map4/dev/cap35.log), a state with E - E(Γ0) ≤ δ lies within
  √(2δ/λmin) of Γ0. Γp lies at most Δconv above E(Γ0) (field `ΔE_convergence`): Δconv = max(energy_tol, 4δE,
  dE_star) from `rounding_floor_test(H, Γp)` (dE_star: the largest decrement of its models, Inf when it does not
  certify Γp, then the cap is the hard bound, noted; 4δE: the optimiser's resolvable level), or
  max(energy_tol, 4·eps·E_scale) with the keyword `lambda_min` (the caller's certificate). Every Γ_b that passes
  the gate has E(Γ_b) - E(Γ0) ≤ Δconv + energy_tol, so ‖Γ_b - Γp‖_F ≤ √(2Δconv/λmin) + √(2(Δconv + energy_tol)/λmin)
  =: `ΔΓ_cap_gate`. The cap applied is min(`ΔΓ_cap`, `ΔΓ_cap_gate`): it removes what the gate already excludes
  where the quadratic model holds, so it binds only where it does not — another basin or a degenerate level at
  the same energy (a distinct state differs by O(1)), or flat directions. λmin is the lowest curvature found by
  `rounding_floor_test(H, Γp)` (its Lanczos probe; status `:positive`), or the keyword `lambda_min` (e.g. the
  optimiser's certificate, which saves that test). Without a positive λmin (`:flat`, `:negative`,
  `:unresolved`, the test failing) the cap is the hard bound `ΔΓ_cap` (default 1e-4, ≪ the O(1) distance to a
  distinct state; noted). A positive but tiny λmin (≤ 1e-8; review_map3: 1e-11–9e-11 at U(1)-breaking optima,
  their Goldstone direction, reported `:positive`) makes the quadratic-model bound far exceed `ΔΓ_cap`: the cap
  is then the hard bound, with a note saying why. Values (map5 final acceptance, map5/acc/logs): at the 35 fix-6
  optima (λmin 0.24 at L = 6 to 0.074 at L = 12) 1.8e-6 (L = 6), 3.1e-6 (L = 8), 4.8e-6 (L = 10), 6.9–7.6e-6
  (L = 12), where the returned parents lie at ≤ 9.4e-7 (≤ 0.14 of it), gate_fraction −1.2 to 0.27 (the same at
  the 35 fix10 optima: ≤ 3.0e-7, 0 to 0.35); at the 17 odd-parity optima regenerated with fix10 (L = 4–12,
  λmin 2.6e-4–1.9e-3) 3.5e-5–4.4e-5, where the returned parents lie at 5.0e-11–5.7e-6 with gate_fraction
  −0.69 to 0.73 (map6, map6/logs/final8/acc), identical at caller BLAS 1, 2, 4 (case_odd17.log THR lines);
  over the 195 review_map3 inputs (fix10 versions) and the 281 review_map4 inputs (map6/logs/final8/covB_*,
  covC_*) 1.1e-6–4.4e-5 where λmin is resolved, the hard 1e-4 at the Goldstone/flat ones, parents at ≤ 1.1e-5,
  gate_fraction ≤ 0.83 (exact ΔE ≤ 2.53 eps·E_scale; map5: 0.97). (map3's fixed 3e-6 refused odd parents at
  3.1–3.9e-6 that pass the gate.)
- **No `H`** (`criterion = :exact`): accepted iff `ΔΓ = max|Γ_b - Γp| ≤ Γ_tol` (default 1e-8).
Also checked for every returned η:
1. No quasiparticle energy at or below the builder's zero-mode cut (`zero_mode_threshold`: if some
   |ε| < 1e-4·ε_max the builder lumps them into a zero-mode subspace, with the cut in the middle of the gap
   above them; its state there depends on the eigensolver basis) and `margin ≥ min_margin` (default 1e-3,
   10× the builder's 1e-4 zero-mode ceiling). The margin contains ε_min although a single quasiparticle
   changes the parity and so is no excitation of the parity-fixed state: it keeps every energy 10× above the
   builder's ceiling. This is conservative: a parent with 1e-4 < ε_min/ε_max < 1e-3 and a large in-sector
   gap is refused (review_map2: class D, ε_min/ε_max = 8e-4, in-sector gap 0.24·ε_max). `low_margin = true`
   (margin < 1e-2) flags parents whose state may respond strongly to η: to first order ∂Γ_b/∂η is set by
   the in-sector excitation energies (pairs of quasiparticles, ≥ the margin·ε_max when the gap sets the
   margin), not by ε_min (when ε_min sets the margin the response can be much smaller than 1/margin,
   review_map2 zm_t1.log).
2. With `target_Sz`: Γ_b has sharp Sz (max|[Ŝz, W_b]| ≤ 1e-10) equal to target_Sz (to 1e-8).
3. The returned η is exactly the one that was verified (including `normalize_to` and a snapped Im η, below).
Not guaranteed: that the map succeeds whenever some η exists (`:hfb` and `:flatband` are single
candidates; `:commutant` searches the stated nested subspaces, locally where stated), or anything about the
excited states beyond the builder's `target_state` rule. BLAS threads (map5, review_map3 F4): the map runs its
numerics at `blas_threads` (default 1) BLAS threads and restores the caller's setting afterwards, so η, the
pick and every decision are the same whatever thread count the caller uses (review_map3 cmp_cov.log: with the
caller's threads, map4 returned a different η in 13 of 74 cases, Δη up to 0.44, ‖ΔΓ_b‖ ≤ 3.7e-6, through
½-tier and 2× flips on rounding noise; map5: identical at 1, 2 and 4, map5/rev3/logs/cmp5.log). With
`blas_threads = nothing` the caller's setting is used; then η of a `:commutant` parent (Nelder–Mead on
floating-point merits) and a decision within round-off of a threshold can differ between thread counts
(map5, 195 odd inputs at 1/2/4: 1 decision and 3 picks differed per input set, all at near-gate attempts).
The BLAS count is a process-wide setting (map6, review_map4 V6): while any call runs, every task of the process
uses the pinned count; concurrent calls (julia -t n) share one pin under a lock — the first sets it and saves the
caller's count, the last one out restores it (map5 left 1 behind when two calls overlapped); concurrent calls
asking for different counts all run at the first one's. Cost (map5/map6 logs, 1 thread): ≤ 10 s for most odd
inputs up to L = 12, up to ~150 s (π-flux L = 12, several nested subspaces, energy scans); without `H` on the
2×2-parton families 22–81 s (review_map3).

# Candidates (`candidates` selects and orders them; unknown symbols throw)
With `H` every listed candidate is tried (map4, D2) and every verified parent (all picks of all nested
subspaces) enters the selection (map6, review_map4 V2: `_select_parent`): (a) target_state = 0 parents before
excited ones; (b) parents clear of the gate (E(Γ_b) - E(Γp) ≤ energy_tol - 0.5 eps·E_scale) before near-gate ones —
whether a parent at 2.5–3.5 eps·E_scale passes depends on round-off, i.e. on the machine (review_map4: zero-flux
L = 6 s20 returned 2.71 over a verified -0.60); (c) dominated parents are dropped: b dominates a if b's margin
and ‖Γ_b - Γp‖_F are at least as good (equal up to 1e-6 relative) and one is better by ≥ 25 % (review_map4: 21
of 211 returned odd parents were dominated, e.g. NNN L = 6 s13 margin 0.0105 at 5.29e-7 over 0.0548 at 4.85e-7;
a 5 % version let a commutant parent 7 % closer at 3 % less margin displace h_HFB at one of the 35 even optima);
(d) among the rest, taken in
order (candidates in order; within `:commutant` k ascending, the `:margin`, `:closest`, `:energy` picks), a later
one replaces the current choice b iff (map5, review_map3 F4/F5; only noise-free quantities): (1) it has
target_state = 0 and b not; else (2) it has margin ≥ 1e-2 (not `low_margin`) and b not; else (3) with both alike,
it is closer to Γp in ‖Γ_b - Γp‖_F (both taken ≥ 1e-10, round-off) by at least 2× while keeping at least half of
b's margin, or by at least 10× whatever its margin. Energies enter only through the gate and the coarse filter
(b) (map4 had a gate_fraction ≤ ½ tier within `:commutant`, a second noisy line inside the gate and the source of
thread-dependent picks). Rationale for (d): every
verified parent reproduces Γ within the gate and the cap, so closeness far inside them is no reason to give up
an earlier, better-conditioned parent (at the 35 optima the closest commutant parents lie at 0.55–0.96 of the
h_HFB parent's distance with ε_min down to 0.05 of its ε_min; returning the closest switched all 35 in a first
map4 run; review_map3 stab.log: map4 returned margin 1.05e-2 over a verified 5.59e-2 for a 2× gain), while a
parent with a low margin is replaced by a better one when one exists. `notes` lists the verified candidates.
Without `H` (every verified parent reproduces Γ to Γ_tol) the first candidate in order with a verified parent is
returned.
- `:hfb` (needs `H::GaussianEnergyHamiltonian`): the HFB matrix h = ∂E/∂Γ at Γp, written in the family
  by least squares (offset coefficient 1); accepted only if its relative residual is ≤ `fit_rtol`, Γ is the
  builder's state of it (`:vacuum`, `:lowest_flip`, `:excited` with target_state = t, or `:sector` with
  target_Sz) with margin, and the round trip passes. At a stationary point [h, Γ] = 0, but Γ need not be the builder's state of h (local minima,
  pairing, degenerate levels; the odd-parity t-V optima occupy a quasiparticle of h that is not its lowest):
  that is tested, not assumed. (An optimum can also be an excited state of every commuting element of the
  family: the U(1)-breaking odd-parity optimum of the flux-π/2 model at L = 4 occupies the two lowest
  quasiparticles of its h; map4 refused it (no element of its commutant has it as the builder's lowest
  state); map5 (review_map3 F2) returns h with target_state = 1, which the builder fills exactly so
  (review_map3 ts1.log: ‖Γ_b - Γ*‖_F 6.7e-8). With `target_state = t` given only that t is accepted;
  `target_state = nothing` (default) accepts any t, preferring t = 0 (order above). With target_Sz only t = 0.
  When the occupied quasiparticles are not the lowest ones (flux-π/2 L = 6 s4: the second lowest occupied) no
  target_state of the builder is Γ: refused.) `fit_rtol` (default 1e-6) only decides whether h is "in" the family: at a
  converged optimum the part of h outside it is at the level of the stationarity, whereas genuinely missing
  terms (complex hoppings, NNN Fock terms) are O(1e-2–1).
- `:commutant`: elements of the family that commute with Γ, searched for the builder's state.
  * Subspace: the singular values s of z ↦ [k(z), W] on unit-norm elements (orthonormal coordinates of the
    generators' span, plus the offset's part outside it) are computed; the null space is spanned by the
    singular vectors below the uppermost clear gap: the largest d with s_d ≤ the null ceiling and
    s_{d+1} ≥ `commutant_gap`·max(s_d, 1e-14) (default 100). The ceiling (map5, review_map3 F1) is
    max(`commutant_rtol`, 1e3·ρ) with `H`, ρ = ‖wᵀ h_HFB w‖/‖h_HFB‖ the input's stationarity in the units of s
    (the null values scale with it: ≤ 317ρ over the 190 odd-parity optima of review_map3, the first non-null value
    ≥ 8.9e3ρ there, map5/rev3/diag_s_*.log; the absolute 1e-6 of map4 cut genuine 1-dimensional commutants of
    zero-flux L = 6 optima with s_2 = 1.1–2.0e-6, s_3 = 1.4e-2, review_map3 more_zf6.log), `commutant_rtol`
    (default 1e-6) without `H` (the exact criterion needs ‖[k, Γ]‖ ≲ Γ_tol anyway). With `H`, if the family's
    projection of h_HFB has a relative commutator ≤ the ceiling but does not lie in that span, h_HFB itself is
    added (`commutant_hfb_added`) and only the null-level elements of the enlarged span are searched: those
    with relative commutator ≤ ν = 10·max(s_d, that of h_HFB) (a part orthogonal to the null space has a
    commutator ≥ s_{d+1}, so it can enter only with about h_HFB's weight; this set is not convex). The
    searched set is reported: `commutant_dim` (number of spanning elements), `commutant_svals` (the smallest
    d + 4 values), `commutant_gap_ratio` (s_{d+1}/s_d), and in the attempt `commutant_null_level` (ν, or
    missing). The search below is run on the nested subspaces spanned by the k smallest singular vectors,
    k = 1..min(d, `max_commutant_dim`) (each with h_HFB added as above, ν then set by s_k; with d larger only
    k ≤ `max_commutant_dim` is searched, noted). map6 (review_map4 V5): if ρ > 1e-6 (Γ far from stationary,
    e.g. an optimiser stopped by maxiter: ρ 5.5e-4–1.8e-2) 1e3·ρ would reach the non-null values (≥ 3.4e-3 at
    converged optima), make d the whole family (156 at L = 6) and cost up to 20 min before a refusal: the
    ceiling is then capped at 1e-3 and a note/the refusal says that Γ is not converged.
  * Search, in the frame of Γ: for an element with R = w'(W·h)w, Γ is the builder's state iff the
    smallest energy of an admissible excitation, G = min Σ_S σ over nonempty sets S of eigenmodes of R with
    |S| even (parity) and, with target_Sz, zero total Sz charge, is positive; the margin is then
    min(ε_min, 2G)/ε_max (as for `:vacuum`, `:lowest_flip` and `:sector` in the checks above). With
    d = 1 both signs of the single element are evaluated (exhaustive). With d ≥ 2: first G/max|σ| is
    maximised (Nelder–Mead with restarts). G is concave (a minimum of sums of smallest eigenvalues of a
    matrix linear in the element), so G/max|σ| is quasi-concave only where it is ≥ 0: a maximum ≤ 0 found
    there may be local. map5: with d = 2 (e.g. one null element plus h_HFB at k = 1) the span is a circle of
    directions (the merits are scale-invariant), which is then scanned at 720 angles plus a Nelder–Mead polish,
    so "none found at the null level" there no longer rests on random starts (it decided zf L6 s33 of review 3,
    fix10 input: still refused, no direction of the circle at the null level has Γ as the builder's state).
    If none > 0 is found, the concave G(x) - c‖x‖² (c: the largest |eigenvalue| of the
    basis elements) is maximised over the whole span (with an :outside offset: over the scale cone below,
    also convex; the null-level condition of an added h_HFB, which is not convex, is dropped for this test).
    It has no local maxima other than the global one, and its maximum is > 0 iff some element of the span has
    G > 0 (≤ 1e-14·c counts as 0: then G/max|σ| ≲ 2e-7 ≪ min_margin everywhere): a maximum ≤ 0 is a refusal stating that no element of the span has Γ as its builder's state (up to
    the convergence of Nelder–Mead, which is not proven); a maximum > 0 that is not at the null level, with
    none found there, is refused as "none found" (local search on a non-convex set). Then the margin
    (not quasi-concave because of ε_min) is maximised locally from that point, from the maximiser of
    λ_min(R)/max|λ(R)|, from h_HFB, the flat band and axis/random starts (pick `:margin`).
  * map4 (D2): the closest element. The margin maximiser need not be close to Γ: commuting directions with a
    commutator at the null level (~1e-7, the optimiser's stationarity) enter Γ_b divided by the
    excitation energies. To first order, with R = UΛU' and C = wᵀhw (the pair-creation part of the element,
    0 iff it commutes with W), ‖Γ_b - Γ‖_F = 2√(Σ_{i<j} |(UᵀCU)_ij/(λ_i + λ_j)|²) (`predicted_ΔΓ`; it matches
    the built ΔΓ_F to ≲ 1% at the odd-parity optima, map4/dev/odd_attempts7.log). With d ≥ 2 this is minimised
    locally (Nelder–Mead) over the elements with margin ≥ 1.05e-2 (≥ 1.05·`min_margin` if the margin maximiser
    stays below 1.05e-2; the buffer keeps the result off both thresholds), from the margin and gap maximisers and
    the admissible starts (pick `:closest`). Both picks of every nested subspace are verified.
  * map6 (review_map4 V1): the energy-aware fallback. Neither pick uses the energy, and both can fail the gate
    while other admissible elements pass it (zero-flux L = 6 s13: picks at 3.31–440 eps·E_scale, s33: 4.21 and
    74300, while 23 and 35 of 156 directions of the 2-d null space lie ≤ 3 exact, best 1.13 and 0.82; review_map4
    better1/2.log). With `H` and d ≤ 6, when no pick of the subspace passes the gate clear of it (ΔE ≤
    energy_tol - 0.5 eps·E_scale), the span is scanned deterministically (d = 2: 720 angles; d = 3: 2000
    Fibonacci-sphere points; d = 4–6: 500d directions from the seeded generator); directions with margin ≥ the
    closest pick's threshold, gap merit > 0, at the null level, in the offset cone and with first-order
    ‖ΔΓ‖_F ≤ cap are built and gated (≤ 240, evenly spaced in scan order). Returned (pick `:energy`): among those
    well inside the gate (ΔE ≤ energy_tol - 1.5 eps·E_scale; if none, clear of it, ≤ energy_tol - 0.5), the
    non-dominated ones, the closest with margin ≥ 1e-2 (else the closest); if none is clear, the accepted one
    with the lowest E(Γ_b); else a refusal with the lowest ΔE found. The energy enters here only through these
    coarse bands and as a last resort (cost: the scan adds up to ~110 s at L = 6, mostly the builds).
  * The candidate's parent: with `H` all verified picks enter the selection above, without `H` the one with
    the largest margin. map6 (map6/logs/final8): the 17 odd-parity parents above (fix10 inputs) have margin
    1.22e-2–7.0e-2; over the 195 review_map3 inputs (fix10 versions) 191 are verified (6 h_HFB, 4 of them with
    target_state = 1; commutant 114 k = 1 `:margin`, 7 k = 1 `:closest`, 4 k = 2 `:margin`, 58 k = 2 `:closest`,
    2 `:energy`; none dominated, map5: 22), refused: zero-flux L = 4 s1–s3 (h_HFB not in the family, commutant
    {0}) and flux-π/2 L = 6 s4 (occupied quasiparticle not the lowest); zero-flux L = 6 s33, refused by map5
    (closest parent exact 4.11 eps·E_scale above Γp), is now an `:energy` pick at exact 1.18. Over the 281
    review_map4 inputs 234 are verified (map5: 231; zero-flux L = 6 s13 and, with a complex template, s2/s3,
    by `:energy` picks), none dominated (map5: 21); the 47 refusals are all structural (no element with Γ as the
    builder's state, h_HFB outside the family with commutant {0}, zero modes or degenerate levels at U = 0),
    none by the gate. (map3 returned the largest margin also with `H`: at the odd-parity optima of review_map2 those
    parents lay 3.6e-6–2.2e-4 away and 25–28000 eps·E_scale higher, so 3 of 13 were refused although parents at
    1.1–1.6e-6 and ≤ 2.4 eps·E_scale exist; map4: 13 of 13 verified, 6 of them by a `:closest` pick.) A self-consistent polish (η ← the family's fit of
    h_HFB(Γ_b) plus the commuting admixture, iterated) was tried and did not bring Γ_b systematically closer
    (map4/dev/odd_polish.log: ΔΓ_F 1.8–5.1e-6 before, 2.3–3.9e-6 after 8 iterations); it is not used.
  * Offset `:in_span`: the family is linear in η + c0, the search is the same; `:outside`: the offset's
    coefficient is 1 (it cannot be scaled). map4 (D3): its size is measured against the family's absolute
    scale ‖G‖_F (the generators of a unit η), not against the element: an element (y, τ) (generator part y,
    offset weight τ) is the parent with generator part of norm ‖K0⊥‖·‖y‖/τ, and it is searched only if that is
    ≤ `offset_max_scale`·‖G‖_F (default 1e3; a second-order cone; no bound for a family without generators,
    ‖G‖_F = 0, whose only member is H(0)). If no element of the null space satisfies
    it, the fixed offset cannot be made to commute with Γ at an admissible scale and the candidate is refused
    (map2 returned ‖η‖ ≈ 1e10 there). Before (map3: offset weight ≥ 1e-2 of the element), a small fixed
    offset (NNN t2 = 2e-3) was refused although its parent has ‖η‖ ≈ 5.7 (review_map2 offset.log), and a tiny
    one pinned the parent to its own scale. That still happens when the physics requires it (a fixed -μ0·N̂
    that alone splits a degenerate level: ‖η‖ ∝ μ0): such parents are flagged (`offset_pinned`, a note).
    An offset with ‖H(0)‖ ≤ `affine_rtol`·‖G‖_F is round-off: it counts as `:none` (noted; the built state
    includes it).
  * Scale: η is returned with ‖η + c0‖₂ = √length(η) (offset :none, :in_span), or with the offset at
    coefficient 1 (:outside).
- `:flatband`: the flat-band parent h = -2Γ (all ε equal), if the family represents it (long range).
Variants of a found η (map6, review_map4 V3/V8 — the order in which they are tried): for a complex template,
an η whose imaginary part is nonzero but ≤ 1e-6 of its largest entry is first tried with Im η = 0 exactly (the
production constructor throws for near-real complex η, e.g. "Occupied Slater block is not square" at Im ~1e-9,
map3/logs/cplx_scan.log), then as it is (map5 tried the pairing-free variant of the complex η first and so
returned Im η up to 6.8e-8 un-snapped, review_map4 misc.log). Pairing (map5, review_map3 F3): if 0 < max|D| ≤
1e-6·max|H(η)| for the BdG blocks [T D; D† -Tᵀ], the parent with D = 0 exactly (the family's least-squares fit of
H(η) without D, residual ≤ `fit_rtol`) is also tried: for a complex η before it (the builder throws for complex η
with a tiny nonzero pairing: "Occupied Slater block is not square", "Ubar/Vbar should be real"; |Δ| 4e-8–6e-6 at
the U(1)-symmetric flux-π/2 optima L = 6 s1–s3, L = 8 s1–s2, review_map3 crash.log — report only, the builder is
frozen; a PEPS update that adds a small complex pairing to such a parent would hit the same failure), for a
real η after it (map6: a genuine small pairing is kept whenever the parent with it verifies; map5 dropped it
first, in 201 of 211 parents, mostly round-off D of 2e-16–5.8e-15 relative, but also a genuine δ = 1e-8 pairing
of a test optimum, review_map4 snap5.log). A variant is returned only if it verifies; `pairing_snapped`/a note
say so (no note for a round-off D ≤ 1e-12·max|H|). What a pairing-free parent drops: its state is
U(1)-symmetric while Γ may break U(1) by ‖[K_N, W]‖_F (in the note, 1e-6–1e-5 at the optima, the optimiser's
resolution along the Goldstone direction); it passed the gate and the cap, i.e. the energy does not resolve the
difference. A refusal lists the reason of every variant tried (map6, V4). Real subfamily (map6, review_map4 V4):
if a complex template finds no verified parent and Γ is time-reversal symmetric (‖Γ + PΓP‖_F ≤ 1e-3‖Γ‖_F, P =
diag(1, -1, …) on the Majoranas), the search is rerun with the real template; its parent, as a complex η with
Im η = 0 exactly, is verified in the complex family and returned (`real_subfamily`, a note; zero-flux L = 6
s2/s3 with a complex template were refused although the real family verifies them: the complex parents had
pairing 1.7e-7–3.4e-5, which the builder refuses, and their D = 0 variants lay 6.9–9.9 eps·E_scale above Γ).

# Fields
`parity_sector` defaults to the parity of Γp; a different given value, or `target_state > 0` together with
`target_Sz` (not supported), is a refusal with `throw_on_failure = false` and an `ArgumentError` with `true`.
`target_state` = nothing (default: any builder target, t = 0 preferred) or t ≥ 0 (only that one); the returned
`target_state` must be passed to `GaussianState` (see Usage). `seed` (≥ 0) seeds the random starts. With
`target_Sz`: Γp must commute with Ŝz and have Sz = target_Sz to within what the acceptance allows (necessary
conditions, so the check never refuses an input that the verification would accept): ‖[K_Sz, W]‖_F ≤
2‖K_Sz‖·D + 2N·1e-10 and |Sz(Γp) - target_Sz| ≤ max|s|·√N·D/2 + 1e-8, where D bounds ‖W_b - W‖_F under the
acceptance (2·`ΔΓ_cap`, the hard bound, with `H`; 4N·Γ_tol without); `Sz_tol`, if given, replaces both
tolerances. With `n_flavours > 1` the family must conserve Sz in every direction (else `ArgumentError`: the
production builder would throw).

# Normalisation
`normalize_to = x` (1e-150 ≤ x ≤ 1e150) rescales η to ‖η‖₂ = x before verification (positive scaling: same
state, same margin). Only for families without an offset (H(0) = 0 up to round-off), else `ArgumentError`.
Without it, `:hfb` keeps the scale of h; `:commutant` and `:flatband` scale as stated above.

# Refusals and errors
Returned (or, with `throw_on_failure = true`, thrown as `ParentNotRepresentable`): Γ not real (imaginary
part > 1e-10), not antisymmetric or not pure (> 1e-8), Γ without the required Sz, and no candidate passing
(`verified = false`, `η = nothing`, the reason and all attempts); with `throw_on_failure = false` also a
mismatched `parity_sector` and `target_state > 0` with `target_Sz`. An unverified η is never returned.
Thrown regardless of `throw_on_failure` (invalid arguments, all checked before any work): `ArgumentError` for
N < 1, N not divisible by n_flavours, a template η that is not `Float64`/`ComplexF64`, `normalize_to` not in
[1e-150, 1e150] or with an offset, `min_margin` ∉ (0, 1), `Γ_tol`, `energy_factor`, `energy_tol`, `ΔΓ_cap`,
`Sz_tol`, `offset_max_scale` or `lambda_min` not finite and > 0, `target_state` < 0, `blas_threads` < 1, `seed` < 0,
`fit_rtol` ∉ (0, 1],
`commutant_rtol` ∉ (0, 1), `commutant_gap` ≤ 1, `max_commutant_dim` < 1, `affine_rtol` ∉ [1e-14, 1), unknown
or empty `candidates`, a family that is not affine, not Hermitian, not BdG, not Sz-conserving with
n_flavours > 1, or that throws when evaluated at the template (wrapped); with `throw_on_failure = true` also a
mismatched `parity_sector` and `target_state > 0` with `target_Sz`; `DimensionMismatch` for sizes of Γ, H or the matrix
H_BdG_func(η, N) that do not match N. Not the map's: the production NN family
(`build_general_H_BdG_2D_NN`) throws a MethodError for N = 1 (a 1×1 lattice), which the map reports as
above.
"""
function parent_parameters(Γ::AbstractMatrix, H_BdG_func::Function, N::Int; blas_threads::Union{Nothing,Integer} = 1,
                           kwargs...)
    # map5 (review_map3 F4): the map's numerics (eigensolvers, Nelder–Mead on floating-point merits, the production
    # builder, the floor test) run at a fixed BLAS thread count, so that η, the pick and every decision are the
    # same whatever thread count the caller uses (the global setting is restored afterwards)
    blas_threads === nothing || blas_threads >= 1 || throw(ArgumentError("blas_threads must be nothing or ≥ 1, got $blas_threads"))
    blas_threads === nothing && return _parent_parameters(Γ, H_BdG_func, N; kwargs...)
    return _with_blas_pin(() -> _parent_parameters(Γ, H_BdG_func, N; kwargs...), Int(blas_threads))
end

# map6 (review_map4 V6): the BLAS thread count is a process-wide setting. Concurrent calls (julia -t n) share one
# pin: the first call saves the caller's count and sets its own, later ones only count themselves in, the last
# one out restores the saved count (under a lock). While any call runs, every task of the process sees the pinned
# count; concurrent calls asking for different counts all run at the first one's.
const _BLAS_PIN_LOCK = ReentrantLock()
const _BLAS_PIN = Ref((count = 0, saved = 0, value = 0))
function _with_blas_pin(f, nt::Int)
    lock(_BLAS_PIN_LOCK) do
        s = _BLAS_PIN[]
        if s.count == 0
            saved = LinearAlgebra.BLAS.get_num_threads()
            LinearAlgebra.BLAS.set_num_threads(nt)
            _BLAS_PIN[] = (count = 1, saved = saved, value = nt)
        else
            _BLAS_PIN[] = (count = s.count + 1, saved = s.saved, value = s.value)
        end
    end
    try
        return f()
    finally
        lock(_BLAS_PIN_LOCK) do
            s = _BLAS_PIN[]
            if s.count <= 1
                LinearAlgebra.BLAS.set_num_threads(s.saved)
                _BLAS_PIN[] = (count = 0, saved = 0, value = 0)
            else
                _BLAS_PIN[] = (count = s.count - 1, saved = s.saved, value = s.value)
            end
        end
    end
end

function _parent_parameters(Γ::AbstractMatrix, H_BdG_func::Function, N::Int; η::AbstractVector,
                           H::Union{Nothing,GaussianEnergyHamiltonian} = nothing,
                           parity_sector::Union{Nothing,Integer} = nothing, target_state::Union{Nothing,Integer} = nothing,
                           target_Sz::Union{Nothing,Real} = nothing, n_flavours::Integer = 1,
                           normalize_to::Union{Nothing,Real} = nothing, min_margin::Real = 1e-3,
                           Γ_tol::Real = 1e-8, energy_factor::Real = 3, energy_tol::Union{Nothing,Real} = nothing,
                           ΔΓ_cap::Real = 1e-4, lambda_min::Union{Nothing,Real} = nothing,
                           Sz_tol::Union{Nothing,Real} = nothing, fit_rtol::Real = 1e-6,
                           commutant_rtol::Real = 1e-6, commutant_gap::Real = 100, max_commutant_dim::Integer = 24,
                           offset_max_scale::Real = 1e3, candidates = (:hfb, :commutant, :flatband),
                           affine_rtol::Real = 1e-10, throw_on_failure::Bool = true, seed::Integer = 20261118)
    # ---- argument checks (thrown regardless of throw_on_failure); map4: every keyword is validated up front ----
    pos(x) = x isa Real && isfinite(x) && x > 0
    N >= 1 || throw(ArgumentError("N = $N must be ≥ 1"))
    n_flavours >= 1 && N % n_flavours == 0 || throw(ArgumentError("N = $N is not divisible by n_flavours = $n_flavours"))
    eltype(η) in (Float64, ComplexF64) || throw(ArgumentError(
        "the template η must have element type Float64 or ComplexF64 (the production builder works in Float64), got $(eltype(η))"))
    normalize_to === nothing || (pos(normalize_to) && 1e-150 <= normalize_to <= 1e150) || throw(ArgumentError(
        "normalize_to must be finite and in [1e-150, 1e150] (squared norms must not over- or underflow), got $normalize_to"))
    (pos(min_margin) && min_margin < 1) || throw(ArgumentError("min_margin must be in (0, 1), got $min_margin"))
    pos(Γ_tol) || throw(ArgumentError("Γ_tol must be finite and > 0, got $Γ_tol"))
    pos(energy_factor) || throw(ArgumentError("energy_factor must be finite and > 0, got $energy_factor"))
    energy_tol === nothing || pos(energy_tol) || throw(ArgumentError("energy_tol must be finite and > 0, got $energy_tol"))
    pos(ΔΓ_cap) || throw(ArgumentError("ΔΓ_cap must be finite and > 0, got $ΔΓ_cap"))
    lambda_min === nothing || pos(lambda_min) || throw(ArgumentError("lambda_min must be finite and > 0, got $lambda_min"))
    target_state === nothing || target_state >= 0 || throw(ArgumentError("target_state must be nothing or ≥ 0, got $target_state"))
    Sz_tol === nothing || pos(Sz_tol) || throw(ArgumentError("Sz_tol must be finite and > 0, got $Sz_tol"))
    (pos(fit_rtol) && fit_rtol <= 1) || throw(ArgumentError("fit_rtol must be in (0, 1], got $fit_rtol"))
    (pos(commutant_rtol) && commutant_rtol < 1) || throw(ArgumentError("commutant_rtol must be in (0, 1), got $commutant_rtol"))
    (pos(commutant_gap) && commutant_gap > 1) || throw(ArgumentError("commutant_gap must be finite and > 1, got $commutant_gap"))
    max_commutant_dim >= 1 || throw(ArgumentError("max_commutant_dim must be ≥ 1, got $max_commutant_dim"))
    seed >= 0 || throw(ArgumentError("seed must be ≥ 0 (it seeds Random.Xoshiro), got $seed"))
    pos(offset_max_scale) || throw(ArgumentError("offset_max_scale must be finite and > 0, got $offset_max_scale"))
    (pos(affine_rtol) && 1e-14 <= affine_rtol < 1) || throw(ArgumentError(
        "affine_rtol must be in [1e-14, 1) (the affinity test compares entries that carry round-off ~1e-16), got $affine_rtol"))
    isempty(candidates) && throw(ArgumentError("candidates is empty (use a subset of $(_PARENT_CANDIDATES))"))
    for cand in candidates
        cand in _PARENT_CANDIDATES || throw(ArgumentError("unknown candidate $cand (use :hfb, :commutant, :flatband)"))
    end
    size(Γ) == (2N, 2N) || throw(DimensionMismatch("Γ is $(size(Γ)), expected $(2N)×$(2N)"))
    H === nothing || _check_sizes(H, Γ, "Γ")
    nsites = N ÷ n_flavours
    notes = String[]
    attempts = NamedTuple[]

    function refuse_early(reason)
        res = (; verified = false, η = nothing, parity_sector, target_state, target_Sz, n_flavours = Int(n_flavours),
               reason, attempts, notes, commutant_dim = missing, commutant_svals = Float64[])
        throw_on_failure && throw(ParentNotRepresentable(reason, res))
        return res
    end
    # map4: unsupported fields are refusals with throw_on_failure = false; with true they throw ArgumentError (as before)
    if target_state !== nothing && target_state > 0 && target_Sz !== nothing
        msg = "target_state = $target_state with target_Sz is not supported: with target_Sz the map only returns parents of which Γ is the target_state = 0 state"
        throw_on_failure && throw(ArgumentError(msg))
        return refuse_early(msg)
    end

    # ---- the target: real, antisymmetric, pure (to 1e-8), then purified ----
    Γin = try
        _real_covariance(Γ)
    catch err
        return refuse_early("Γ is not a real covariance matrix: " * sprint(showerror, err))
    end
    W0 = 2 .* Γin
    skew = maximum(abs, W0 .+ transpose(W0))
    skew <= 1e-8 || return refuse_early("Γ is not antisymmetric: max|W + Wᵀ| = $skew > 1e-8")
    W0 = (W0 .- transpose(W0)) ./ 2
    pur = maximum(abs, W0 * W0 + I)
    pur <= 1e-8 || return refuse_early("Γ is not pure: max|W² + 1| = $pur > 1e-8")
    W, w = _purify_W(W0)
    Γr = W ./ 2
    purification_ΔΓ = maximum(abs, Γr .- Γin)
    parity = parity_W(W)
    if parity_sector !== nothing && parity_sector != parity
        msg = "parity_sector = $parity_sector requested, but Γ has parity $parity: the production state in parity sector $parity_sector can never be Γ"
        throw_on_failure && throw(ArgumentError(msg))
        return refuse_early(msg)
    end
    # map6: a refusal reports target_state as given (nothing when not passed); a verified result reports the
    # parent's own target_state, which the caller MUST pass to GaussianState (it can be > 0)
    fields = (; parity_sector = parity, target_state = target_state === nothing ? nothing : Int(target_state), target_Sz, n_flavours = Int(n_flavours))

    function refuse(reason; commutant_dim = missing, commutant_svals = Float64[])
        res = (; verified = false, η = nothing, fields..., reason, attempts, notes, commutant_dim, commutant_svals,
               purification_ΔΓ)
        throw_on_failure && throw(ParentNotRepresentable(reason, res))
        return res
    end

    # ---- Sz (D2): the family must conserve it (n_flavours > 1); Γp must be compatible with target_Sz ----
    sz = n_flavours > 1 ? Vector(diag(sz_operator_BdG(N, n_flavours))) : nothing
    Ksz = nothing
    if target_Sz !== nothing
        Ksz = Q_transform(Matrix(sz_operator_BdG(N, n_flavours)))
        # D bounds ‖W_b - W‖_F under the acceptance: 2·ΔΓ_cap (the hard bound, ≥ the effective cap) with H
        Dbound = H === nothing ? 4N * Γ_tol : 2ΔΓ_cap
        smax = maximum(abs, sz_per_mode(N, n_flavours))
        comm_tol = Sz_tol === nothing ? 2 * opnorm(Ksz) * Dbound + 2N * 1e-10 : Sz_tol
        val_tol = Sz_tol === nothing ? smax * sqrt(N) * Dbound / 2 + 1e-8 : Sz_tol
        csz = norm(Ksz * W - W * Ksz)
        Szv = get_Sz_from_Γ(Γr, n_flavours)
        csz <= comm_tol || return refuse("Γ has no sharp Sz: ‖[K_Sz, W]‖_F = $csz > $comm_tol (the most a Γ within the acceptance of an Sz-sharp production state can have); target_Sz = $target_Sz cannot be reproduced")
        abs(Szv - target_Sz) <= val_tol || return refuse("Γ has Sz = $Szv, not target_Sz = $target_Sz (tolerance $val_tol)")
        csz > 1e-8 && push!(notes, "Γ commutes with Ŝz only to ‖[K_Sz, W]‖_F = $csz (allowed: $comm_tol)")
    end

    rng = Random.Xoshiro(seed)
    fam = _parent_family(H_BdG_func, N, η; sz, affine_rtol, rng)
    fam.rank < length(fam.dirs) && push!(notes, "family: $(length(fam.dirs) - fam.rank) of $(length(fam.dirs)) real directions of η do not change H (e.g. Im μ); η is the minimum-norm choice")
    !fam.has_offset && fam.offset_norm > 0 && push!(notes, "the offset H(0) (‖·‖ = $(fam.offset_norm)) is below the round-off of the family (affine_rtol·‖G‖_F) and is ignored by the search; the verified production state includes it")
    normalize_to === nothing || !fam.has_offset || throw(ArgumentError(
        "normalize_to requires a family without offset (H(0) = 0): rescaling η changes the state otherwise"))

    # ---- energies (D1 map4): H without its constant (the optimiser's `_without_constant`), for E and its scale ----
    H0 = H === nothing ? nothing : _without_constant(H)
    Khfb = H0 === nothing ? nothing : hfb_matrix(H0, Γr) ./ _hfb_scale()
    Kflat = -2 .* Γr ./ _hfb_scale()
    Ep = H0 === nothing ? missing : exact_gaussian_energy(H0, Γr)
    # map5 (review_map3 F1): the ceiling of the commutant's null singular values follows the input's stationarity
    # ρ = ‖wᵀ h_HFB w‖/‖h_HFB‖ (the relative commutator of h_HFB with Γ, in the units of the singular values): the
    # null values scale with it (≤ 317ρ over 190 odd optima of review_map3), the non-null ones do not (≥ 8.9e3ρ
    # there); without H only commutant_rtol (the exact criterion needs ‖[k, Γ]‖ ≲ Γ_tol anyway)
    ρstat = Khfb === nothing ? missing : norm(transpose(w) * Khfb * w) / max(norm(Khfb), floatmin())
    null_ceiling = ρstat === missing ? Float64(commutant_rtol) : max(Float64(commutant_rtol), 1e3 * ρstat)
    # map6 (review_map4 V5): an input far from stationarity (ρ > 1e-6, e.g. an optimiser stopped by maxiter: ρ
    # 5.5e-4–1.8e-2) puts 1e3·ρ at or above the non-null singular values (≥ 3.4e-3 at converged optima): d = the
    # whole family (156 at L = 6) and a search of up to 20 min, then a refusal. The ceiling is capped at 1e-3 and
    # the reason says that Γ is not converged
    unconverged = ρstat !== missing && 1e3 * ρstat > 1e-3
    if unconverged
        null_ceiling = 1e-3
        push!(notes, "Γ is far from stationary: ρ = ‖wᵀ h_HFB w‖/‖h_HFB‖ = $ρstat > 1e-6 (not converged; re-optimise it with optimize_gaussian_state): the commutant's null ceiling is capped at 1e-3")
    end
    Eres = H0 === nothing ? missing : eps() * _energy_term_scale(H0, W)
    Etol = H0 === nothing ? missing : (energy_tol === nothing ? energy_factor * Eres : energy_tol)
    Wsz_b_tol = 1e-10

    # ---- the cap (D2 map4): what the gate implies in the quadratic model at Γp, bounded by ΔΓ_cap ----
    λmin, probe_status, cap_gate, Δconv = missing, :none, missing, missing
    certified, dstar_u = missing, missing
    capeff = ΔΓ_cap
    if H0 !== nothing
        if lambda_min !== nothing
            λmin, probe_status = Float64(lambda_min), :given
            # map5: a given λmin comes with the caller's certificate: Γp converged to the optimiser's resolvable level
            Δconv = max(Etol, 4 * Eres)
        else
            ft = try
                rounding_floor_test(H0, Γr)
            catch err
                push!(notes, "rounding_floor_test failed (" * first(sprint(showerror, err), 200) * "); the cap is ΔΓ_cap")
                nothing
            end
            if ft !== nothing
                λmin = Float64(get(ft, :lambda_min, NaN))
                probe_status = Symbol(get(ft, :probe_status, :unknown))
                # map5: how far Γp may lie above the minimum: the test's largest model decrement dE_star (Inf if it
                # does not certify Γp), at least the optimiser's resolvable level floor_factor·δE (4δE) and energy_tol
                dstar = Float64(get(ft, :dE_star, Inf)); δEt = Float64(get(ft, :dE_round, Eres))
                certified, dstar_u = get(ft, :at_floor, missing), dstar / Eres
                Δconv = isfinite(dstar) ? max(Etol, 4 * δEt, dstar) : missing
            end
        end
        # map5 (review_map3 minor): a positive but tiny λmin (≤ 1e-8, e.g. 2e-11 along the Goldstone direction of a
        # U(1)-breaking optimum) gives a quadratic-model bound far above ΔΓ_cap: the cap is then the hard bound (noted)
        λmin !== missing && isfinite(λmin) && 0 < λmin <= 1e-8 && push!(notes, "λmin = $λmin ≤ 1e-8 (a soft direction, e.g. a Goldstone mode of a broken symmetry): the quadratic model does not bound Γ_b, the cap is the hard bound ΔΓ_cap = $ΔΓ_cap")
        if λmin !== missing && isfinite(λmin) && λmin > 0 && probe_status in (:given, :positive) && Δconv !== missing
            cap_gate = sqrt(2 * Δconv / λmin) + sqrt(2 * (Δconv + Etol) / λmin)
            capeff = min(ΔΓ_cap, cap_gate)
            cap_gate > ΔΓ_cap && push!(notes, "the cap is ΔΓ_cap = $ΔΓ_cap, below the gate's quadratic-model bound $cap_gate")
        elseif λmin !== missing && isfinite(λmin) && λmin > 0 && probe_status === :positive
            push!(notes, "rounding_floor_test does not certify Γ (dE_star = Inf): how far Γ lies above the minimum is unknown, the cap is the hard bound ΔΓ_cap = $ΔΓ_cap")
        else
            push!(notes, "no positive curvature at Γ (lambda_min = $λmin, probe $probe_status): the cap is the hard bound ΔΓ_cap = $ΔΓ_cap")
        end
    end

    # gate and cap of a built production state
    function judge(r, Γb, ΔΓ, ΔΓF)
        if target_Sz !== nothing
            Wb = 2 .* Γb
            cb = maximum(abs, Ksz * Wb - Wb * Ksz)
            Szb = get_Sz_from_Γ(Γb, n_flavours)
            cb <= Wsz_b_tol && abs(Szb - target_Sz) <= 1e-8 || return (; r..., accepted = false,
                reason = "the production state has no sharp Sz = target_Sz: max|[K_Sz, W_b]| = $cb, Sz(Γ_b) = $Szb")
        end
        if H0 === nothing
            ΔΓ <= Γ_tol || return (; r..., accepted = false, reason = "round trip (no H, exact criterion): ΔΓ = $ΔΓ > Γ_tol = $Γ_tol")
        else
            ΔEt = r.ΔE_total
            ΔEt <= Etol || return (; r..., accepted = false,
                reason = "energy gate: E(Γ_b) - E(Γ) = $ΔEt > energy_tol = $Etol (= $(round(ΔEt / Eres, sigdigits = 3)) eps·E_scale; ‖ΔΓ‖_F = $ΔΓF)")
            ΔΓF <= capeff || return (; r..., accepted = false,
                reason = "‖Γ_b - Γ‖_F = $ΔΓF > ΔΓ_cap = $capeff (E(Γ_b) - E(Γ) = $ΔEt)")
        end
        return (; r..., accepted = true, reason = "")
    end

    function check_eta(kind, ηc, fit_residual, extra)
        Hc = try
            _family_eval_raw(fam.f, ηc, N)
        catch err
            return (; candidate = kind, accepted = false, η_norm = norm(ηc), extra...,
                    reason = "H_BdG_func(η) failed: " * first(sprint(showerror, err), 300))
        end
        all(isfinite, Hc) || return (; candidate = kind, accepted = false, η_norm = norm(ηc), extra...,
                                       reason = "H_BdG_func(η) is not finite")
        sp = _candidate_spectrum(Hc, W, w)
        cl = _classify(sp, Hc, parity, target_Sz, Int(n_flavours))
        cg = _coefficients_from_eta(fam, ηc)
        scale_ratio = norm(fam.G * cg) / max(norm(fam.G), floatmin())
        base = (; candidate = kind, fit_residual, commutator_residual = sp.comm, ε_min = cl.εmin, ε_max = cl.εmax,
                margin = cl.margin, cut_ratio = sp.cut / max(cl.εmax, floatmin()), n_builder_zero_modes = sp.n_cut,
                state = cl.kind, target_state = cl.t, η_norm = norm(ηc), scale_ratio, extra...)
        fail(reason) = (; base..., accepted = false, ΔΓ = missing, ΔE_per_site = missing, reason)
        # zero modes first: below the builder's cut the signs of the signed energies are round-off
        sp.n_cut == 0 || return fail("$(sp.n_cut) quasiparticle energies at or below the builder's zero-mode cut $(sp.cut) " *
                                     "(smallest ε: $(sp.ε[1:min(end, sp.n_cut + 1)]), ε_max = $(cl.εmax)): the builder would lump them and discard their energies")
        cl.kind === :not_ground && return fail("Γ is not the builder's state of this parent: $(count(<(0), sp.σ)) of its quasiparticles are occupied in Γ " *
                                               "and they are not the lowest ones (signed energies σ = ±ε/2 by |σ|: $(round.(sp.σ[1:min(end, 6)], sigdigits = 3)))")
        target_state === nothing || cl.t == target_state || return fail("Γ is the builder's target_state = $(cl.t) state of this parent, target_state = $target_state was requested")
        cl.margin >= min_margin || return fail("margin $(cl.margin) < min_margin = $min_margin (ε_min = $(cl.εmin), gap = $(cl.gap), ε_max = $(cl.εmax))" *
                                               (isempty(cl.gap_error) ? "" : "; the builder's Sz selection failed: " * cl.gap_error))
        GS = try
            GaussianState(fam.f, N; η = ηc, parity_sector = parity, target_state = cl.t, target_Sz, n_flavours = Int(n_flavours))
        catch err
            return fail("production constructor failed: " * sprint(showerror, err)[1:min(end, 300)])
        end
        ΔΓ = maximum(abs, GS.Γ .- Γr)
        ΔΓF = norm(GS.Γ .- Γr)
        ΔΓin = maximum(abs, GS.Γ .- Γin)
        Γb = real.(GS.Γ)
        ΔEt = H0 === nothing ? missing : exact_gaussian_energy(H0, Γb) - Ep
        ΔE = H0 === nothing ? missing : ΔEt / nsites
        r = (; base..., ΔΓ, ΔΓ_frobenius = ΔΓF, ΔΓ_input = ΔΓin, ΔE_total = ΔEt, ΔE_per_site = ΔE,
             criterion = H0 === nothing ? :exact : :energy)
        a = judge(r, Γb, ΔΓ, ΔΓF)
        return a.accepted ? (; a..., η = ηc) : a
    end

    function verify(kind, c; fit_residual = missing, extra = (;))
        ηc = _eta_from_coefficients(fam, c)
        if normalize_to !== nothing
            nη = norm(ηc)
            (isfinite(nη) && nη > 0) || return (; candidate = kind, accepted = false, reason = "η = 0 or not finite", extra...)
            ηc = ηc .* (normalize_to / nη)
        end
        all(isfinite, ηc) || return (; candidate = kind, accepted = false, reason = "η is not finite", extra...)
        # map4: a complex η whose imaginary part is ≤ 1e-6 of its largest entry is first tried with Im η = 0 exactly
        # (the production builder throws for near-real complex η, e.g. "Occupied Slater block is not square" at
        # Im ~ 1e-9; map3/logs/cplx_scan.log); the real parent is verified like any other and returned if it passes.
        # map6 (review_map4 V3): the bases in the documented order — Im η = 0 first, then η itself
        bases = Tuple{Any,Any}[]
        if fam.S <: Complex
            imx = maximum(abs ∘ imag, ηc; init = 0.0)
            if 0 < imx <= 1e-6 * maximum(abs, ηc)
                push!(bases, (complex.(real.(ηc)), (; extra..., imag_snapped = imx)))
            end
        end
        push!(bases, (ηc, extra))
        # map5 (review_map3 F3): the production builder throws ("Occupied Slater block is not square", "Ubar/Vbar
        # should be real") for a complex η whose pairing is tiny but nonzero (|Δ| 4e-8–6e-6 at U(1)-symmetric
        # flux-π/2 optima). If 0 < max|D| ≤ 1e-6·max|H(η)|, the parent with D = 0 (the family's least-squares fit of
        # H(η) without its pairing block, residual ≤ fit_rtol) is also tried; it is returned only if it verifies.
        # map6 (review_map4 V8): for a complex η it is tried before its base (the builder failure), for a real η
        # after it (a genuine small pairing is kept whenever the parent with it verifies; review_map4 snap5.log)
        function pairing_free(ηb, ext)
            Ht = try
                _family_eval_raw(fam.f, ηb, N)
            catch
                return nothing
            end
            D = view(Ht, 1:N, N+1:2N)
            dmax = maximum(abs, D; init = 0.0)
            hmax = maximum(abs, Ht)
            0 < dmax <= 1e-6 * hmax || return nothing
            Hs = Matrix{ComplexF64}(Ht); Hs[1:N, N+1:2N] .= 0; Hs[N+1:2N, 1:N] .= 0
            cs, _, rs = _family_fit(fam, Q_transform(Hs))
            rs <= fit_rtol || return nothing
            ηs = _eta_from_coefficients(fam, cs)
            normalize_to === nothing || (ηs = ηs .* (normalize_to / norm(ηs)))
            haskey(ext, :imag_snapped) && (ηs = complex.(real.(ηs)))     # keep Im η = 0 exactly after the refit
            all(isfinite, ηs) || return nothing
            return (ηs, (; ext..., pairing_snapped = dmax / hmax))
        end
        tries = Tuple{Any,Any}[]
        for (ηb, ext) in bases
            ps = pairing_free(ηb, ext)
            if ps === nothing
                push!(tries, (ηb, ext))
            elseif eltype(ηb) <: Complex
                push!(tries, ps, (ηb, ext))
            else
                push!(tries, (ηb, ext), ps)
            end
        end
        # map6 (review_map4 V4): a refusal lists the reason of every try, not only the last one
        a = nothing
        rsn = String[]
        for (ηt, ext) in tries
            a = check_eta(kind, ηt, fit_residual, ext)
            a.accepted && return a
            lab = haskey(ext, :imag_snapped) ? (haskey(ext, :pairing_snapped) ? "Im η = 0, D = 0" : "Im η = 0") :
                  (haskey(ext, :pairing_snapped) ? "D = 0" : "η")
            push!(rsn, "[$lab] " * a.reason)
        end
        length(tries) == 1 && return a
        return (; a..., reason = join(rsn, " | "))
    end

    cinfo = Ref{Any}((; commutant_dim = missing, commutant_svals = Float64[], commutant_gap_ratio = missing,
                       commutant_hfb_added = missing))

    function success(a, ci = nothing)
        low = a.margin < 1e-2
        low && push!(notes, "low margin: $(a.margin) < 1e-2 (the state responds strongly to η: ∂Γ_b/∂η grows like 1/(in-sector gap), and the margin is ≤ that gap)")
        pinned = fam.offset === :outside && a.scale_ratio < 1e-3
        pinned && push!(notes, "the parent's scale is set by the offset: ‖G c‖/‖G‖_F = $(a.scale_ratio) < 1e-3 (the levels that decide the state are split only by the fixed offset; η is not a typical-scale start)")
        haskey(a, :imag_snapped) && push!(notes, "Im η ($(a.imag_snapped)) was set to 0 exactly; the real parent is the verified one")
        # map6 (review_map4 V8): no note for a round-off pairing (≤ 1e-12 of max|H|); the text says what was dropped
        if haskey(a, :pairing_snapped) && a.pairing_snapped > 1e-12
            KN = Q_transform(Matrix{ComplexF64}(Diagonal(vcat(ones(N), -ones(N)))))
            nb = norm(KN * W - W * KN)
            push!(notes, (eltype(a.η) <: Complex ?
                "the pairing of η (max|D| = $(a.pairing_snapped) of max|H|) was set to 0 exactly: the production builder throws for a complex η with a tiny nonzero pairing" :
                "the parent with the pairing of η (max|D| = $(a.pairing_snapped) of max|H|) did not verify; the one with D = 0 exactly does") *
                " (its state is U(1)-symmetric; Γ's own U(1) breaking ‖[K_N, W]‖_F = $nb is within the gate and the cap, i.e. not resolved by the energy)")
        end
        get(a, :real_subfamily, false) === true && push!(notes, "no parent with a complex η verified; the real subfamily (Im η = 0; Γ is time-reversal symmetric) has one, returned as a complex η with Im η = 0 exactly (reasons of the complex search in `attempts`)")
        a.target_state > 0 && push!(notes, "IMPORTANT: Γ is the builder's target_state = $(a.target_state) state of the parent (its lowest quasiparticles occupied beyond the vacuum's parity): build it with GaussianState(...; target_state = $(a.target_state)); the default target_state = 0 gives a different state (‖ΔΓ‖_F ~ 2)")
        return (; verified = true, η = a.η, fields..., target_state = a.target_state, candidate = a.candidate, fit_residual = a.fit_residual,
                commutator_residual = a.commutator_residual, ΔΓ = a.ΔΓ, ΔΓ_frobenius = a.ΔΓ_frobenius,
                ΔΓ_input = a.ΔΓ_input, ΔE_total = a.ΔE_total, ΔE_per_site = a.ΔE_per_site, criterion = a.criterion,
                ΔΓ_cap = H0 === nothing ? missing : capeff, ΔΓ_cap_bound = H0 === nothing ? missing : ΔΓ_cap,
                ΔΓ_cap_gate = cap_gate, lambda_min = λmin, probe_status, ΔE_convergence = Δconv,
                Γ_tol = H0 === nothing ? Γ_tol : missing,
                energy_tol = Etol, energy_resolution = Eres, energy_factor = H0 === nothing || energy_tol !== nothing ? missing : energy_factor,
                gate_fraction = H0 === nothing ? missing : a.ΔE_total / Etol,
                purification_ΔΓ, ε_min = a.ε_min, ε_max = a.ε_max, margin = a.margin, min_margin, low_margin = low,
                cut_ratio = a.cut_ratio, n_builder_zero_modes = a.n_builder_zero_modes, state = a.state, offset = fam.offset,
                scale_ratio = a.scale_ratio, offset_pinned = pinned,
                commutant_k = get(a, :commutant_k, missing), commutant_pick = get(a, :commutant_pick, missing), predicted_ΔΓ = get(a, :predicted_ΔΓ, missing),
                pairing_snapped = get(a, :pairing_snapped, 0.0) > 0, real_subfamily = get(a, :real_subfamily, false) === true,
                (ci === nothing ? cinfo[] : ci)..., attempts, notes)
    end

    # η coefficients c of the element Vn x of the commutant coordinates (offset at coefficient 1, or the scale √nη)
    function coef_from_x(Vn, x)
        z = Vn * x
        if fam.offset === :outside
            τ = z[fam.rank+1] / norm(fam.K0perp)
            return fam.T * z[1:fam.rank] ./ τ .- fam.c0
        end
        cp = fam.T * z[1:fam.rank]
        cp = cp .* (sqrt(fam.nη) / max(norm(_eta_from_coefficients(fam, cp)), floatmin()))
        return cp .- fam.c0
    end

    # ---- candidate (b): the builder's state among the elements of the commutant subspace span(Vn) ----
    # Vn: basis (columns, coordinates z) of the searched span; cons = nothing, or (M, Gm, ν): only elements x with
    # relative commutator ‖A Vn x‖/‖Vn x‖ ≤ ν are searched (x'Mx ≤ ν² x'Gm x); xh: coordinates of h_HFB in Vn
    # (with H) or nothing. Returns a vector of attempts (every built parent; one refusal if none was built).
    function search_commutant(Vn, info; cons = nothing, xh = nothing)
        d = size(Vn, 2)
        d == 0 && return [(; info..., reason = "the commutant of Γ in the family is {0}: " *
            (isempty(info.commutant_svals) || info.commutant_svals[1] > null_ceiling ?
                "no singular value ≤ the null ceiling $null_ceiling (max(commutant_rtol = $commutant_rtol, 1e3·ρ), ρ = $ρstat)" :
                "no clear gap (ratio ≥ $commutant_gap) above singular values ≤ the null ceiling $null_ceiling") *
            "; smallest singular values $(info.commutant_svals)" *
            (unconverged ? " (Γ is not converged: ρ = $ρstat > 1e-6, the ceiling is capped at 1e-3; re-optimise Γ)" : ""))]
        Rs = map(1:d) do j
            h = _hfb_scale() .* _commutant_k(fam, Vn[:, j])
            w' * (W * h) * w
        end
        Rsz = Ksz === nothing ? nothing : w' * (W * (_hfb_scale() .* Ksz)) * w
        frame = _merit_frame(Rs, Rsz)
        # map4 (D2): linear-response distance of the builder's state from Γ. In the frame of Γ the element splits into
        # R (modes of Γ among themselves) and C = wᵀ h w (pair creation; 0 iff [h, W] = 0). With R = U Λ U', first
        # order: Γ_b - Γ ∝ C'_ij/(λ_i + λ_j), C' = Uᵀ C U, over pairs i < j (λ_i + λ_j > 0 whenever Γ is the builder's
        # state). `closeness` returns 2√(Σ_{i<j} |C'_ij/(λ_i+λ_j)|²), the first-order ‖Γ_b - Γ‖_F (Inf if a coupled pair has λ_i + λ_j ≤ 0).
        Cs = map(1:d) do j
            transpose(w) * (_hfb_scale() .* _commutant_k(fam, Vn[:, j])) * w
        end
        function closeness(x)
            R = sum(x[j] .* Rs[j] for j in 1:d)
            C = sum(x[j] .* Cs[j] for j in 1:d)
            F = eigen(Hermitian((R + R') ./ 2))
            Cp = transpose(F.vectors) * C * F.vectors
            λ = F.values
            cs = maximum(abs, Cp; init = 0.0)
            acc = 0.0
            for j in eachindex(λ), i in 1:j-1
                den = λ[i] + λ[j]
                if den <= 0
                    abs(Cp[i, j]) > 1e-14 * max(cs, floatmin()) && return Inf
                    continue
                end
                acc += abs2(Cp[i, j] / den)
            end
            return 2 * sqrt(acc)
        end
        τrow = fam.offset === :outside ? Vn[fam.rank+1, :] : nothing
        # map4 (D3): the offset is measured against the family's absolute scale: an element (y, τ) is a parent with
        # the offset at coefficient 1 and generator part of norm ‖K0perp‖·‖y‖/τ; it is searched only if that is
        # ≤ offset_max_scale·‖G‖_F (‖G‖_F: the generators of a unit η), i.e. τ ≥ κ‖y‖ (a second-order cone).
        # A family without generators (‖G‖_F = 0, e.g. an empty η) has no generator part to bound: κ = 0.
        κ = fam.offset === :outside && norm(fam.G) > 0 ? norm(fam.K0perp) / (offset_max_scale * norm(fam.G)) : 0.0
        τok(x) = τrow === nothing || dot(τrow, x) >= κ * norm(view(Vn, 1:fam.rank, :) * x)
        cok(x) = cons === nothing || dot(x, cons[1] * x) <= cons[3]^2 * dot(x, cons[2] * x)
        mer(x) = (norm(x) > 0 && τok(x) && cok(x)) ? _builder_merits(frame, x) : (-3.0, -3.0, -3.0, -Inf)
        if τrow !== nothing
            τmax = norm(Matrix(qr(Vn).Q)[fam.rank+1, 1:d])     # largest offset weight of a unit element of span(Vn)
            ratio_max = τmax >= 1 ? Inf : τmax / sqrt(1 - τmax^2)
            ratio_max > κ || return [(; info..., reason = "the fixed offset H(0) cannot be made to commute with Γ at a scale ≤ offset_max_scale: the commuting elements need a generator part ‖G c‖ ≥ $(norm(fam.K0perp) / ratio_max) = $(norm(fam.K0perp) / ratio_max / norm(fam.G)) ‖G‖_F > offset_max_scale = $offset_max_scale ‖G‖_F")]
        end
        if d == 1
            vals = [(x, mer(x)) for x in ([1.0], [-1.0])]
            sort!(vals; by = v -> -v[2][1])
            best_x, (best_m, best_g, _) = vals[1]
            best_g > 0 || return [(; info..., best_ratio = best_m, best_gap_merit = best_g,
                reason = "the commutant subspace is 1-dimensional: neither sign of its element has Γ as the builder's state (gap merits $(round(vals[1][2][2], sigdigits = 3)), $(round(vals[2][2][2], sigdigits = 3)))")]
        else
            coords(K) = Vn \ _commutant_coords(fam, K)
            starts = Vector{Float64}[]
            xh === nothing || push!(starts, xh)
            push!(starts, coords(Kflat))
            for j in 1:d
                x = zeros(d); x[j] = 1.0; push!(starts, x); push!(starts, -x)
            end
            for _ in 1:max(8, 2d)
                push!(starts, randn(rng, d))
            end
            starts = [x ./ norm(x) for x in starts if norm(x) > 1e-12]
            # stage 1: the gap merit: does any element have Γ as its builder's state?
            gv = [mer(x)[2] for x in starts]
            xg, gbest = starts[argmax(gv)], maximum(gv)
            for i in sortperm(gv; rev = true)[1:min(6, length(starts))]
                x, f = _nelder_mead_max(z -> mer(z)[2], starts[i], 0.3)
                x, f = _nelder_mead_max(z -> mer(z)[2], x, 0.03)
                f > gbest && ((xg, gbest) = (x, f))
            end
            # stage 1b (map4): G/max|σ| is quasi-concave only where it is ≥ 0, so a maximum ≤ 0 above may be a local
            # one. The raw gap G is concave on the whole linear span (and on the offset's scale cone, also convex), so
            # is F = G - c‖x‖²: any local maximum of F there is global, and max F > 0 iff some element of the span
            # has G > 0. The null-level condition (h_HFB added) is not convex and is dropped for this test: max F ≤ 0
            # excludes every element of the span; max F > 0 with no null-level element found leaves "none found".
            # map5: a 2-dimensional span (one null element + h_HFB at k = 1) is a circle of directions: if the starts
            # found no element with Γ as the builder's state, scan it deterministically (720 angles; the merits are
            # scale-invariant, so the circle is the whole span) before the concave test below
            if gbest <= 0 && d == 2
                for θ in range(0, 2π; length = 721)[1:720]
                    x = [cos(θ), sin(θ)]
                    g = mer(x)[2]
                    g > gbest && ((xg, gbest) = (x, g))
                end
                if gbest > 0
                    x, f = _nelder_mead_max(z -> mer(z)[2], xg, 0.01)
                    f > gbest && ((xg, gbest) = (x ./ norm(x), f))
                end
            end
            if gbest <= 0
                merf(x) = (norm(x) > 0 && τok(x)) ? _builder_merits(frame, x) : (-3.0, -3.0, -3.0, -Inf)
                cpen = maximum(maximum(maximum(abs, eigvals(Hermitian((B + B') ./ 2)); init = 0.0) for B in blk; init = 0.0)
                               for blk in frame.blocks)
                F(z) = (v = merf(z)[4]; isfinite(v) ? v - cpen * dot(z, z) : -Inf)
                fbest, xF = -Inf, starts[1]
                for i in 1:min(8, length(starts))
                    # Nelder–Mead on the (not scale-invariant) concave F: run it unnormalised
                    x, f = _nm_raw(F, starts[i] .* 0.25, 0.1)
                    f > fbest && ((fbest, xF) = (f, x))
                end
                xFn = xF ./ max(norm(xF), floatmin())
                # max F = (max of G on the unit sphere)²/(4c): F ≤ 1e-14·c means G/max|σ| ≲ 2e-7 ≪ min_margin
                # everywhere (and F(0) = 0 computes as ±1e-16), so that is "no element"
                ftol = 1e-14 * cpen
                if fbest > ftol && mer(xFn)[2] > 0
                    xg, gbest = xFn, mer(xFn)[2]
                elseif fbest > ftol
                    return [(; info..., best_gap_merit = gbest, concave_max = fbest,
                        reason = "elements of the $d-dimensional span with Γ as the builder's state exist (maximum of the concave G(x) - c‖x‖² = $fbest > 0), but none was found at the null level ν = $(cons === nothing ? "-" : cons[3]) ($(d == 2 ? "scan of the whole circle of directions at 0.5° plus Nelder–Mead" : "local search on a non-convex set"); best gap merit there $gbest)")]
                else
                    return [(; info..., best_gap_merit = gbest, concave_max = fbest,
                        reason = "no element of the $d-dimensional span$(cons === nothing ? "" : " (h_HFB added; null-level condition dropped for this test)") has Γ as the builder's state: the maximum of the concave G(x) - c‖x‖² is $fbest ≤ 1e-14·c = $ftol (no local maxima other than the global one; Nelder–Mead convergence is not proven)")]
                end
            end
            # stage 2: the margin, locally, from the gap maximiser, the vacuum-merit maximiser and the starts
            xv, _ = _nelder_mead_max(z -> mer(z)[3], starts[argmax([mer(x)[3] for x in starts])], 0.3)
            s2 = vcat([xg, xv], starts)
            mv = [mer(x)[1] for x in s2]
            best_x, best_m = s2[argmax(mv)], maximum(mv)
            for i in unique(vcat([1, 2], sortperm(mv; rev = true)[1:min(4, length(s2))]))
                x, f = _nelder_mead_max(z -> mer(z)[1], s2[i], 0.3)
                x, f = _nelder_mead_max(z -> mer(z)[1], x, 0.03)
                f > best_m && ((best_x, best_m) = (x, f))
            end
            best_g = mer(best_x)[2]
        end
        out = NamedTuple[]
        Dm = closeness(best_x)
        push!(out, verify(:commutant, coef_from_x(Vn, best_x);
                          extra = (; info..., commutant_pick = :margin, best_ratio = best_m, best_gap_merit = best_g,
                                   predicted_ΔΓ = Dm)))
        # map4 (D2): the element closest to Γ in linear response among the admissible ones (margin ≥ min_margin):
        # the margin maximiser need not be close (review_map2: odd-parity optima refused by the gate at 25–1600
        # eps·E_scale while parents within it exist). Minimised locally (Nelder–Mead) from the margin and gap
        # maximisers and the admissible starts; verified like every other element.
        if d >= 2
            # admissible: margin ≥ 1.05e-2 (not low_margin) if the margin maximiser reaches it, else ≥ 1.05·min_margin;
            # the 5 % buffer keeps the minimiser (which ends on the boundary) off the low_margin / min_margin
            # thresholds, so round-off (BLAS threads) cannot flip its classification
            mthr = best_m >= 1.05e-2 ? 1.05e-2 : 1.05 * min_margin
            pool = [best_x, xg]
            for x in starts
                mer(x)[1] >= mthr && push!(pool, x)
            end
            fD(z) = (mz = mer(z); mz[1] >= mthr ? -closeness(z) : -Inf)
            xD, fDb = best_x, -Dm
            for x0 in pool[1:min(end, 6)]
                x, f = _nelder_mead_max(fD, x0, 0.3)
                x, f = _nelder_mead_max(fD, x, 0.03)
                f > fDb && ((xD, fDb) = (x, f))
            end
            if norm(xD .- best_x) > 1e-8
                mx = mer(xD)
                push!(out, verify(:commutant, coef_from_x(Vn, xD);
                                  extra = (; info..., commutant_pick = :closest, best_ratio = mx[1], best_gap_merit = mx[2],
                                           predicted_ΔΓ = -fDb)))
            end
            # map6 (review_map4 V1): energy-aware fallback. The margin and closest picks are chosen without the energy;
            # where neither passes the gate clear of it (E(Γ_b) - E(Γ) ≤ energy_tol - 0.5 eps·E_scale), other admissible
            # elements of the span can (zero-flux L = 6 s13, s33: 23 and 35 of 156 directions of the 2-d null space at
            # ≤ 3 eps·E_scale exact, review_map4 better1/2.log). Deterministic scan of the span (d = 2: 720 angles;
            # d = 3: 2000 Fibonacci points; d ≤ 6: 500d seeded random directions), keep the admissible ones (margin ≥
            # the closest pick's threshold, gap merit > 0, null level, offset cone, first-order ‖ΔΓ‖_F ≤ cap), build
            # and gate up to 240 of them (evenly spaced in scan order). Returned: among those well inside the gate
            # (ΔE ≤ energy_tol - 1.5 eps·E_scale; else those clear of it, ≤ energy_tol - 0.5), the non-dominated ones
            # (`_dominates`), the closest of those with margin ≥ 1e-2 (else of all of them); if none is clear, the
            # accepted one with the lowest E(Γ_b) (pick `:energy`)
            if H0 !== nothing && d <= 6 && !any(a -> a.accepted && a.ΔE_total <= Etol - 0.5 * Eres, out)
                dirs = if d == 2
                    [[cos(θ), sin(θ)] for θ in range(0, 2π; length = 721)[1:720]]
                elseif d == 3
                    [(z = 1 - 2 * (i + 0.5) / 2000; r = sqrt(max(0.0, 1 - z^2)); φ = i * π * (3 - sqrt(5)); [r * cos(φ), r * sin(φ), z])
                     for i in 0:1999]
                else
                    [(x = randn(rng, d); x ./ norm(x)) for _ in 1:500d]
                end
                adm = Tuple{Vector{Float64},Float64,Float64,Float64}[]
                for x in dirs
                    mx = mer(x)
                    (mx[1] >= mthr && mx[2] > 0) || continue
                    pc = closeness(x)
                    pc <= capeff || continue
                    push!(adm, (x, mx[1], mx[2], pc))
                end
                nadm = length(adm)
                nadm > 240 && (adm = adm[unique(round.(Int, range(1, nadm; length = 240)))])
                built = NamedTuple[]
                for (x, m1, g1, pc) in adm
                    a = verify(:commutant, coef_from_x(Vn, x);
                               extra = (; info..., commutant_pick = :energy, best_ratio = m1, best_gap_merit = g1, predicted_ΔΓ = pc))
                    (haskey(a, :ΔE_total) && a.ΔE_total !== missing) || continue
                    push!(built, a)
                end
                accd = [a for a in built if a.accepted]
                clear = [a for a in accd if a.ΔE_total <= Etol - 1.5 * Eres]     # well inside the gate first
                isempty(clear) && (clear = [a for a in accd if a.ΔE_total <= Etol - 0.5 * Eres])
                if !isempty(clear)
                    nd = [a for a in clear if !any(b -> _dominates(b, a), clear)]
                    isempty(nd) && (nd = clear)
                    hi = [a for a in nd if a.margin >= 1e-2]
                    pool = isempty(hi) ? nd : hi
                    push!(out, pool[argmin([a.ΔΓ_frobenius for a in pool])])
                elseif !isempty(accd)
                    push!(out, accd[argmin([a.ΔE_total for a in accd])])
                else
                    emin = isempty(built) ? missing : minimum(a.ΔE_total for a in built)
                    push!(out, (; info..., commutant_pick = :energy,
                                reason = "energy-aware scan ($(length(dirs)) directions, $nadm admissible: margin ≥ $mthr, predicted ‖ΔΓ‖_F ≤ cap; $(length(built)) built): none passes the gate and the cap" *
                                         (emin === missing ? "" : " (lowest E(Γ_b) - E(Γ) = $(round(emin / Eres, sigdigits = 3)) eps·E_scale)")))
                end
            end
        end
        return out
    end

    # map4 (D2): with H every listed candidate is tried and the preferred verified parent is returned (`_prefer`:
    # a parent from h_HFB can have a low margin while a commutant element does not, the odd-parity optima at
    # L = 10, 12, map4/dev/odd_attempts_gen5.log); without H the first candidate in order with a verified parent
    verified_set = Tuple{NamedTuple,Any}[]
    cm = nothing
    for cand in candidates
        if cand === :hfb
            if Khfb === nothing
                push!(attempts, (; candidate = :hfb, accepted = false, reason = "no energy Hamiltonian H given"))
                continue
            end
            c, λ, res = _family_fit(fam, Khfb)
            if !(res <= fit_rtol)
                push!(attempts, (; candidate = :hfb, accepted = false, fit_residual = res,
                                 reason = "h_HFB is not in the family: relative residual $res > fit_rtol = $fit_rtol"))
                continue
            end
            a = verify(:hfb, c; fit_residual = res)
            push!(attempts, a)
            a.accepted && (H0 === nothing ? (return success(a)) : push!(verified_set, (a, nothing)))
        elseif cand === :commutant
            cm === nothing && (cm = _family_commutant(fam, w))
            d, ratio = _commutant_dimension(cm.s; ceiling = null_ceiling, gap = commutant_gap)
            svals = cm.s[1:min(end, d + 4)]
            zh, nz, hcomm = nothing, 0.0, missing
            if Khfb !== nothing && size(cm.V, 1) > 0
                zh = _commutant_coords(fam, Khfb)
                nz = norm(zh)
                nz > 0 && (hcomm = norm(cm.A * zh) / nz)
            end
            use_h = hcomm !== missing && hcomm <= null_ceiling
            # nested subspaces: the k smallest singular vectors, k = 1..d (k = 0 only if d = 0), each with h_HFB
            # added if it is at the null level; every resulting parent is verified. Returned: with H the preferred
            # verified parent (`_prefer`, map4 D2: margin pick before closest pick, k ascending, a later one only if
            # in a better tier or clearly closer), without H (all verified ones reproduce Γ to Γ_tol) the one with
            # the largest margin.
            # map6 (review_map4 V2): with H every verified element enters the final selection (`_select_parent`);
            # without H the one with the largest margin is returned
            best_a = nothing
            d > max_commutant_dim && push!(notes, "commutant dimension $d > max_commutant_dim = $max_commutant_dim: only the nested subspaces k ≤ $max_commutant_dim were searched, not the whole $d-dimensional null space (so large a d usually means that Γ is not converged: ρ = $ρstat)")
            for k in (d == 0 ? (0:0) : (1:min(d, max_commutant_dim)))
                Vn = cm.V[:, 1:k]
                added = false
                cons = nothing
                xh = nothing
                if use_h && norm(zh .- Vn * (transpose(Vn) * zh)) > 1e-10 * nz
                    # h_HFB is at the null level but not in span(Vn): add h_HFB itself and search only the
                    # null-level elements of the enlarged span (a part orthogonal to the null space has a
                    # commutator ≥ s_{d+1}, so it may enter only with about h_HFB's own weight)
                    Vn = hcat(Vn, zh ./ nz); added = true
                    AZ = cm.A * Vn
                    cons = (transpose(AZ) * AZ, transpose(Vn) * Vn, 10 * max(k > 0 ? cm.s[k] : 0.0, hcomm, 1e-14))
                    xh = zeros(size(Vn, 2)); xh[end] = 1.0
                elseif use_h && k > 0
                    xh = transpose(Vn) * zh ./ nz
                end
                info = (; candidate = :commutant, accepted = false, commutant_dim = size(Vn, 2), commutant_k = k,
                        commutant_svals = svals, commutant_gap_ratio = ratio, commutant_hfb_added = added,
                        hfb_commutator = hcomm, commutant_null_level = cons === nothing ? missing : cons[3])
                for a in search_commutant(Vn, info; cons, xh)
                    push!(attempts, a)
                    a.accepted || continue
                    ci = (; commutant_dim = size(Vn, 2), commutant_svals = svals, commutant_gap_ratio = ratio,
                          commutant_hfb_added = added)
                    if H0 === nothing
                        (best_a === nothing || a.margin > best_a[1].margin) && (best_a = (a, ci))
                    else
                        push!(verified_set, (a, ci))
                    end
                end
            end
            cinfo[] = (; commutant_dim = d, commutant_svals = svals, commutant_gap_ratio = ratio, commutant_hfb_added = use_h)
            best_a === nothing || return success(best_a[1], best_a[2])
        elseif cand === :flatband
            c, λ, res = _family_fit(fam, Kflat)
            if !(res <= fit_rtol)
                push!(attempts, (; candidate = :flatband, accepted = false, fit_residual = res,
                                 reason = "the flat-band parent -2Γ is not in the family: relative residual $res"))
                continue
            end
            if fam.offset !== :outside
                cp = c .+ fam.c0
                c = cp .* (sqrt(fam.nη) / max(norm(_eta_from_coefficients(fam, cp)), floatmin())) .- fam.c0
            end
            a = verify(:flatband, c; fit_residual = res)
            push!(attempts, a)
            a.accepted && (H0 === nothing ? (return success(a)) : push!(verified_set, (a, nothing)))
        end
    end
    if !isempty(verified_set)
        best, bci = _select_parent(verified_set, Etol, Eres)
        if length(verified_set) > 1
            lab(a) = "$(a.candidate)$(haskey(a, :commutant_k) ? "[k=$(a.commutant_k), $(get(a, :commutant_pick, :margin))]" : "")"
            push!(notes, "verified parents: " * join(["$(lab(a)) (‖ΔΓ‖_F $(round(a.ΔΓ_frobenius, sigdigits = 3)), margin $(round(a.margin, sigdigits = 3)), gate_fraction $(round(a.ΔE_total / Etol, sigdigits = 3)))" for (a, _) in verified_set], ", ") *
                         "; returned $(lab(best)) (target_state 0 first; then those clear of the gate, E(Γ_b) - E(Γ) ≤ energy_tol - 0.5 eps·E_scale; non-dominated ones; then the first in order unless a later one has margin ≥ 1e-2 where it has not, or is ≥ 2× closer)")
        end
        return success(best, bci)
    end
    # map6 (review_map4 V4): a complex-template family can refuse a time-reversal-symmetric Γ that its real
    # subfamily represents (the builder throws for complex η with a small pairing, 1.7e-7–3.4e-5 of max|H| at
    # zero-flux L = 6 s2/s3 with a complex template; the snapped variants lie 6.9–9.9 eps·E_scale above Γ): if Γ is
    # time-reversal symmetric (‖Γ + PΓP‖_F ≤ 1e-3‖Γ‖_F, P = diag(1, -1, …) on the Majoranas), the search is rerun
    # with the real template and its parent, as a complex η with Im η = 0 exactly, is verified here like any other
    if fam.S <: Complex
        Pm = Diagonal([isodd(i) ? 1.0 : -1.0 for i in 1:2N])
        trs = norm(Γr .+ Pm * Γr * Pm) / max(norm(Γr), floatmin())
        if trs <= 1e-3
            sub = _parent_parameters(Γ, H_BdG_func, N; η = real.(η), H, parity_sector, target_state, target_Sz, n_flavours,
                                     normalize_to, min_margin, Γ_tol, energy_factor, energy_tol, ΔΓ_cap, lambda_min, Sz_tol,
                                     fit_rtol, commutant_rtol, commutant_gap, max_commutant_dim, offset_max_scale, candidates,
                                     affine_rtol, throw_on_failure = false, seed)
            if sub.verified
                a = check_eta(sub.candidate, ComplexF64.(sub.η), sub.fit_residual,
                              (; real_subfamily = true, commutant_k = get(sub, :commutant_k, missing),
                               commutant_pick = get(sub, :commutant_pick, missing), predicted_ΔΓ = get(sub, :predicted_ΔΓ, missing)))
                push!(attempts, a)
                a.accepted && return success(a)
            else
                push!(attempts, (; candidate = :real_subfamily, accepted = false, reason = "real subfamily (Im η = 0): " * sub.reason))
            end
        end
    end
    reasons = join(["$(a.candidate)$(haskey(a, :commutant_k) ? "[k=$(a.commutant_k)$(get(a, :commutant_pick, :margin) === :closest ? ", closest" : "")]" : ""): $(a.reason)" for a in attempts], "; ")
    ci = cinfo[]
    # map5: parents refused by the gate at an input that the floor test does not certify (fix8 optima under the
    # fix10 evaluator, review_map3 zero-flux L = 6: Newton decrement 4–6 eps·E_scale) — say so
    if certified === false && any(a -> startswith(get(a, :reason, ""), "energy gate"), attempts)
        reasons *= "; note: Γ itself is not certified by rounding_floor_test (largest model decrement $(round(dstar_u, sigdigits = 3)) eps·E_scale > floor_factor·δE): it is not converged at the evaluator's resolution, and parents near it lie resolvably above it; re-optimise Γ (optimize_gaussian_state) and map the result"
    end
    return refuse("no verified parent in the family. " * reasons;
                  commutant_dim = ci.commutant_dim, commutant_svals = ci.commutant_svals)
end

# unnormalised Nelder–Mead maximiser (for the concave stage-1b function, which is not scale-invariant)
function _nm_raw(f, x0::Vector{Float64}, step::Real; maxiter::Int = 4000, ftol::Real = 1e-15)
    n = length(x0)
    X = [copy(x0) for _ in 1:n+1]
    for i in 1:n
        X[i+1][i] += step
    end
    F = [f(x) for x in X]
    for _ in 1:maxiter
        p = sortperm(F; rev = true); X = X[p]; F = F[p]
        (isfinite(F[end]) && F[1] - F[end] <= ftol) && break
        c = sum(X[1:n]) ./ n
        xr = c .+ (c .- X[end]); fr = f(xr)
        if fr > F[1]
            xe = c .+ 2 .* (c .- X[end]); fe = f(xe)
            fe > fr ? (X[end] = xe; F[end] = fe) : (X[end] = xr; F[end] = fr)
        elseif fr > F[n]
            X[end] = xr; F[end] = fr
        else
            xc = fr > F[end] ? c .+ 0.5 .* (xr .- c) : c .+ 0.5 .* (X[end] .- c)
            fc = f(xc)
            if fc > max(fr, F[end])
                X[end] = xc; F[end] = fc
            else
                for i in 2:n+1
                    X[i] = X[1] .+ 0.5 .* (X[i] .- X[1]); F[i] = f(X[i])
                end
            end
        end
    end
    i = argmax(F)
    return X[i], F[i]
end

# map4 (D2), map5: does the verified parent `a` replace the incumbent `b` (earlier in the order: candidates in
# order, within :commutant k ascending, the :margin pick before the :closest pick)? Only noise-free quantities
# enter (map5, review_map3 F4/F5; energies are used only by the gate): (1) a target_state = 0 parent before an
# excited one; (2) margin ≥ 1e-2 (not low_margin) before a low one; (3) with both the same, a is closer to Γp in
# ‖Γ_b - Γp‖_F (both taken at least 1e-10: below that ΔΓ_F is round-off) by at least 2× while keeping at least
# half of b's margin, or by at least 10× whatever its margin (review_map3 stab.log: map4 returned margin 1.05e-2
# over a verified 5.59e-2 for a 2× gain). Closeness far inside the gate and cap is no reason to give up the earlier,
# better-conditioned parent (at the 35 optima the closest commutant parents lie at 0.55–0.96 of the h_HFB parent's
# distance with ε_min down to 0.05 of its ε_min).
function _prefer(a, b)
    (a.target_state == 0) != (b.target_state == 0) && return a.target_state == 0
    (a.margin >= 1e-2) != (b.margin >= 1e-2) && return a.margin >= 1e-2
    da, db = max(a.ΔΓ_frobenius, 1e-10), max(b.ΔΓ_frobenius, 1e-10)
    return (da < db / 2 && a.margin >= b.margin / 2) || da < db / 10
end

# map6 (review_map4 V2): b dominates a if it is at least as good in margin and in ‖Γ_b - Γp‖_F (both noise-free;
# ΔΓ_F taken ≥ 1e-10; equal up to 1e-6 relative, round-off) and better by ≥ 25 % in one of them. Clear gains
# only: a first version with 5 % let a commutant parent 7 % closer at 3 % less margin displace h_HFB at one of
# the 35 even optima (B_L12_haar_13); review_map4's dominated parents differ by 1.5–20× in margin
function _dominates(b, a)
    db, da = max(b.ΔΓ_frobenius, 1e-10), max(a.ΔΓ_frobenius, 1e-10)
    (b.margin >= a.margin * (1 - 1e-6) && db <= da * (1 + 1e-6)) || return false
    return b.margin >= 1.25 * a.margin || db <= da / 1.25
end

# map6 (review_map4 V2): the returned parent among the verified ones (pairs (attempt, commutant info), in order:
# candidates in order, within :commutant k ascending, margin, closest, energy picks). (1) target_state = 0 before
# excited; (2) parents clear of the gate, E(Γ_b) - E(Γp) ≤ energy_tol - 0.5 eps·E_scale, before near-gate ones
# (a near-gate decision depends on the evaluation's round-off, i.e. on the machine; review_map4: zero-flux L = 6
# s20 returned 2.71 eps·E_scale over a verified -0.60); (3) dominated parents (`_dominates`) are dropped (review_map4:
# 21 of 211 returned odd parents were dominated, e.g. NNN L = 6 s13 margin 0.0105 at 5.29e-7 over 0.0548 at 4.85e-7);
# (4) among the rest the order rule `_prefer`. Energies enter only through (2), a coarse gate-like filter.
function _select_parent(vs, Etol, Eres)
    pool = vs
    any(p -> p[1].target_state == 0, pool) && (pool = filter(p -> p[1].target_state == 0, pool))
    if Etol !== missing
        clear = filter(p -> p[1].ΔE_total <= Etol - 0.5 * Eres, pool)
        isempty(clear) || (pool = clear)
    end
    nd = filter(p -> !any(q -> _dominates(q[1], p[1]), pool), pool)
    isempty(nd) || (pool = nd)
    best = first(pool)
    for p in pool
        _prefer(p[1], best[1]) && (best = p)
    end
    return best
end
