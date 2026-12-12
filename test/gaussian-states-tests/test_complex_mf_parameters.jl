using QuantumNaturalfPEPS
using LinearAlgebra
using Random
using Test

#=
    Exact Gaussian optimization of a model that needs complex mean-field parameters: spinless fermions with
    p+ip pairing on the open 4 × 4 lattice,

        H = -t ∑_<i,j> (c†_i c_j + h.c.) - μ ∑_i n_i + ∑_<i,j> (Δ_ij c†_i c†_j + h.c.),

    with Δ_ij = Δ on the x-bonds and Δ_ij = iΔ on the y-bonds (i < j on every bond). The phase between the two
    directions cannot be removed by a gauge transformation, so the ground state is not a real state.

    H is quadratic. Its ground state is therefore a Gaussian state, and the exact optimizer has to find it.

    Reference, independent of the package: exact diagonalization of the 2N × 2N BdG matrix
    H_BdG = [T D; D† -Tᵀ] in the basis Ψ = (c; c†), with H = ½ Ψ† H_BdG Ψ + ½ Tr T.
        - energy:               E = -½ ∑_{ε>0} ε + ½ Tr T
        - two-point functions:  ⟨Ψ Ψ†⟩ = projector onto the eigenvectors with ε > 0. It contains
                                C_ij = ⟨c†_i c_j⟩ and F_ij = ⟨c_i c_j⟩.
        - other parity sector:  the lowest state there has one quasiparticle more, E + min_{ε>0} ε.
    Everything else follows from C and F with Wick's theorem.

    Compared with the result of `optimize_gaussian_state`, started in both parity sectors:
        - the energy of both sectors,
        - C and F of the lower sector, read off its covariance matrix,
        - the covariance matrix that the production builder `get_Γ_from_H_BdG` gives for the same H_BdG,
        - the order parameter: the pair correlation P_bb' = ⟨A†_b A_b'⟩ of the bond pairs A_b = c_i c_j and its
          two structure factors S_± = ⟨O†_± O_±⟩, O_± = (1/N_b) ∑_b conj(g_b) A_b, with g_b = 1 on the x-bonds
          and g_b = ±i on the y-bonds. The p+ip state has S_+ > S_-.

    Two statements need no reference:
        - Rotating a bond by 90° multiplies its pair amplitude by -i (pairing with angular momentum one).
        - Strong pairing limit, |μ| ≫ t, Δ with μ < 0: the lattice is almost empty and perturbation theory to
          second order in Δ gives E = -N_b Δ² / (2|μ|) and |F_ij| = Δ / (2|μ|) on every bond.
=#

@testset "p+ip pairing: exact Gaussian optimization with complex parameters" begin
    Lx, Ly = 4, 4
    N = Lx * Ly

    # column-major site numbering, as in ITensors and build_general_H_BdG_2D_NN
    site(i, j) = i + (j - 1) * Lx
    x_bonds = [(site(i, j), site(i + 1, j)) for j in 1:Ly for i in 1:Lx-1]
    y_bonds = [(site(i, j), site(i, j + 1)) for j in 1:Ly-1 for i in 1:Lx]
    bonds = vcat(x_bonds, y_bonds)
    N_bonds = length(bonds)

    # hopping matrix T and pairing matrix D of H = ∑ T_ij c†_i c_j + ½ ∑ (D_ij c†_i c†_j + h.c.)
    function p_ip_model(t, Δ, μ)
        T = zeros(ComplexF64, N, N)
        D = zeros(ComplexF64, N, N)
        for k in 1:N
            T[k, k] = -μ
        end
        for (a, b) in bonds
            T[a, b] = T[b, a] = -t
        end
        for (a, b) in x_bonds
            D[a, b] = Δ
            D[b, a] = -Δ
        end
        for (a, b) in y_bonds
            D[a, b] = im * Δ
            D[b, a] = -im * Δ
        end
        return T, D
    end

    # exact diagonalization of the BdG matrix, see the header
    function bdg_reference(T, D)
        H_BdG = Hermitian([T D; D' -transpose(T)])
        ε, vectors = eigen(H_BdG)
        positive = ε .> 0
        ΨΨdag = vectors[:, positive] * vectors[:, positive]'
        C = I - transpose(ΨΨdag[1:N, 1:N])  # ⟨c†_i c_j⟩ = δ_ij - ⟨c_j c†_i⟩
        F = ΨΨdag[1:N, N+1:2N]              # ⟨c_i c_j⟩
        E = -sum(ε[positive]) / 2 + real(tr(T)) / 2
        return (; H_BdG, E, C, F, ε_min=minimum(ε[positive]))
    end

    # C and F of a covariance matrix, with c_j = (γ_{2j-1} - iγ_{2j}) / 2 and ⟨γ_a γ_b⟩ = δ_ab - 2i Γ_ab
    function correlators(Γ)
        γγ(x, y) = (x == y ? Matrix(1.0I, N, N) : zeros(N, N)) - 2im * real.(Γ[x:2:end, y:2:end])
        C = (γγ(1, 1) - im * γγ(1, 2) + im * γγ(2, 1) + γγ(2, 2)) / 4
        F = (γγ(1, 1) - im * γγ(1, 2) - im * γγ(2, 1) - γγ(2, 2)) / 4
        return C, F
    end

    # Wick's theorem: ⟨c†_j c†_i c_k c_l⟩ = conj(F_ij) F_kl - C_jk C_il + C_jl C_ik for the bonds (i,j) and (k,l)
    pair_correlation(C, F) =
        [conj(F[i, j]) * F[k, l] - C[j, k] * C[i, l] + C[j, l] * C[i, k] for (i, j) in bonds, (k, l) in bonds]
    form_factor(sign) = vcat(ones(length(x_bonds)), fill(sign * im, length(y_bonds)))
    structure_factor(P, sign) = real(transpose(form_factor(sign)) * P * conj(form_factor(sign))) / N_bonds^2

    # rotation of the lattice by 90°: (i, j) -> (j, Lx + 1 - i)
    rotate(s) = site((s - 1) ÷ Lx + 1, Lx + 1 - mod1(s, Lx))

    # The lowest state of a parity sector is the only minimum of a quadratic Hamiltonian in that sector,
    # so the result does not depend on the random start.
    function optimize(T, D, parity)
        H = GaussianEnergyHamiltonian(T, D, Tuple{Int,Int,Float64}[], 0.0)
        Γ0 = random_gaussian_covariance(N; parity, rng=MersenneTwister(1))
        return optimize_gaussian_state(H, Γ0)
    end

    cases = [
        (name="weak pairing (0 < |μ| < 4t)", t=1.0, Δ=0.7, μ=-1.3, strong_pairing_limit=false),
        (name="strong pairing limit (|μ| ≫ t, Δ)", t=1.0, Δ=0.7, μ=-40.0, strong_pairing_limit=true),
    ]

    @testset "$(case.name)" for case in cases
        (; t, Δ, μ) = case
        T, D = p_ip_model(t, Δ, μ)
        exact = bdg_reference(T, D)

        results = [optimize(T, D, parity) for parity in (0, 1)]
        order = sortperm([r.E for r in results])
        ground, other_sector = results[order[1]], results[order[2]]

        @testset "energy" begin
            @test all(r.converged for r in results)
            @test isapprox(ground.E, exact.E; atol=1e-10)
            @test isapprox(other_sector.E, exact.E + exact.ε_min; atol=1e-10)
        end

        C, F = correlators(ground.Γ)

        @testset "two-point functions" begin
            @test isapprox(C, exact.C; atol=1e-6)
            @test isapprox(F, exact.F; atol=1e-6)

            # the same state as the one the production builder constructs for sampling and amplitudes
            Γ_builder, _ = QuantumNaturalfPEPS.get_Γ_from_H_BdG(exact.H_BdG, ground.parity)
            @test isapprox(ground.Γ, Γ_builder; atol=1e-6)
        end

        @testset "order parameter: pair correlation" begin
            P = pair_correlation(C, F)
            P_exact = pair_correlation(exact.C, exact.F)
            @test isapprox(P, P_exact; atol=1e-6)

            S_plus, S_minus = structure_factor(P, +1), structure_factor(P, -1)
            S_plus_exact, S_minus_exact = structure_factor(P_exact, +1), structure_factor(P_exact, -1)
            # tolerance relative to the large structure factor: S_- is orders of magnitude smaller than S_+
            @test isapprox(S_plus, S_plus_exact; atol=1e-6 * S_plus_exact)
            @test isapprox(S_minus, S_minus_exact; atol=1e-6 * S_plus_exact)
            @test S_plus > S_minus

            # a rotation by 90° multiplies the pair amplitude of every bond by -i
            @test all(isapprox(F[rotate(a), rotate(b)], -im * F[a, b]; atol=1e-6) for (a, b) in bonds)
        end

        if case.strong_pairing_limit
            @testset "perturbation theory" begin
                @test isapprox(ground.E, -N_bonds * Δ^2 / (2abs(μ)); rtol=1e-2)
                @test all(isapprox(abs(F[a, b]), Δ / (2abs(μ)); rtol=1e-2) for (a, b) in bonds)
            end
        end
    end
end
