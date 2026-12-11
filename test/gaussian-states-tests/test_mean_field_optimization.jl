using QuantumNaturalfPEPS
using QuantumNaturalGradient
using LinearAlgebra
using Test
using Random
using SkewLinearAlgebra

#= 
    This test file checks if the mean-field optimization of the fermionic Gaussian state works correctly.
    It tests if the optimization converges to the exact ground state energy and parameters for various MF parameters.

    We test both the optimization using the usual sampling routine as this is used during the joint optimization,
    as well as the optimization for the mean field state alone, which uses only the covaraince matrix.
=#

Random.seed!(1234)

# @testset "(1D) Mean-field optimization test (Using Sampling)" begin

#     N = 4

#     η_exact_arr = [[1.0, 2.0, -0.2], [1.0, -2.0, 0.05], [-5.0, 4.0, 0.01], [1.0,1.0,0.0]]
#     η0_arr = [rand(3) for _ in 1:length(η_exact_arr)]

#     function build_H_BdG_mat(η, N)
#         t = η[1]
#         Δ = η[2]
#         μ = η[3]

#         T = diagm(0 => fill(-μ, N), 1 => fill(-t, N-1), -1 => fill(-t, N-1))
#         D = diagm(1 => fill(Δ, N-1), -1 => fill(-Δ, N-1))

#         H = [T D; D' -transpose(T)]
#         return Hermitian(H)
#     end

#     for (i,η_exact) in enumerate(η_exact_arr)
#         # @show η_exact

#         η_exact ./= η_exact[1]
#         H_BdG = build_H_BdG_mat(η_exact, N)

#         η0 = η0_arr[i]
#         η_start = copy(η0)

#         # @show η0

#         # get exact ground state energy for comparison
#         eigenvalues = eigvals(H_BdG)
#         E_exact = real(sum(eigenvalues[eigenvalues .< 0]) / 2 + sum(diag(H_BdG[1:N, 1:N])) / 2)
#         # @show E_exact

#         # Generate Operators for QNG
#         Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(H_BdG, build_H_BdG_mat, N; threaded=true)

#         # Setup the Integrator and Solver
#         integrator = QuantumNaturalGradient.Euler(lr=0.08)
#         solver = QuantumNaturalGradient.EigenSolver()

#         # Evolve for a fixed (small) number of iterations as a demo
#         @time loss_value, trained_η, misc = QuantumNaturalGradient.evolve(Oks_and_Eks, η0; 
#                 integrator, 
#                 verbosity=0,
#                 solver,
#                 sample_nr=100,
#                 maxiter=500,
#         )

#         # @show η_start
#         # @show η_exact
#         # @show trained_η ./ trained_η[1]
#         # @show E_exact
#         # @show loss_value

#         @test isapprox(loss_value, E_exact; atol=1e-10)
#         @test all(isfinite, trained_η)

#         @test isapprox((trained_η ./ trained_η[1]), η_exact ./ η_exact[1]; atol=1e-10)
#     end;
# end;

@testset "(2D) Mean-field optimization test (Using sampling)" begin

    L = 3
    N = L * L
    n_mf_params = QuantumNaturalfPEPS.get_max_num_MF_params_NN(L, L)
    build_H_BdG(η) = QuantumNaturalfPEPS.build_general_H_BdG_2D_NN(η, L, L)

    η_exact_arr = [
        # A: even ground-state parity, gap ratio min|ε|/max|ε| = 0.10
        [0.48, 0.88, 0.92, 1.2, 0.13, 0.34, 1.3, 1.08, 0.71, 0.08, 0.36, 0.22, 0.02, 0.57, 0.71, 0.77, 1.2, 0.19, 0.71, 0.17, 0.37, 1.25, 0.08, 1.03, 1.17, 0.38, 1.28, 0.02, 0.22, 1.31, 0.32, 1.02, 0.09],
        # B: odd ground-state parity, gap ratio 0.041
        [0.77, 0.32, 0.87, 0.23, 1.07, 0.6, 0.15, 0.07, 0.22, 0.04, 0.48, 0.32, 0.53, 0.78, 0.45, 0.36, 1.07, 0.14, 0.85, 0.95, 0.76, 0.91, 0.1, 0.97, 0.57, 0.6, 0.39, 1.02, 0.18, 0.81, 0.96, 0.56, 0.07],
        # F: odd ground-state parity, gap ratio 0.040
        [0.71, 0.52, 0.62, 0.31, 0.72, 0.97, 0.75, 0.52, 0.54, 0.37, 0.73, 0.32, 0.85, 0.36, 0.85, 0.74, 0.72, 0.9, 0.62, 0.89, 0.33, 0.43, 0.62, 0.84, 0.16, 0.07, 0.08, 0.02, 1.0, 0.11, 0.34, 0.8, 0.62],
    ]

    η0_arr = [rand(n_mf_params) for _ in 1:length(η_exact_arr)]

    for (i, η_exact) in enumerate(η_exact_arr)
        H_BdG = build_H_BdG(η_exact)
        η0 = η0_arr[i]

        # exact ground state energy: the BdG vacuum, without a parity constraint
        eigenvalues = eigvals(H_BdG)
        E_exact = real(sum(eigenvalues[eigenvalues .< 0]) / 2 + sum(diag(H_BdG[1:N, 1:N])) / 2)

        # parity of the ground state = parity of the BdG vacuum; the optimization has to run in this sector
        parity_sector = QuantumNaturalfPEPS.getParity(QuantumNaturalfPEPS.get_Γ0_from_H_BdG(H_BdG))

        # compare against the exact covariance matrix, as it completely describes the Gaussian state
        Γ_exact, _ = QuantumNaturalfPEPS.get_Γ_from_H_BdG(H_BdG, parity_sector)

        Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(H_BdG, QuantumNaturalfPEPS.build_general_H_BdG_2D_NN, N;
                                                               threaded=true, parity_sector)

        integrator = QuantumNaturalGradient.Euler(lr=0.08)
        solver = QuantumNaturalGradient.EigenSolver()
        nsamples = 400

        loss_value, trained_η, misc = QuantumNaturalGradient.evolve(Oks_and_Eks, η0;
                integrator,
                verbosity=2,
                solver,
                sample_nr=nsamples,
                maxiter=300,
        )

        @test all(isfinite, trained_η)
        # at the exact state var(E) = 0, so the sampled energy is exact as well
        @test isapprox(loss_value, E_exact; atol=1e-8)

        Γ_trained, _ = QuantumNaturalfPEPS.get_Γ_from_H_BdG(build_H_BdG(trained_η), parity_sector)
        @test isapprox(Γ_trained, Γ_exact; atol=1e-6)
    end
end;