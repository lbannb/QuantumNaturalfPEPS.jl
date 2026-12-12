using QuantumNaturalfPEPS
using QuantumNaturalGradient
using LinearAlgebra
using Test
using Random

#=
    Log of KNOWN FAILURES of the sampled mean-field optimization (natural gradient in the parameters η of
    `build_general_H_BdG_2D_NN`), kept so that they can be fixed later. The convergence checks are
    `@test_broken`: they run, show up as "Broken" and keep the test suite green. When the optimizer is
    fixed, they report "Unexpected Pass"; then change `@test_broken` to `@test`.

    Setup as in test_mean_field_optimization.jl: 3x3 lattice, 33 parameters, Euler(lr=0.08), EigenSolver(),
    350 samples, 400 iterations, run in the parity sector of the exact ground state.

    Mechanism (what goes wrong):
        For a given η the state is built from H(η) in the requested parity sector. If the BdG vacuum of
        H(η) has that parity, the state is the vacuum. If not, it is the vacuum plus one quasiparticle
        (the one of lowest energy) to fix the parity. The optimizer can land on this second branch.
        The exact ground state of the target is a vacuum, so to reach it a quasiparticle energy of H(η)
        has to cross zero. There the vacuum parity flips and the map η -> Γ jumps. The natural gradient
        does not cross this point, so the optimization stalls at an energy above the ground state.
        Seen in every stalled run of the study below: at the end the state carries one quasiparticle.

    Measured (sampling seeds, random start η0 = rand(33)):
        target A (in test_mean_field_optimization.jl, even parity):  stalls in  1 of 100 starts
        target B (same file, odd parity):                            stalls in  1 of 100 starts
        target F (same file, odd parity):                            stalls in  5 of 100 starts
        two random targets with a worse conditioning of dΓ/dη:       stall in 6 of 30 and 2 of 30 starts
    From a random start the stall is decided by the sampling noise of the first ~20 steps: the same start
    with another sampling seed converges. Those cases are therefore not used here (they would depend on
    the random number stream, i.e. on the Julia version and the machine).

    What is used here: the END POINTS of four stalled runs on target F, rounded to 3 digits. Each was
    restarted with 20 different sampling seeds and never converged (0 of 20; ‖ΔΓ‖ stays ~0.5). So these
    starts lie inside the trap, independently of the noise. A fifth end point (F, start seed 51)
    escaped in 20 of 20 runs and is not included.

    `nr_threads` is fixed, so the sampling does not depend on the number of Julia threads.
=#

@testset "(2D) Mean-field optimization: known stalls on the one-quasiparticle branch (Using sampling)" begin

    L = 3
    N = L * L
    build_H_BdG(η) = QuantumNaturalfPEPS.build_general_H_BdG_2D_NN(η, L, L)

    # target F of test_mean_field_optimization.jl: odd ground-state parity, gap ratio min|ε|/max|ε| = 0.040
    η_exact = [0.71, 0.52, 0.62, 0.31, 0.72, 0.97, 0.75, 0.52, 0.54, 0.37, 0.73, 0.32, 0.85, 0.36, 0.85, 0.74, 0.72, 0.9, 0.62, 0.89, 0.33, 0.43, 0.62, 0.84, 0.16, 0.07, 0.08, 0.02, 1.0, 0.11, 0.34, 0.8, 0.62]

    # end points of stalled runs on target F (label = seed of the random start that led there)
    trapped_starts = [
        ("start seed 39", [0.177, 0.358, 0.518, 0.172, 0.719, 1.037, 0.779, 0.845, 1.129, -0.011, 0.581, 0.353, 0.817, 0.449, 1.318, 0.329, 0.92, 1.138, 0.556, 0.971, 0.703, 0.084, 0.613, 0.957, 0.15, -0.056, 0.469, -0.299, 0.923, 0.07, 0.508, 0.725, 0.997]),
        ("start seed 42", [0.237, 0.768, 0.89, 0.075, 0.887, 1.171, 0.167, 0.524, 0.584, -0.094, 1.091, 0.343, 1.05, 0.201, 0.726, 0.289, 1.219, 1.243, 0.222, 0.929, 0.365, 0.242, 1.001, 0.777, 0.157, 0.024, 0.185, -0.261, 1.296, 0.063, 0.372, 0.757, 0.681]),
        ("start seed 47", [0.344, 0.461, 1.012, 0.098, 1.016, 1.402, 0.019, 0.851, 0.586, 0.08, 0.665, -0.059, 1.243, 0.403, 0.864, 0.347, 0.684, 1.301, -0.006, 1.512, 0.337, 0.213, 0.687, 0.824, 0.598, 0.282, 0.019, -0.058, 0.923, 0.337, 0.203, 1.473, 0.606]),
        ("start seed 60", [0.239, 0.859, 0.759, 0.107, 0.818, 0.945, 0.44, 0.721, 0.951, -0.085, 1.161, 0.433, 0.872, 0.199, 0.993, 0.366, 1.487, 1.223, 0.477, 0.859, 0.695, 0.317, 1.07, 0.941, 0.008, -0.053, 0.386, -0.321, 1.427, -0.118, 0.509, 0.606, 0.827]),
    ]

    H_BdG = build_H_BdG(η_exact)

    # exact ground state energy: the BdG vacuum, without a parity constraint
    eigenvalues = eigvals(H_BdG)
    E_exact = real(sum(eigenvalues[eigenvalues .< 0]) / 2 + sum(diag(H_BdG[1:N, 1:N])) / 2)

    # parity of the ground state = parity of the BdG vacuum; the optimization has to run in this sector
    parity_sector = QuantumNaturalfPEPS.getParity(QuantumNaturalfPEPS.get_Γ0_from_H_BdG(H_BdG))
    Γ_exact, _ = QuantumNaturalfPEPS.get_Γ_from_H_BdG(H_BdG, parity_sector)

    Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(H_BdG, QuantumNaturalfPEPS.build_general_H_BdG_2D_NN, N;
                                                           threaded=true, nr_threads=2, parity_sector)

    for (label, η0) in trapped_starts
        @testset "$label" begin
            # the start lies on the trapped branch: in this parity sector the state of H(η0) is the
            # vacuum plus one quasiparticle (second return value = occupations of the quasiparticles)
            _, occ_start = QuantumNaturalfPEPS.get_Γ_from_H_BdG(build_H_BdG(η0), parity_sector)
            @test sum(occ_start) == 1

            Random.seed!(1)
            loss_value, trained_η, misc = QuantumNaturalGradient.evolve(Oks_and_Eks, η0;
                    integrator=QuantumNaturalGradient.Euler(lr=0.08),
                    solver=QuantumNaturalGradient.EigenSolver(),
                    verbosity=0,
                    sample_nr=350,
                    maxiter=400,
            )

            @test all(isfinite, trained_η)

            # KNOWN FAILURE: the optimization does not leave the branch (see the header)
            @test isapprox(loss_value, E_exact; atol=1e-8)
            Γ_trained, _ = QuantumNaturalfPEPS.get_Γ_from_H_BdG(build_H_BdG(trained_η), parity_sector)
            @test isapprox(Γ_trained, Γ_exact; atol=1e-6)
        end
    end
end;
