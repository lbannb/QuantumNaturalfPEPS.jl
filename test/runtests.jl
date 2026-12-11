using Test
using QuantumNaturalfPEPS

@testset "QuantumNaturalfPEPS tests" begin
    # run every test file in the \Tests directory
    for file in sort(readdir(@__DIR__))
        if file != "runtests.jl" && endswith(file, ".jl")
            @testset "$file" begin
                @info "Running test file: $file"
                include(joinpath(@__DIR__, file))
            end
        else 
            if isdir(joinpath(@__DIR__, file))
                @info "Running test directory: $file"
                for subfile in sort(readdir(joinpath(@__DIR__, file)))
                    if endswith(subfile, ".jl")
                        @testset "$subfile" begin
                            @info "Running test file: $subfile"
                            include(joinpath(@__DIR__, file, subfile))
                        end
                    end
                end
            end
        end
    end
end;