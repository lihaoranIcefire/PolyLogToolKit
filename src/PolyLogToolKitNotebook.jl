# Executable Julia version of the code cells in PolyLogToolKit.ipynb.
#
# First-time setup in Julia:
#   using Pkg
#   Pkg.add(["Combinatorics", "Memoization", "Documenter", "SpecialFunctions", "LaTeXStrings"])
#
# Run from the repository root with:
#   julia src/PolyLogToolKitNotebook.jl
# Or run the file from a Julia Jupyter notebook with:
#   include(joinpath(pwd(), "src", "PolyLogToolKitNotebook.jl"))

include(joinpath(@__DIR__, "PolyLogToolKit.jl"))
using .LogToolKit
using LaTeXStrings

# Fundamental column and complementary entry
C = fundamental_column(Li(ntuple(_ -> 1, 17), tuple(1:17...)))
display(length(C))

display(L"%$(latex_repr(
complementary_entry(C[2123], C[4])
))")

# Monodromy matrix
display(L"%$(latex_repr(
MonodromyMatrixEntry(C[end], C[2], 1)
))")

display(MonodromyMatrix(Li((3, 1), (1, 2)), 1, 2))

# Variation matrix and inversion map
V = VariationMatrix(Li((3, 1), (1, 2)))
display(L"%$(latex_repr(
Phi(V, 2)
))")

V = VariationMatrix(Li((3, 1), (1, 2)))
display(L"%$(latex_repr(
V
))")

display(invLi((1, 1), (1, 2)) |> latex_repr)

# Weight-six variation
V = Phi(VariationMatrix(Li(ntuple(_ -> 1, 6), tuple(1:6...))), 6)
display(L"%$(latex_repr(
V[end, 2]
))")

display(Base.summarysize(V))
display(Base.summarysize(V[end, 2]))
